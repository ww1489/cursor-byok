//! Regression coverage for context supplied by explicit Cursor Resume actions.
#[path = "support/fake_provider.rs"]
mod fake_provider;
#[path = "support/fixtures.rs"]
mod fixtures;

use std::{collections::HashSet, sync::Arc};

use cursor_server::{
    cursor::{
        checkpoint::messages,
        prompting::{PromptAssets, PromptCompiler},
        protocol::{connect, proto::agent::v1 as pb},
        TransportCommand, TransportRegistry,
    },
    model::{ContentPart, ModelRequest, ProjectedContent, ToolCall, ToolRoundAssistant},
    provider::{FinishReason, ModelEvent},
};
use prost::Message;

fn context(label: &str) -> pb::RequestContext {
    pb::RequestContext {
        env: Some(pb::RequestContextEnv {
            workspace_paths: vec![format!("/workspace/{label}")],
            terminals_folder: format!("/terminals/{label}"),
            shell: "bash".into(),
            time_zone: "UTC".into(),
            ..Default::default()
        }),
        rules: vec![pb::CursorRule {
            content: format!("Follow rule {label}."),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn request(state: Option<pb::ConversationStateStructure>, label: &str) -> pb::AgentRunRequest {
    let action = if state.is_some() {
        pb::conversation_action::Action::ResumeAction(pb::ResumeAction {
            request_context: Some(context(label)),
        })
    } else {
        pb::conversation_action::Action::UserMessageAction(pb::UserMessageAction {
            user_message: Some(pb::UserMessage {
                text: "inspect the workspace".into(),
                message_id: "user-1".into(),
                mode: pb::AgentMode::Agent as i32,
                ..Default::default()
            }),
            request_context: Some(context(label)),
            ..Default::default()
        })
    };
    pb::AgentRunRequest {
        conversation_id: Some("resume-context".into()),
        conversation_state: state,
        action: Some(pb::ConversationAction {
            action: Some(action),
            ..Default::default()
        }),
        requested_model: Some(pb::RequestedModel {
            model_id: "test-model".into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn contexts(request: &ModelRequest) -> Vec<(String, String)> {
    request
        .history
        .iter()
        .filter(|message| message.message_id.starts_with("request-context:"))
        .map(|message| {
            let ProjectedContent::Parts(parts) = &message.content else {
                panic!("context must contain text")
            };
            let [ContentPart::Text { text }] = parts.as_slice() else {
                panic!("context must be one text part")
            };
            (message.message_id.clone(), text.clone())
        })
        .collect()
}

async fn run(
    registry: &TransportRegistry,
    provider: &fake_provider::FakeProvider,
    id: &str,
    request: pb::AgentRunRequest,
) -> pb::ConversationStateStructure {
    provider.push(vec![
        ModelEvent::Start {
            model_call_id: format!("model-{id}"),
        },
        ModelEvent::TextStart,
        ModelEvent::TextDelta("done".into()),
        ModelEvent::TextEnd,
        ModelEvent::Done(FinishReason::Stop),
    ]);
    let handle = registry.get_or_create(id).await.unwrap();
    let mut output = handle.subscribe();
    handle
        .command(TransportCommand::Append {
            seqno: 0,
            message: Box::new(pb::AgentClientMessage {
                message: Some(pb::agent_client_message::Message::RunRequest(request)),
            }),
        })
        .await
        .unwrap();
    let mut seqno = 1;
    let mut checkpoint = None;
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(5), output.recv())
            .await
            .unwrap()
            .unwrap();
        let (flags, payload) = connect::decode_frames(&frame).unwrap().pop().unwrap();
        if flags & connect::END_STREAM_FLAG != 0 {
            let end: serde_json::Value = serde_json::from_slice(&payload).unwrap();
            assert!(end.get("error").is_none(), "run failed: {end}");
            break;
        }
        let reply = match pb::AgentServerMessage::decode(payload).unwrap().message {
            Some(pb::agent_server_message::Message::KvServerMessage(kv)) => {
                assert!(matches!(
                    kv.message,
                    Some(pb::kv_server_message::Message::SetBlobArgs(_))
                ));
                Some(pb::agent_client_message::Message::KvClientMessage(
                    pb::KvClientMessage {
                        id: kv.id,
                        message: Some(pb::kv_client_message::Message::SetBlobResult(
                            pb::SetBlobResult { error: None },
                        )),
                    },
                ))
            }
            Some(pb::agent_server_message::Message::ConversationCheckpointUpdate(state)) => {
                checkpoint = Some(state);
                None
            }
            Some(pb::agent_server_message::Message::ExecServerMessage(exec)) => {
                assert!(
                    matches!(
                        exec.message,
                        Some(pb::exec_server_message::Message::ReadArgs(_))
                    ),
                    "unexpected execution during resume"
                );
                Some(pb::agent_client_message::Message::ExecClientMessage(
                    pb::ExecClientMessage {
                        id: exec.id,
                        message: Some(pb::exec_client_message::Message::ReadResult(
                            pb::ReadResult {
                                result: Some(pb::read_result::Result::Success(pb::ReadSuccess {
                                    path: "/workspace/a/file".into(),
                                    output: Some(pb::read_success::Output::Content(
                                        "file contents".into(),
                                    )),
                                    ..Default::default()
                                })),
                            },
                        )),
                        ..Default::default()
                    },
                ))
            }
            _ => None,
        };
        if let Some(message) = reply {
            handle
                .command(TransportCommand::Append {
                    seqno,
                    message: Box::new(pb::AgentClientMessage {
                        message: Some(message),
                    }),
                })
                .await
                .unwrap();
            seqno += 1;
        }
    }
    checkpoint.expect("completed run publishes a checkpoint")
}

fn compiler() -> PromptCompiler {
    PromptCompiler::new(
        PromptAssets::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("prompt/cursor"))
            .unwrap(),
    )
}

#[tokio::test]
async fn resume_context_changes_append_and_retries_preserve_history() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    let registry = TransportRegistry::new(store, Arc::new(provider.clone()), compiler());
    let first = run(&registry, &provider, "start", request(None, "a")).await;
    let second = run(
        &registry,
        &provider,
        "resume-b",
        request(Some(first.clone()), "b"),
    )
    .await;
    let requests = provider.requests();
    assert_eq!(
        contexts(&requests[1]).len(),
        2,
        "changed Resume context must be appended to provider history"
    );
    assert!(contexts(&requests[1])[1].1.contains("/workspace/b"));
    assert!(contexts(&requests[1])[1].1.contains("Follow rule b."));
    assert_eq!(
        requests[0].history,
        requests[1].history[..requests[0].history.len()]
    );
    assert_eq!(
        requests[0].prompt.instructions,
        requests[1].prompt.instructions
    );
    assert_eq!(
        first.root_prompt_messages_json,
        second.root_prompt_messages_json[..first.root_prompt_messages_json.len()]
    );

    run(&registry, &provider, "retry-b", request(Some(first), "b")).await;
    let requests = provider.requests();
    assert_eq!(
        requests[1].history, requests[2].history,
        "retrying one checkpoint and context must reuse the same event"
    );

    let reverted = run(&registry, &provider, "resume-a", request(Some(second), "a")).await;
    let requests = provider.requests();
    let updates = contexts(&requests[3]);
    assert_eq!(updates.len(), 3, "A -> B -> A retains three context events");
    assert_eq!(updates[0].1, updates[2].1);
    assert_ne!(updates[0].0, updates[2].0);
    assert_eq!(
        requests[1].history,
        requests[3].history[..requests[1].history.len()]
    );
    run(
        &registry,
        &provider,
        "unchanged-a",
        request(Some(reverted), "a"),
    )
    .await;
    assert_eq!(
        contexts(&provider.requests()[4]).len(),
        3,
        "unchanged Resume context must not duplicate the latest update"
    );
    registry.shutdown().await;
}

#[tokio::test]
async fn pending_tool_resume_keeps_changed_context_and_prior_prefix() {
    let (_directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    let registry = TransportRegistry::new(store, Arc::new(provider.clone()), compiler());
    let mut state = run(&registry, &provider, "pending-start", request(None, "a")).await;
    let call = ToolCall {
        index: 0,
        call_id: "pending-read".into(),
        model_call_id: "pending-model".into(),
        name: "Read".into(),
        arguments_text: r#"{"path":"/workspace/a/file"}"#.into(),
        arguments: serde_json::json!({"path": "/workspace/a/file"}),
        argument_error: None,
    };
    state.pending_tool_calls = vec![messages::staged_tool_round(
        &ToolRoundAssistant {
            model_call_id: "pending-model".into(),
            text: String::new(),
            thinking: String::new(),
            replay_state: None,
        },
        &[call],
        "test-model",
        &["Read".into()],
        &HashSet::new(),
        1,
    )
    .unwrap()];
    run(
        &registry,
        &provider,
        "pending-resume",
        request(Some(state), "b"),
    )
    .await;
    let requests = provider.requests();
    assert_eq!(
        contexts(&requests[1]).len(),
        2,
        "pending tools must not discard the changed Resume context"
    );
    assert!(contexts(&requests[1])[1].1.contains("/workspace/b"));
    assert!(requests[1].history.iter().any(|message| matches!(&message.content, ProjectedContent::ToolResult(result) if result.call_id == "pending-read")));
    assert_eq!(
        requests[0].history,
        requests[1].history[..requests[0].history.len()]
    );
    assert_eq!(
        requests[0].prompt.instructions,
        requests[1].prompt.instructions
    );
    registry.shutdown().await;
}
