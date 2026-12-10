//! Verifies that replayed Cursor inputs preserve their supplied checkpoint.
#[path = "support/fake_provider.rs"]
mod fake_provider;
#[path = "support/fixtures.rs"]
mod fixtures;

use cursor_server::{
    cursor::{
        prompting::{PromptAssets, PromptCompiler},
        protocol::{connect, proto::agent::v1 as pb},
        TransportCommand, TransportRegistry,
    },
    provider::{FinishReason, ModelEvent},
};
use prost::Message;
use std::sync::Arc;

#[tokio::test]
async fn replay_with_advanced_roots_preserves_history_and_runtime_identity() {
    replay_with_context("project rules", "project rules").await;
}

#[tokio::test]
async fn replay_with_changed_context_appends_without_rewinding_history() {
    replay_with_context("original project rules", "updated project rules").await;
}

#[tokio::test]
async fn context_reversion_appends_a_distinct_event_and_retry_reuses_it() {
    let (_directory, provider, registry) = setup().await;
    let mut state = None;
    for (index, rules) in ["rules A", "rules B", "rules A", "rules A"]
        .into_iter()
        .enumerate()
    {
        let id = format!("reversion-{index}");
        provider.push(answer(&id, "done"));
        state = Some(run(&registry, &id, request(state, rules, "test-model")).await);
    }
    let requests = provider.requests();
    for (index, expected) in [(0, 1), (1, 2), (2, 3), (3, 3)] {
        let contexts = requests[index]
            .history
            .iter()
            .filter(|message| message.message_id.starts_with("request-context:"))
            .collect::<Vec<_>>();
        assert_eq!(contexts.len(), expected);
        assert_eq!(
            requests[index]
                .history
                .iter()
                .filter(|message| message.message_id.starts_with("runtime:cursor:user:"))
                .count(),
            expected
        );
    }
    let contexts = requests[3]
        .history
        .iter()
        .filter(|message| message.message_id.starts_with("request-context:"))
        .collect::<Vec<_>>();
    assert_eq!(contexts[0].content, contexts[2].content);
    assert_ne!(contexts[0].message_id, contexts[2].message_id);
    assert!(serde_json::to_string(&contexts[1].content)
        .unwrap()
        .contains("rules B"));
}

#[tokio::test]
async fn replay_honors_an_explicit_older_checkpoint() {
    let (_directory, provider, registry) = setup().await;
    provider.push(answer("fork-base", "old branch content"));
    let original = run(
        &registry,
        "fork-base",
        request(None, "rules A", "test-model"),
    )
    .await;
    provider.push(answer("fork-future", "newer branch content"));
    run(
        &registry,
        "fork-future",
        request(Some(original.clone()), "rules B", "test-model"),
    )
    .await;
    provider.push(answer("fork-replay", "fork answer"));
    run(
        &registry,
        "fork-replay",
        request(Some(original), "rules A", "test-model"),
    )
    .await;
    let requests = provider.requests();
    let history = serde_json::to_string(&requests[2].history).unwrap();
    assert!(history.contains("old branch content"));
    assert!(!history.contains("newer branch content"));
    assert!(!history.contains("rules B"));
}

#[tokio::test]
async fn changed_input_payload_with_identical_context_is_idempotent() {
    let (_directory, provider, registry) = setup().await;
    let mut state = None;
    for (index, text) in ["original task", "changed task", "changed task"]
        .into_iter()
        .enumerate()
    {
        let id = format!("payload-{index}");
        let mut message = request(state, "same rules", "test-model");
        let Some(pb::agent_client_message::Message::RunRequest(cursor_request)) =
            message.message.as_mut()
        else {
            unreachable!()
        };
        let Some(pb::conversation_action::Action::UserMessageAction(action)) = cursor_request
            .action
            .as_mut()
            .and_then(|action| action.action.as_mut())
        else {
            unreachable!()
        };
        action.user_message.as_mut().unwrap().text = text.into();
        provider.push(answer(&id, "done"));
        state = Some(run(&registry, &id, message).await);
    }
    let requests = provider.requests();
    assert_eq!(
        requests[2]
            .history
            .iter()
            .filter(|message| message.message_id.starts_with("runtime:cursor:user:"))
            .count(),
        2
    );
    assert_eq!(
        requests[2]
            .history
            .iter()
            .filter(|message| message.message_id.starts_with("request-context:"))
            .count(),
        1
    );
}

#[tokio::test]
async fn exact_original_prefix_retry_reuses_existing_initial_messages() {
    let (_directory, provider, registry) = setup().await;
    provider.push(answer("original-prefix", "original answer"));
    let mut prefix = run(
        &registry,
        "original-prefix",
        request(None, "same rules", "test-model"),
    )
    .await;
    prefix.root_prompt_messages_json.truncate(1);
    prefix.turns.clear();
    provider.push(answer("retried-prefix", "retried answer"));
    run(
        &registry,
        "retried-prefix",
        request(Some(prefix), "same rules", "test-model"),
    )
    .await;
    let requests = provider.requests();
    assert_eq!(requests[0].history, requests[1].history);
}

async fn replay_with_context(first_context: &str, replay_context: &str) {
    let (_directory, provider, registry) = setup().await;
    provider.push(read("read-1"));
    provider.push(answer(
        "first-answer",
        "completed work that must survive replay",
    ));
    let first = run_with_reads(
        &registry,
        "first",
        request(None, first_context, "first-model"),
        &["/tmp/read-1"],
    )
    .await;
    let original_roots = first.root_prompt_messages_json.clone();
    provider.push(read("read-2"));
    provider.push(answer("second-answer", "continued work"));
    let replayed = run_with_reads(
        &registry,
        "replay",
        request(Some(first), replay_context, "second-model"),
        &["/tmp/read-2"],
    )
    .await;
    // The system root can change with the selected model; history roots remain stable.
    assert_eq!(
        &replayed.root_prompt_messages_json[1..original_roots.len()],
        &original_roots[1..]
    );
    let requests = provider.requests();
    assert_eq!(requests.len(), 4);
    let result_ids = requests[3]
        .history
        .iter()
        .filter_map(|message| match &message.content {
            cursor_server::model::ProjectedContent::ToolResult(result) => {
                Some(result.call_id.as_str())
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(result_ids, ["read-1", "read-2"]);
    let history = &requests[2].history;
    for (original, replayed) in requests[1].history.iter().zip(history) {
        assert_eq!(original.role, replayed.role);
        assert_eq!(original.content, replayed.content);
    }
    assert!(history.len() >= requests[1].history.len());
    assert!(history.iter().any(|message| serde_json::to_string(message)
        .unwrap()
        .contains("completed work that must survive replay")));
    assert_eq!(
        history
            .iter()
            .filter(|message| message.message_id.starts_with("runtime:cursor:user:"))
            .count(),
        if first_context == replay_context {
            1
        } else {
            2
        },
        "unchanged replay must preserve the original runtime identity"
    );
    assert_eq!(
        history
            .iter()
            .filter(|message| message.message_id.starts_with("request-context:"))
            .count(),
        if first_context == replay_context {
            1
        } else {
            2
        }
    );
}

async fn setup() -> (
    tempfile::TempDir,
    fake_provider::FakeProvider,
    TransportRegistry,
) {
    let (directory, store) = fixtures::temp_store().await;
    let provider = fake_provider::FakeProvider::default();
    let assets =
        PromptAssets::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("prompt/cursor"))
            .unwrap();
    let registry = TransportRegistry::new(
        store,
        Arc::new(provider.clone()),
        PromptCompiler::new(assets),
    );
    (directory, provider, registry)
}

fn read(id: &str) -> Vec<ModelEvent> {
    vec![
        ModelEvent::Start {
            model_call_id: id.into(),
        },
        ModelEvent::ToolCallStart {
            index: 0,
            call_id: id.into(),
            name: "Read".into(),
        },
        ModelEvent::ToolCallArgumentsDelta {
            index: 0,
            delta: serde_json::json!({"path": format!("/tmp/{id}")}).to_string(),
        },
        ModelEvent::ToolCallEnd { index: 0 },
        ModelEvent::Done(FinishReason::ToolUse),
    ]
}

fn answer(id: &str, text: &str) -> Vec<ModelEvent> {
    vec![
        ModelEvent::Start {
            model_call_id: id.into(),
        },
        ModelEvent::TextStart,
        ModelEvent::TextDelta(text.into()),
        ModelEvent::TextEnd,
        ModelEvent::Done(FinishReason::Stop),
    ]
}

fn request(
    state: Option<pb::ConversationStateStructure>,
    context: &str,
    model: &str,
) -> pb::AgentClientMessage {
    pb::AgentClientMessage {
        message: Some(pb::agent_client_message::Message::RunRequest(
            pb::AgentRunRequest {
                conversation_id: Some("replay-conversation".into()),
                conversation_state: state,
                requested_model: Some(pb::RequestedModel {
                    model_id: model.into(),
                    ..Default::default()
                }),
                action: Some(pb::ConversationAction {
                    action: Some(pb::conversation_action::Action::UserMessageAction(
                        pb::UserMessageAction {
                            user_message: Some(pb::UserMessage {
                                text: "continue the task".into(),
                                message_id: "same-user-message".into(),
                                mode: pb::AgentMode::Agent as i32,
                                ..Default::default()
                            }),
                            request_context: Some(pb::RequestContext {
                                rules: vec![pb::CursorRule {
                                    content: context.into(),
                                    ..Default::default()
                                }],
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )),
    }
}

async fn run(
    registry: &TransportRegistry,
    id: &str,
    request: pb::AgentClientMessage,
) -> pb::ConversationStateStructure {
    run_with_reads(registry, id, request, &[]).await
}

async fn run_with_reads(
    registry: &TransportRegistry,
    id: &str,
    request: pb::AgentClientMessage,
    expected_paths: &[&str],
) -> pb::ConversationStateStructure {
    let mut reads = 0;
    let handle = registry.get_or_create(id).await.unwrap();
    let mut output = handle.subscribe();
    handle
        .command(TransportCommand::Append {
            seqno: 0,
            message: Box::new(request),
        })
        .await
        .unwrap();
    let mut seqno = 1;
    let mut checkpoint = None;
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(10), output.recv())
            .await
            .unwrap()
            .unwrap();
        let (flags, payload) = connect::decode_frames(&frame).unwrap().pop().unwrap();
        if flags & connect::END_STREAM_FLAG != 0 {
            let terminal: serde_json::Value = serde_json::from_slice(&payload).unwrap();
            assert!(terminal.get("error").is_none(), "{terminal}");
            assert_eq!(
                reads,
                expected_paths.len(),
                "unexpected Read dispatch count"
            );
            return checkpoint.expect("completed run publishes a checkpoint");
        }
        let server = pb::AgentServerMessage::decode(payload).unwrap();
        match server.message {
            Some(pb::agent_server_message::Message::ConversationCheckpointUpdate(state)) => {
                checkpoint = Some(state)
            }
            Some(pb::agent_server_message::Message::ExecServerMessage(exec)) => {
                let Some(pb::exec_server_message::Message::ReadArgs(args)) = exec.message else {
                    panic!("expected a Read request");
                };
                assert_eq!(expected_paths.get(reads).copied(), Some(args.path.as_str()));
                reads += 1;
                handle
                    .command(TransportCommand::Append {
                        seqno,
                        message: Box::new(pb::AgentClientMessage {
                            message: Some(pb::agent_client_message::Message::ExecClientMessage(
                                pb::ExecClientMessage {
                                    id: exec.id,
                                    message: Some(pb::exec_client_message::Message::ReadResult(
                                        pb::ReadResult {
                                            result: Some(pb::read_result::Result::Success(
                                                pb::ReadSuccess {
                                                    path: args.path,
                                                    output: Some(
                                                        pb::read_success::Output::Content(
                                                            "committed tool result".into(),
                                                        ),
                                                    ),
                                                    ..Default::default()
                                                },
                                            )),
                                        },
                                    )),
                                    ..Default::default()
                                },
                            )),
                        }),
                    })
                    .await
                    .unwrap();
                seqno += 1;
            }
            Some(pb::agent_server_message::Message::KvServerMessage(kv)) => {
                assert!(
                    matches!(
                        kv.message,
                        Some(pb::kv_server_message::Message::SetBlobArgs(_))
                    ),
                    "history blobs must already be local"
                );
                handle
                    .command(TransportCommand::Append {
                        seqno,
                        message: Box::new(pb::AgentClientMessage {
                            message: Some(pb::agent_client_message::Message::KvClientMessage(
                                pb::KvClientMessage {
                                    id: kv.id,
                                    message: Some(pb::kv_client_message::Message::SetBlobResult(
                                        pb::SetBlobResult { error: None },
                                    )),
                                },
                            )),
                        }),
                    })
                    .await
                    .unwrap();
                seqno += 1;
            }
            _ => {}
        }
    }
}
