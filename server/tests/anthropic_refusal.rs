//! Exercises Anthropic refusal through HTTP, recording, Run, and Cursor output.
#[path = "support/fixtures.rs"]
mod fixtures;

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{http::header, routing::post, Router};
use base64::{engine::general_purpose::STANDARD_NO_PAD, Engine};
use cursor_server::{
    cursor::{
        prompting::{PromptAssets, PromptCompiler},
        protocol::{
            connect,
            proto::{agent::v1 as pb, aiserver::v1 as ai},
        },
        TransportCommand, TransportRegistry,
    },
    model::{ConversationId, MessageContent, ModelConfigInput, ModelType, OPENAI_CHAT_ENDPOINT},
    network::NetworkClients,
    plugin::{PluginRegistry, PluginRuntime},
    provider::ProviderRouter,
};
use prost::Message;
use serde_json::{json, Value};

#[tokio::test]
async fn refusal_is_visible_nonretryable_and_recorded_with_upstream_details() {
    assert_response(
        "refusal",
        Some(json!({
            "category": "reasoning_extraction", "explanation": "request rejected"
        })),
        vec![],
        vec![],
        true,
    )
    .await;
}

#[tokio::test]
async fn refusal_overrides_partial_tool_blocks_without_executing_them() {
    assert_response(
        "refusal",
        Some(json!({"category": "reasoning_extraction"})),
        tool_block(false),
        vec![],
        true,
    )
    .await;
}

#[tokio::test]
async fn refusal_overrides_completed_valid_tool_blocks_without_executing_them() {
    assert_response(
        "refusal",
        Some(json!({"category": "reasoning_extraction"})),
        tool_block(true),
        vec![],
        true,
    )
    .await;
}

#[tokio::test]
async fn refusal_without_details_is_still_a_terminal_provider_failure() {
    assert_response("refusal", None, vec![], vec![], true).await;
}

#[tokio::test]
async fn refusal_closes_partial_thinking_and_text_before_reporting_failure() {
    assert_response("refusal", Some(Value::Null), vec![
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"partial thinking"}}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"text"}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"partial response"}}),
    ], vec![], true).await;
}

#[tokio::test]
async fn later_stop_cannot_overwrite_refusal() {
    assert_response(
        "refusal",
        None,
        tool_block(true),
        vec![json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}})],
        true,
    )
    .await;
}

#[tokio::test]
async fn eof_after_refusal_cannot_turn_it_into_success() {
    assert_response(
        "refusal",
        Some(json!({"category":"reasoning_extraction"})),
        tool_block(true),
        vec![],
        false,
    )
    .await;
}

#[tokio::test]
async fn normal_end_turn_still_completes_successfully() {
    assert_response("end_turn", None, vec![], vec![], true).await;
}

fn tool_block(complete: bool) -> Vec<Value> {
    let mut events = vec![
        json!({"type":"content_block_start", "index":0,
            "content_block":{"type":"tool_use", "id":"must-not-run", "name":"Shell"}}),
        json!({"type":"content_block_delta", "index":0,
            "delta":{"type":"input_json_delta", "partial_json": if complete {
                "{\"command\":\"echo should-not-run\"}"
            } else { "{\"command\":\"echo should-not-run\"" }}}),
    ];
    if complete {
        events.push(json!({"type":"content_block_stop", "index":0}));
    }
    events
}

async fn assert_response(
    stop_reason: &str,
    details: Option<Value>,
    prefix: Vec<Value>,
    suffix: Vec<Value>,
    terminal: bool,
) {
    let (_directory, store) = fixtures::temp_store().await;
    let requests = Arc::new(AtomicUsize::new(0));
    let request_counter = requests.clone();
    let mut events = vec![json!({
        "type": "message_start",
        "message": {"usage": {"input_tokens": 12, "output_tokens": 0}}
    })];
    let partial_thinking = prefix.iter().any(|event| {
        event.pointer("/delta/type").and_then(Value::as_str) == Some("thinking_delta")
    });
    events.extend(prefix);
    let mut delta = json!({"stop_reason":stop_reason});
    if let Some(details) = &details {
        delta["stop_details"] = details.clone();
    }
    events.push(json!({"type":"message_delta", "delta":delta,
        "usage":{"output_tokens":7}}));
    events.extend(suffix);
    if terminal {
        events.push(json!({"type":"message_stop"}));
    }
    let body = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>();
    let upstream = Router::new().route(
        "/v1/messages",
        post(move || {
            let body = body.clone();
            let requests = request_counter.clone();
            async move {
                requests.fetch_add(1, Ordering::SeqCst);
                ([(header::CONTENT_TYPE, "text/event-stream")], body)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let model = store
        .create_model(&ModelConfigInput {
            sort_order: 0,
            display_name: "Refusal test".into(),
            group_name: None,
            model_type: ModelType::Anthropic,
            base_url: format!("http://{address}/v1/messages"),
            use_full_url: true,
            api_key: "local-test".into(),
            tooltip_data: "Local refusal fixture".into(),
            model_id: "claude-local-test".into(),
            reasoning_effort: None,
            openai_endpoint: OPENAI_CHAT_ENDPOINT.into(),
            openai_extra_params_enabled: false,
            openai_extra_params: json!({}),
            custom_headers_enabled: false,
            custom_headers: json!({}),
            anthropic_extra_params_enabled: false,
            anthropic_extra_params: json!({}),
            context_window_tokens: None,
            max_completion_tokens: None,
            anthropic_max_tokens: None,
            anthropic_thinking_effort: None,
            thinking_budget_tokens: None,
        })
        .await
        .unwrap();
    let plugins = PluginRegistry::managed(
        store.clone(),
        PluginRuntime::managed().unwrap(),
        "0.1.0".into(),
    )
    .unwrap();
    let provider = ProviderRouter::new(
        store.clone(),
        plugins,
        NetworkClients::new(store.clone()),
        Duration::from_secs(5),
        Duration::from_secs(5),
    );
    let assets =
        PromptAssets::load(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("prompt/cursor"))
            .unwrap();
    let registry = TransportRegistry::new(
        store.clone(),
        Arc::new(provider),
        PromptCompiler::new(assets),
    );
    let handle = registry.get_or_create("refusal-request").await.unwrap();
    let mut output = handle.subscribe();
    handle
        .command(TransportCommand::Append {
            seqno: 0,
            message: Box::new(client_run(&model.model_hash)),
        })
        .await
        .unwrap();
    let mut seqno = 1;
    let mut turn_ended = false;
    let mut thinking_completed = false;
    let mut partial_text = String::new();
    let mut exec_sent = false;
    let mut pending_tools = false;
    let end = loop {
        let frame = tokio::time::timeout(Duration::from_secs(10), output.recv())
            .await
            .unwrap()
            .expect("Cursor must emit an explicit terminal outcome");
        let (flags, payload) = connect::decode_frames(&frame).unwrap().pop().unwrap();
        if flags & connect::END_STREAM_FLAG != 0 {
            break serde_json::from_slice::<Value>(&payload).unwrap();
        }
        let message = pb::AgentServerMessage::decode(payload).unwrap();
        match message.message {
            Some(pb::agent_server_message::Message::KvServerMessage(kv)) => {
                handle
                    .command(TransportCommand::Append {
                        seqno,
                        message: Box::new(kv_ack(kv.id)),
                    })
                    .await
                    .unwrap();
                seqno += 1;
            }
            Some(pb::agent_server_message::Message::InteractionUpdate(update)) => {
                turn_ended |= matches!(
                    update.message,
                    Some(pb::interaction_update::Message::TurnEnded(_))
                );
                thinking_completed |= matches!(
                    update.message,
                    Some(pb::interaction_update::Message::ThinkingCompleted(_))
                );
                if let Some(pb::interaction_update::Message::TextDelta(delta)) = update.message {
                    partial_text.push_str(&delta.text);
                }
            }
            Some(pb::agent_server_message::Message::ExecServerMessage(_)) => {
                exec_sent = true;
                break json!({"unexpected":"tool execution before refusal"});
            }
            Some(pb::agent_server_message::Message::ConversationCheckpointUpdate(state)) => {
                pending_tools |= !state.pending_tool_calls.is_empty();
                if pending_tools && stop_reason == "refusal" {
                    break json!({"unexpected":"staged assistant/tool checkpoint after refusal"});
                }
            }
            _ => {}
        }
    };
    server.abort();
    assert_eq!(
        requests.load(Ordering::SeqCst),
        1,
        "terminal refusal must not retry"
    );
    assert!(!exec_sent, "refused tool blocks must never execute");
    if stop_reason == "refusal" {
        assert!(
            !pending_tools,
            "refusal must not publish staged assistant/tool output"
        );
    }
    let calls = store.llm_calls(10).await.unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].input_tokens, Some(12));
    assert_eq!(calls[0].output_tokens, Some(7));
    if stop_reason == "refusal" {
        assert!(!turn_ended, "refusal must not produce successful TurnEnded");
        if partial_thinking {
            assert!(
                thinking_completed,
                "refusal must close the visible thinking block"
            );
            assert_eq!(partial_text, "partial response");
        }
        assert_eq!(end["error"]["code"], "unavailable", "{end}");
        let message = end["error"]["message"].as_str().unwrap();
        assert!(
            message.contains("Anthropic") && message.contains("refusal"),
            "{message}"
        );
        if let Some(details) = details.as_ref().and_then(Value::as_object) {
            for value in details.values() {
                assert!(
                    message.contains(value.as_str().unwrap()),
                    "upstream details lost: {message}"
                );
            }
        }
        let encoded = end["error"]["details"][0]["value"].as_str().unwrap();
        let decoded = STANDARD_NO_PAD.decode(encoded).unwrap();
        let error = ai::ErrorDetails::decode(decoded.as_slice()).unwrap();
        assert_eq!(error.error, ai::error_details::Error::ProviderError as i32);
        let custom = error.details.unwrap();
        assert_eq!(custom.is_retryable, Some(false));
        assert_eq!(custom.should_show_immediate_error, Some(true));
        assert_eq!(custom.detail, message);
        assert_eq!(calls[0].status, "error");
        assert_eq!(calls[0].finish_reason.as_deref(), Some("refusal"));
        assert_eq!(calls[0].error_kind.as_deref(), Some("provider"));
        assert_eq!(calls[0].error_message.as_deref(), Some(message));
        let messages = store
            .load_current_messages(&ConversationId::new("refusal-conversation"))
            .await
            .unwrap();
        assert!(
            !messages.iter().any(|message| matches!(
                message.content,
                MessageContent::Assistant { .. } | MessageContent::ToolResult(_)
            )),
            "refusal must not commit an assistant response or tool result"
        );
    } else {
        assert!(turn_ended);
        assert_eq!(end, json!({}));
        assert_eq!(calls[0].status, "completed");
        assert_eq!(calls[0].finish_reason.as_deref(), Some("stop"));
    }
    assert!(tokio::time::timeout(Duration::from_secs(1), output.recv())
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn routed_summary_request_disables_saved_thinking_without_changing_history() {
    use cursor_server::{
        model::{ModelInvocation, ModelRequest, ModelSpec, PromptSpec},
        provider::Provider,
    };
    use futures_util::StreamExt;

    let (_directory, store) = fixtures::temp_store().await;
    let (sender, mut bodies) = tokio::sync::mpsc::unbounded_channel();
    let upstream = Router::new().route("/v1/messages", post(move |axum::Json(body): axum::Json<Value>| {
        let sender = sender.clone();
        async move {
            sender.send(body).unwrap();
            ([(header::CONTENT_TYPE, "text/event-stream")],
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\ndata: {\"type\":\"message_stop\"}\n\n")
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
    let config: ModelConfigInput = serde_json::from_value(json!({
        "display_name":"Thinking override test", "type":"anthropic",
        "base_url":format!("http://{address}/v1/messages"), "use_full_url":true,
        "api_key":"local-test", "tooltip_data":"Local thinking override fixture",
        "model_id":"claude-local-test", "anthropic_thinking_effort":"xhigh"
    }))
    .unwrap();
    let configured = store.create_model(&config).await.unwrap();
    let plugins = PluginRegistry::managed(
        store.clone(),
        PluginRuntime::managed().unwrap(),
        "0.1.0".into(),
    )
    .unwrap();
    let provider = ProviderRouter::new(
        store.clone(),
        plugins,
        NetworkClients::new(store),
        Duration::from_secs(5),
        Duration::from_secs(5),
    );
    let mut requests = Vec::new();
    for (index, summary) in [false, true].into_iter().enumerate() {
        let mut model = ModelSpec::new(configured.model_hash.clone());
        if summary {
            model.reasoning.enabled = Some(false);
            model.reasoning.effort = None;
            model.max_output_tokens = Some(4096);
        }
        let events = provider
            .stream(
                ModelInvocation {
                    call_id: format!("thinking-override:{index}"),
                    run_id: "thinking-override".into(),
                    conversation_id: "thinking-override".into(),
                    prompt_cache_enabled: true,
                    provider_call_index: index as u64,
                    request: ModelRequest {
                        prompt: PromptSpec {
                            instructions: "Stable instructions".into(),
                            tools: vec![],
                        },
                        model,
                        history: vec![],
                    },
                },
                tokio_util::sync::CancellationToken::new(),
            )
            .collect::<Vec<_>>()
            .await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        requests.push(bodies.recv().await.unwrap());
    }
    server.abort();
    assert_eq!(
        requests[0]["thinking"],
        json!({"type":"adaptive","display":"summarized"})
    );
    assert_eq!(requests[0]["output_config"]["effort"], "xhigh");
    assert!(requests[1].get("thinking").is_none());
    assert!(requests[1].get("output_config").is_none());
    assert_eq!(requests[1]["max_tokens"], 4096);
    assert_eq!(requests[0]["messages"], requests[1]["messages"]);
    assert_eq!(requests[0]["system"], requests[1]["system"]);
}

fn client_run(model: &str) -> pb::AgentClientMessage {
    pb::AgentClientMessage {
        message: Some(pb::agent_client_message::Message::RunRequest(
            pb::AgentRunRequest {
                action: Some(pb::ConversationAction {
                    action: Some(pb::conversation_action::Action::UserMessageAction(
                        pb::UserMessageAction {
                            user_message: Some(pb::UserMessage {
                                text: "Run a local check".into(),
                                message_id: "refusal-user".into(),
                                mode: pb::AgentMode::Agent as i32,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                }),
                conversation_id: Some("refusal-conversation".into()),
                run_id: Some("refusal-request".into()),
                requested_model: Some(pb::RequestedModel {
                    model_id: model.into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )),
    }
}

fn kv_ack(id: u32) -> pb::AgentClientMessage {
    pb::AgentClientMessage {
        message: Some(pb::agent_client_message::Message::KvClientMessage(
            pb::KvClientMessage {
                id,
                message: Some(pb::kv_client_message::Message::SetBlobResult(
                    pb::SetBlobResult { error: None },
                )),
            },
        )),
    }
}
