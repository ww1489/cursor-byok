//! Captures actual provider request bodies for conversation and connectivity cache behavior.
#[path = "support/fixtures.rs"]
mod fixtures;

use axum::{routing::post, Json, Router};
use cursor_server::{
    config::{ProviderConfig, ProviderKind},
    control::ControlService,
    model::{
        ModelConfigInput, ModelInvocation, ModelRequest, ModelSpec, PromptSpec,
        OPENAI_CHAT_ENDPOINT, OPENAI_RESPONSES_ENDPOINT,
    },
    network::NetworkClients,
    plugin::{PluginRegistry, PluginRuntime},
    provider::{build_provider, ProviderRouter},
};
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::{sync::Arc, time::Duration};
use tokio_util::sync::CancellationToken;

async fn capture(
    kind: ProviderKind,
) -> (
    ProviderConfig,
    tokio::sync::mpsc::UnboundedReceiver<Value>,
    tokio::task::JoinHandle<()>,
) {
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    let response = match kind {
        ProviderKind::OpenAiChat => "data: {\"choices\":[{\"delta\":{\"content\":\"1 2 3\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        ProviderKind::OpenAiResponses => "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"1 2 3\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{}}\n\n",
        ProviderKind::Anthropic => unreachable!(),
    };
    let router = Router::new().route(
        "/",
        post(move |Json(body): Json<Value>| {
            let sender = sender.clone();
            async move {
                sender.send(body).unwrap();
                ([("content-type", "text/event-stream")], response)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (
        ProviderConfig {
            kind,
            request_url: format!("http://{address}/"),
            api_key: "local-test".into(),
            custom_headers: Default::default(),
            max_output_tokens: None,
            request_timeout: Duration::from_secs(5),
            allowed_body_fields: None,
        },
        receiver,
        server,
    )
}

async fn conversation_bodies(kind: ProviderKind, model: &str) -> Vec<Value> {
    let (config, mut captured, server) = capture(kind).await;
    let provider = build_provider(&config).unwrap();
    let mut bodies = vec![];
    for (conversation, run, call, index) in [
        ("conversation-a", "run-1", "call-1", 0),
        ("conversation-a", "run-1", "call-1-retry", 0),
        ("conversation-a", "run-1", "call-2-tool-round", 1),
        ("conversation-a", "run-2", "call-3-next-turn", 0),
        ("conversation-b", "run-3", "call-4", 0),
    ] {
        let invocation = ModelInvocation {
            call_id: call.into(),
            run_id: run.into(),
            conversation_id: conversation.into(),
            prompt_cache_enabled: true,
            provider_call_index: index,
            request: ModelRequest {
                prompt: PromptSpec {
                    instructions: "Stable instructions".into(),
                    tools: vec![],
                },
                model: ModelSpec::new(model),
                history: vec![],
            },
        };
        let events = provider
            .stream(invocation, CancellationToken::new())
            .collect::<Vec<_>>()
            .await;
        assert!(events.iter().all(Result::is_ok), "{events:?}");
        bodies.push(captured.recv().await.unwrap());
    }
    server.abort();
    bodies
}

async fn assert_conversation_keys(kind: ProviderKind) {
    let bodies = conversation_bodies(kind, "gpt-test").await;
    let keys = bodies
        .iter()
        .map(|body| body.get("prompt_cache_key").cloned())
        .collect::<Vec<_>>();
    assert!(
        keys[0].is_some(),
        "conversation requests need a cache key: {bodies:?}"
    );
    assert_eq!(&keys[..4], vec![keys[0].clone(); 4]);
    assert_ne!(
        keys[0], keys[4],
        "different conversations must not share a cache key"
    );
    assert_eq!(keys[0], Some(json!("cursor:conversation-a")));
    assert_eq!(keys[4], Some(json!("cursor:conversation-b")));
}

#[tokio::test]
async fn chat_cache_keys_follow_conversations_turns_tool_rounds_and_retries() {
    assert_conversation_keys(ProviderKind::OpenAiChat).await;
}

#[tokio::test]
async fn responses_cache_keys_follow_conversations_turns_tool_rounds_and_retries() {
    assert_conversation_keys(ProviderKind::OpenAiResponses).await;
}

#[tokio::test]
async fn non_gpt_models_continue_to_omit_cache_keys() {
    for kind in [ProviderKind::OpenAiChat, ProviderKind::OpenAiResponses] {
        for body in conversation_bodies(kind, "qwen-test").await {
            assert!(body.get("prompt_cache_key").is_none(), "{body}");
        }
    }
}

async fn assert_connectivity_probe_omits_key(kind: ProviderKind) {
    let endpoint = match kind {
        ProviderKind::OpenAiChat => OPENAI_CHAT_ENDPOINT,
        ProviderKind::OpenAiResponses => OPENAI_RESPONSES_ENDPOINT,
        ProviderKind::Anthropic => unreachable!(),
    };
    let (config, mut captured, server) = capture(kind).await;
    let (_directory, store) = fixtures::temp_store().await;
    let input: ModelConfigInput = serde_json::from_value(json!({
        "display_name":"Local cache probe", "type":"openai",
        "base_url":config.request_url, "use_full_url":true,
        "api_key":"local-test", "tooltip_data":"Local cache probe",
        "model_id":"gpt-test", "openai_endpoint":endpoint
    }))
    .unwrap();
    let model = store.create_model(&input).await.unwrap();
    let runtime = PluginRuntime::managed().unwrap();
    let plugins = PluginRegistry::managed(store.clone(), runtime.clone(), "0.1.0".into()).unwrap();
    let clients = NetworkClients::new(store.clone());
    let provider = ProviderRouter::new(
        store.clone(),
        plugins.clone(),
        clients.clone(),
        Duration::from_secs(5),
        Duration::from_secs(5),
    );
    let control = ControlService::new(
        store.clone(),
        Arc::new(provider),
        runtime,
        plugins,
        clients,
        "0.1.0".into(),
    )
    .unwrap();
    let result = control
        .test_model(&model.model_hash, "local-cache-probe")
        .await
        .unwrap();
    assert_eq!(result.output, "1 2 3");
    let body = captured.recv().await.unwrap();
    server.abort();
    assert_eq!(
        body["model"], "gpt-test",
        "probe must traverse model routing"
    );
    assert!(
        body.get("prompt_cache_key").is_none(),
        "connectivity probe must omit prompt_cache_key: {body}"
    );
}

#[tokio::test]
async fn chat_control_connectivity_probe_omits_cache_key() {
    assert_connectivity_probe_omits_key(ProviderKind::OpenAiChat).await;
}

#[tokio::test]
async fn responses_control_connectivity_probe_omits_cache_key() {
    assert_connectivity_probe_omits_key(ProviderKind::OpenAiResponses).await;
}
