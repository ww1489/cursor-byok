//! Exercises Responses text reconciliation through the HTTP/SSE provider boundary.
use std::time::Duration;

use axum::{routing::post, Router};
use cursor_server::{
    config::{ProviderConfig, ProviderKind},
    model::{ModelInvocation, ModelRequest, ModelSpec, PromptSpec},
    provider::{build_provider, FinishReason, ModelEvent},
};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

fn item_done(index: u64, text: &str) -> Value {
    json!({"type":"response.output_item.done", "output_index":index,
        "item":{"type":"message", "content":[{"type":"output_text", "text":text}]}})
}

async fn text_events(mut events: Vec<Value>) -> Vec<ModelEvent> {
    events.push(json!({"type":"response.completed", "response":{}}));
    let body = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>();
    let router = Router::new().route(
        "/",
        post(move || {
            let body = body.clone();
            async move { ([("content-type", "text/event-stream")], body) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let provider = build_provider(&ProviderConfig {
        kind: ProviderKind::OpenAiResponses,
        request_url: format!("http://{address}/"),
        api_key: "local-test".into(),
        custom_headers: Default::default(),
        max_output_tokens: None,
        request_timeout: Duration::from_secs(5),
        allowed_body_fields: None,
    })
    .unwrap();
    let events = provider
        .stream(
            ModelInvocation {
                call_id: "text-call".into(),
                run_id: "text-run".into(),
                conversation_id: "text-conversation".into(),
                prompt_cache_enabled: true,
                provider_call_index: 0,
                request: ModelRequest {
                    prompt: PromptSpec {
                        instructions: String::new(),
                        tools: vec![],
                    },
                    model: ModelSpec::new("gpt-test"),
                    history: vec![],
                },
            },
            CancellationToken::new(),
        )
        .collect::<Vec<_>>()
        .await;
    server.abort();
    let events = events
        .into_iter()
        .collect::<cursor_server::Result<Vec<_>>>()
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(ModelEvent::Done(FinishReason::Stop))
    ));
    events
        .into_iter()
        .filter(|event| {
            matches!(
                event,
                ModelEvent::TextStart | ModelEvent::TextDelta(_) | ModelEvent::TextEnd
            )
        })
        .collect()
}

fn block(text: &str) -> Vec<ModelEvent> {
    vec![
        ModelEvent::TextStart,
        ModelEvent::TextDelta(text.into()),
        ModelEvent::TextEnd,
    ]
}

#[tokio::test]
async fn done_only_later_output_item_is_not_dropped() {
    let actual = text_events(vec![item_done(0, "Checking. "), item_done(2, "All clear.")]).await;
    let expected = [block("Checking. "), block("All clear.")].concat();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn later_output_item_repairs_truncated_deltas() {
    let actual = text_events(vec![
        item_done(0, "Checking. "),
        json!({"type":"response.output_text.delta","output_index":2,"content_index":0,"delta":"All "}),
        json!({"type":"response.output_text.done","output_index":2,"content_index":0,"text":"All clear."}),
        item_done(2, "All clear."),
    ]).await;
    let mut expected = block("Checking. ");
    expected.extend([
        ModelEvent::TextStart,
        ModelEvent::TextDelta("All ".into()),
        ModelEvent::TextDelta("clear.".into()),
        ModelEvent::TextEnd,
    ]);
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn repeated_done_reports_do_not_duplicate_text() {
    let actual = text_events(vec![
        json!({"type":"response.output_text.done","output_index":0,"content_index":0,"text":"All clear."}),
        item_done(0, "All clear."), item_done(0, "All clear."),
    ]).await;
    assert_eq!(actual, block("All clear."));
}

#[tokio::test]
async fn normal_deltas_and_indexless_done_preserve_text() {
    let actual = text_events(vec![
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"All "}),
        json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"clear."}),
        json!({"type":"response.output_text.done","text":"All clear."}),
        item_done(0, "All clear."),
    ]).await;
    assert_eq!(
        actual,
        vec![
            ModelEvent::TextStart,
            ModelEvent::TextDelta("All ".into()),
            ModelEvent::TextDelta("clear.".into()),
            ModelEvent::TextEnd
        ]
    );
}
