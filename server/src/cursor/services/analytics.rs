//! Implements Cursor analytics endpoints and event handling.
use axum::{
    body::{Body, Bytes},
    extract::Extension,
    http::{header, HeaderValue, Request, Response, StatusCode},
};
use base64::{engine::general_purpose::STANDARD, Engine};
use bytes::{BufMut, BytesMut};
use prost::Message;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::{api::cursor::proxy, Error, Result};

pub const BOOTSTRAP_STATSIG_PATH: &str = "/aiserver.v1.AnalyticsService/BootstrapStatsig";
const BACKEND_GATES: [(&str, bool); 2] = [
    ("nal_agent_retries", true),
    ("agent_host_local_loop", false),
];

#[derive(Clone, PartialEq, Message)]
struct BootstrapStatsigResponse {
    #[prost(string, tag = "1")]
    config: String,
    #[prost(uint64, tag = "2")]
    generated_at_ms: u64,
}

pub async fn bootstrap_statsig(
    Extension(upstream): Extension<proxy::CursorProxy>,
    request: Request<Body>,
) -> Result<Response<Body>> {
    match proxy::forward_buffered(&upstream, request).await {
        Ok(response) if response.status.is_success() => match patch_upstream(response) {
            Ok(response) => Ok(response),
            Err(error) => {
                tracing::warn!(%error, "Cursor Statsig bootstrap was invalid; using local bootstrap");
                local_response()
            }
        },
        Ok(response) => {
            tracing::warn!(status = %response.status, "Cursor Statsig bootstrap was rejected; using local bootstrap");
            local_response()
        }
        Err(error) => {
            tracing::warn!(%error, "Cursor Statsig bootstrap was unavailable; using local bootstrap");
            local_response()
        }
    }
}

fn patch_upstream(response: proxy::BufferedResponse) -> Result<Response<Body>> {
    let (framed, payload) = unary_payload(&response.body)?;
    let mut message = BootstrapStatsigResponse::decode(payload)?;
    let mut config = serde_json::from_str::<Value>(&message.config)?;
    apply_backend_gates(&mut config)?;
    message.config = serde_json::to_string(&config)?;
    Ok(response.with_body(encode_unary(&message, framed)))
}

fn local_response() -> Result<Response<Body>> {
    let generated_at_ms = chrono::Utc::now().timestamp_millis() as u64;
    let mut config = json!({
        "feature_gates": {},
        "dynamic_configs": {},
        "layer_configs": {},
        "user": {
            "userID": "local_ultra",
            "customIDs": { "localUserID": "local_ultra" }
        },
        "has_updates": true,
        "hash_used": "none",
        "sdkParams": {
            "stableID": "local_ultra",
            "disableDiagnosticsLogging": true
        },
        "time": generated_at_ms
    });
    apply_backend_gates(&mut config)?;
    let message = BootstrapStatsigResponse {
        config: serde_json::to_string(&config)?,
        generated_at_ms,
    };
    let body = message.encode_to_vec();
    let mut response = Response::new(Body::from(body.clone()));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/proto"),
    );
    response.headers_mut().insert(
        header::CONTENT_LENGTH,
        body.len()
            .to_string()
            .parse()
            .expect("body length is a valid header value"),
    );
    Ok(response)
}

fn apply_backend_gates(config: &mut Value) -> Result<()> {
    let overrides = BACKEND_GATES.map(|(name, value)| (statsig_key(config, name), value));
    let root = config
        .as_object_mut()
        .ok_or_else(|| Error::Protocol("Statsig bootstrap config must be an object".into()))?;
    let gates = root
        .entry("feature_gates")
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| Error::Protocol("Statsig feature_gates must be an object".into()))?;
    for (key, value) in overrides {
        if let Some(gate) = gates.get_mut(&key).and_then(Value::as_object_mut) {
            gate.insert("value".into(), Value::Bool(value));
        } else {
            gates.insert(key.clone(), local_gate(&key, value));
        }
    }
    Ok(())
}

fn statsig_key(config: &Value, name: &str) -> String {
    match config.get("hash_used").and_then(Value::as_str) {
        Some("djb2") => djb2(name),
        Some("sha256") => STANDARD.encode(Sha256::digest(name.as_bytes())),
        _ => name.to_owned(),
    }
}

fn djb2(value: &str) -> String {
    value
        .encode_utf16()
        .fold(0_u32, |hash, character| {
            hash.wrapping_mul(31).wrapping_add(u32::from(character))
        })
        .to_string()
}

fn local_gate(name: &str, value: bool) -> Value {
    let rule = if value {
        "local_enabled"
    } else {
        "local_disabled"
    };
    json!({
        "name": name,
        "value": value,
        "rule_id": rule,
        "ruleID": rule,
        "group_name": rule,
        "groupName": rule,
        "secondary_exposures": [],
        "secondaryExposures": [],
        "undelegated_secondary_exposures": [],
        "undelegatedSecondaryExposures": [],
        "is_device_based": false,
        "isDeviceBased": false,
        "id_type": "userID",
        "idType": "userID"
    })
}

fn unary_payload(body: &Bytes) -> Result<(bool, &[u8])> {
    if body.len() < 5 {
        return Ok((false, body));
    }
    let flags = body[0];
    let length = u32::from_be_bytes([body[1], body[2], body[3], body[4]]) as usize;
    if length != body.len() - 5 {
        return Ok((false, body));
    }
    if flags != 0 {
        return Err(Error::Protocol(format!(
            "cannot patch compressed or terminal Statsig frame: flags={flags}"
        )));
    }
    Ok((true, &body[5..]))
}

fn encode_unary(message: &impl Message, framed: bool) -> Bytes {
    let payload = message.encode_to_vec();
    if !framed {
        return Bytes::from(payload);
    }
    let mut output = BytesMut::with_capacity(5 + payload.len());
    output.put_u8(0);
    output.put_u32(payload.len() as u32);
    output.extend_from_slice(&payload);
    output.freeze()
}

#[cfg(test)]
mod tests {
    use axum::{body::to_bytes, http::HeaderMap};

    use super::*;

    fn upstream(config: Value, framed: bool) -> proxy::BufferedResponse {
        let message = BootstrapStatsigResponse {
            config: config.to_string(),
            generated_at_ms: 123456789,
        };
        let payload = message.encode_to_vec();
        let body = if framed {
            let mut body = vec![0];
            body.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            body.extend_from_slice(&payload);
            body
        } else {
            payload
        };
        let mut headers = HeaderMap::new();
        headers.insert("x-upstream", HeaderValue::from_static("preserved"));
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/proto"),
        );
        headers.insert(header::CONTENT_LENGTH, body.len().into());
        proxy::BufferedResponse {
            status: StatusCode::CREATED,
            headers,
            body: body.into(),
        }
    }

    async fn decode_response(response: Response<Body>, framed: bool) -> (Value, u64) {
        let (parts, body) = response.into_parts();
        let body = to_bytes(body, usize::MAX).await.unwrap();
        assert_eq!(
            parts.headers[header::CONTENT_LENGTH],
            body.len().to_string()
        );
        let payload = if framed {
            assert_eq!(body[0], 0);
            assert_eq!(
                u32::from_be_bytes(body[1..5].try_into().unwrap()) as usize,
                body.len() - 5
            );
            &body[5..]
        } else {
            &body[..]
        };
        let message = BootstrapStatsigResponse::decode(payload).unwrap();
        (
            serde_json::from_str(&message.config).unwrap(),
            message.generated_at_ms,
        )
    }

    #[tokio::test]
    async fn upstream_response_selects_backend_loop_and_preserves_config() {
        for (hash, retries, local_loop) in [
            ("none", "nal_agent_retries", "agent_host_local_loop"),
            ("djb2", "101914982", "1967931573"),
            (
                "sha256",
                "ifvjhhnfrCEApPQP1Pgv02EJdaWKslFkfOhSOAezhxk=",
                "pL49GCl+NNaNm8gwzyKmb8/Gz7VEiiUMVG56Nk3v+d0=",
            ),
        ] {
            for framed in [false, true] {
                let config = json!({
                    "hash_used": hash,
                    "feature_gates": {
                        (retries): {"name": "upstream-retries", "value": false, "ruleID": "r1", "unknown": [1, 2]},
                        (local_loop): {"name": "upstream-loop", "value": true, "rule_id": "r2", "secondary_exposures": [{"gate": "other"}]},
                        "unrelated": {"value": true}
                    },
                    "dynamic_configs": {"config": {"value": 42}},
                    "layer_configs": {"layer": {"value": {"limit": 7}}},
                    "user": {"userID": "upstream-user"},
                    "sdkParams": {"stableID": "upstream-id"},
                    "time": 123,
                    "unknown": ["keep"]
                });
                let mut expected = config.clone();
                expected["feature_gates"][retries]["value"] = json!(true);
                expected["feature_gates"][local_loop]["value"] = json!(false);
                let response = patch_upstream(upstream(config, framed)).unwrap();
                assert_eq!(response.status(), StatusCode::CREATED);
                assert_eq!(response.headers()["x-upstream"], "preserved");
                assert_eq!(
                    response.headers()[header::CONTENT_TYPE],
                    "application/proto"
                );
                let (actual, timestamp) = decode_response(response, framed).await;
                assert_eq!(actual["feature_gates"][local_loop]["value"], json!(false));
                assert_eq!(actual, expected, "hash={hash}, framed={framed}");
                assert_eq!(timestamp, 123456789);
                let response = patch_upstream(upstream(actual, framed)).unwrap();
                assert_eq!(decode_response(response, framed).await.0, expected);
            }
        }
    }

    #[tokio::test]
    async fn upstream_response_synthesizes_missing_or_malformed_gates() {
        for gates in [
            None,
            Some(json!({})),
            Some(json!({
                "nal_agent_retries": null,
                "agent_host_local_loop": "invalid"
            })),
        ] {
            let mut config = json!({"hash_used": "none"});
            if let Some(gates) = gates {
                config["feature_gates"] = gates;
            }
            let response = patch_upstream(upstream(config, false)).unwrap();
            let (actual, _) = decode_response(response, false).await;
            assert_eq!(
                actual["feature_gates"]["agent_host_local_loop"]["value"],
                json!(false)
            );
            for (name, value, rule) in [
                ("nal_agent_retries", true, "local_enabled"),
                ("agent_host_local_loop", false, "local_disabled"),
            ] {
                assert_eq!(
                    actual["feature_gates"][name],
                    json!({
                        "name": name,
                        "value": value,
                        "rule_id": rule,
                        "ruleID": rule,
                        "group_name": rule,
                        "groupName": rule,
                        "secondary_exposures": [],
                        "secondaryExposures": [],
                        "undelegated_secondary_exposures": [],
                        "undelegatedSecondaryExposures": [],
                        "is_device_based": false,
                        "isDeviceBased": false,
                        "id_type": "userID",
                        "idType": "userID"
                    })
                );
            }
        }
    }

    #[tokio::test]
    async fn local_response_selects_backend_loop() {
        let response = local_response().unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "application/proto"
        );
        let (config, timestamp) = decode_response(response, false).await;
        assert_eq!(
            config["feature_gates"]["agent_host_local_loop"]["value"],
            json!(false)
        );
        assert_eq!(
            config["feature_gates"]["nal_agent_retries"]["value"],
            json!(true)
        );
        assert_eq!(config["hash_used"], "none");
        assert_eq!(config["time"], timestamp);
        assert!(timestamp > 0);
        let (expected, _) = decode_response(
            patch_upstream(upstream(json!({"hash_used": "none"}), false)).unwrap(),
            false,
        )
        .await;
        assert_eq!(config["feature_gates"], expected["feature_gates"]);
    }

    #[test]
    fn invalid_upstream_bootstraps_remain_errors() {
        for config in [json!(null), json!([]), json!({"feature_gates": []})] {
            assert!(patch_upstream(upstream(config, false)).is_err());
        }
        for flags in [1, 2] {
            let mut response = upstream(json!({}), true);
            let mut body = response.body.to_vec();
            body[0] = flags;
            response.body = body.into();
            assert!(patch_upstream(response).is_err());
        }
        for body in [
            vec![0xff],
            BootstrapStatsigResponse {
                config: "invalid json".into(),
                generated_at_ms: 0,
            }
            .encode_to_vec(),
        ] {
            let mut response = upstream(json!({}), false);
            response.body = body.into();
            assert!(patch_upstream(response).is_err());
        }
    }
}
