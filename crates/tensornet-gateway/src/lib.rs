#![forbid(unsafe_code)]
//! OpenAI-compatible HTTP gateway for the local TensorNet swarm.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (JSON or SSE streaming)
//!
//! M2 scope: requests run on the in-process mock swarm. Unsupported OpenAI
//! sampling parameters are ignored; the mock engine is deterministic and
//! does not sample. Errors always use the OpenAI-style
//! `{"error": {"message", "type"}}` shape.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tensornet_node::{ChatOutcome, ChatRequest, Coordinator, NodeError};

/// Output token cap used when the request omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: u32 = 32;
/// Largest output token count the M2 gateway accepts.
pub const GATEWAY_MAX_TOKENS: u32 = 256;

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    kind: &'static str,
    message: String,
}

impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({
                "error": {
                    "message": self.message,
                    "type": self.kind,
                }
            })),
        )
            .into_response()
    }
}

impl From<NodeError> for ApiError {
    fn from(error: NodeError) -> Self {
        match error {
            NodeError::InvalidRequest(message) => Self::bad_request(message),
            NodeError::ModelNotHosted(model) => Self::new(
                StatusCode::NOT_FOUND,
                "model_not_found",
                format!("model not hosted by any online node: {model}"),
            ),
            NodeError::ConflictingModelDigest(model) => Self::new(
                StatusCode::CONFLICT,
                "conflicting_model_digest",
                format!("nodes advertise different digests for model {model}"),
            ),
            NodeError::NoPlacement(error) => Self::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "no_placement",
                error.to_string(),
            ),
            NodeError::InsufficientCredits { available, needed } => Self::new(
                StatusCode::PAYMENT_REQUIRED,
                "insufficient_credits",
                format!(
                    "need {needed} credits, available {available}; contribute idle capacity or ask for a sponsorship"
                ),
            ),
            NodeError::NoHealthyNode { attempts, last } => Self::new(
                StatusCode::BAD_GATEWAY,
                "no_healthy_node",
                format!("{attempts} attempt(s) failed; last error: {last}"),
            ),
            NodeError::Transport(error) => Self::new(
                StatusCode::BAD_GATEWAY,
                "transport_error",
                error.to_string(),
            ),
            NodeError::Ledger(error) => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "ledger_error",
                error.to_string(),
            ),
            NodeError::Trust(error) => Self::new(
                StatusCode::BAD_GATEWAY,
                "verification_failed",
                error.to_string(),
            ),
            NodeError::ReceiptMismatch(reason) => Self::new(
                StatusCode::BAD_GATEWAY,
                "verification_failed",
                reason.to_owned(),
            ),
            NodeError::LedgerPoisoned => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "ledger lock poisoned",
            ),
            NodeError::Crypto(message) => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
            }
            NodeError::CostOverflow => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "cost calculation overflow",
            ),
        }
    }
}

/// Builds the gateway router around a coordinator.
pub fn router(coordinator: Arc<Coordinator>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(coordinator)
}

/// Serves the gateway on an already-bound listener until shutdown.
///
/// # Errors
///
/// Returns an I/O error if the server stops unexpectedly.
pub async fn serve(
    listener: tokio::net::TcpListener,
    coordinator: Arc<Coordinator>,
) -> std::io::Result<()> {
    axum::serve(listener, router(coordinator)).await
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok", "service": "tensornet-gateway"}))
}

async fn list_models(State(coordinator): State<Arc<Coordinator>>) -> Result<Json<Value>, ApiError> {
    let models = coordinator.models().await?;
    let data: Vec<Value> = models
        .into_iter()
        .map(|model| {
            json!({
                "id": model.id,
                "object": "model",
                "owned_by": "tensornet",
                "x_tensornet": {
                    "layers": model.layers,
                    "weights_mb": model.weights_mb,
                    "digest": hex::encode(model.digest),
                }
            })
        })
        .collect();
    Ok(Json(json!({"object": "list", "data": data})))
}

async fn chat_completions(
    State(coordinator): State<Arc<Coordinator>>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    match chat_completions_inner(coordinator, payload).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn chat_completions_inner(
    coordinator: Arc<Coordinator>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) =
        payload.map_err(|rejection| ApiError::bad_request(rejection.body_text()))?;
    let prompt = build_prompt(&request.messages)?;
    let max_tokens = request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 || max_tokens > GATEWAY_MAX_TOKENS {
        return Err(ApiError::bad_request(format!(
            "max_tokens must be 1..={GATEWAY_MAX_TOKENS}, got {max_tokens}"
        )));
    }
    let context_tokens = estimate_context_tokens(&prompt);
    let outcome = coordinator
        .chat(ChatRequest {
            model: request.model.clone(),
            prompt,
            context_tokens,
            max_tokens,
        })
        .await?;
    let created = unix_now_secs();
    let completion_id = format!("chatcmpl-{}", outcome.request_id);
    if request.stream {
        return Ok(streaming_response(
            &completion_id,
            created,
            &request.model,
            &outcome,
        ));
    }
    let completion_tokens = outcome.completion_tokens;
    let body = json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": outcome.output},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": outcome.prompt_tokens.saturating_add(completion_tokens),
        },
        "x_tensornet": {
            "node": outcome.node.to_string(),
            "cost": outcome.cost,
            "verified": true,
            "audit_selected": outcome.audit_selected,
        }
    });
    Ok(Json(body).into_response())
}

fn build_prompt(messages: &[ChatMessage]) -> Result<String, ApiError> {
    if messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let mut lines = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let role = message.role.trim();
        if role.is_empty() {
            return Err(ApiError::bad_request(format!(
                "messages[{index}].role must not be empty"
            )));
        }
        let content = message.content.trim();
        if content.is_empty() {
            return Err(ApiError::bad_request(format!(
                "messages[{index}].content must not be empty"
            )));
        }
        lines.push(format!("{role}: {content}"));
    }
    Ok(lines.join("\n"))
}

fn estimate_context_tokens(prompt: &str) -> u32 {
    let chars = prompt.chars().count();
    let tokens = u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX);
    tokens.max(1)
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn split_deltas(text: &str) -> Vec<String> {
    let mut deltas = Vec::new();
    for (index, word) in text.split_whitespace().enumerate() {
        if index == 0 {
            deltas.push(word.to_owned());
        } else {
            deltas.push(format!(" {word}"));
        }
    }
    deltas
}

fn chunk_json(
    completion_id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
) -> String {
    json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
    .to_string()
}

fn streaming_response(
    completion_id: &str,
    created: u64,
    model: &str,
    outcome: &ChatOutcome,
) -> Response {
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    events.push(Ok(Event::default().data(chunk_json(
        completion_id,
        created,
        model,
        json!({"role": "assistant", "content": ""}),
        None,
    ))));
    for delta in split_deltas(&outcome.output) {
        events.push(Ok(Event::default().data(chunk_json(
            completion_id,
            created,
            model,
            json!({"content": delta}),
            None,
        ))));
    }
    events.push(Ok(Event::default().data(chunk_json(
        completion_id,
        created,
        model,
        json!({}),
        Some("stop"),
    ))));
    events.push(Ok(Event::default().data("[DONE]")));
    Sse::new(stream::iter(events)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, header};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use tensornet_node::local::build_local_swarm;

    async fn test_app(starter_credit: u64, audit_bps: u16) -> Router {
        let swarm = build_local_swarm(starter_credit, audit_bps)
            .await
            .expect("local swarm");
        router(swarm.coordinator)
    }

    fn chat_request(body: Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("request")
    }

    async fn collect_json(response: Response) -> Value {
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        serde_json::from_slice(&bytes).expect("json body")
    }

    #[tokio::test]
    async fn health_and_models_endpoints() {
        let app = test_app(100_000, 0).await;
        let health = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(health.status(), StatusCode::OK);
        let value = collect_json(health).await;
        assert_eq!(value["status"], "ok");

        let models = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(models.status(), StatusCode::OK);
        let value = collect_json(models).await;
        assert_eq!(value["object"], "list");
        assert_eq!(value["data"][0]["id"], "mock-tiny");
        assert_eq!(value["data"][0]["x_tensornet"]["layers"], 12);
    }

    #[tokio::test]
    async fn non_streaming_chat_completion() {
        let app = test_app(100_000, 0).await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 24
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let value = collect_json(response).await;
        assert_eq!(value["object"], "chat.completion");
        assert_eq!(value["model"], "mock-tiny");
        let content = value["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        assert_eq!(content.split_whitespace().count(), 24);
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["usage"]["completion_tokens"], 24);
        // The gateway builds "user: hello tensornet" (3 words) and the mock
        // engine counts prompt tokens by whitespace.
        assert_eq!(value["usage"]["prompt_tokens"], 3);
        assert_eq!(value["usage"]["total_tokens"], 27);
        assert_eq!(value["x_tensornet"]["verified"], true);
        assert_eq!(value["x_tensornet"]["cost"], 288);
        assert_eq!(value["x_tensornet"]["audit_selected"], false);
    }

    #[tokio::test]
    async fn streaming_reconstructs_the_same_text() {
        let app = test_app(100_000, 0).await;
        let request_body = json!({
            "model": "mock-tiny",
            "messages": [{"role": "user", "content": "hello tensornet"}],
            "max_tokens": 24
        });
        let plain = app
            .clone()
            .oneshot(chat_request(request_body.clone()))
            .await
            .expect("response");
        let plain = collect_json(plain).await;
        let expected = plain["choices"][0]["message"]["content"]
            .as_str()
            .expect("content")
            .to_owned();

        let mut streaming_body = request_body;
        streaming_body["stream"] = json!(true);
        let response = app
            .oneshot(chat_request(streaming_body))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        assert!(
            content_type.starts_with("text/event-stream"),
            "unexpected content type: {content_type}"
        );
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        let text = String::from_utf8(bytes.to_vec()).expect("utf8");
        let mut reconstructed = String::new();
        let mut saw_done = false;
        let mut role_seen = false;
        let mut finish_seen = false;
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            let value: Value = serde_json::from_str(data).expect("chunk json");
            assert_eq!(value["object"], "chat.completion.chunk");
            let delta = &value["choices"][0]["delta"];
            if delta["role"] == "assistant" {
                role_seen = true;
            }
            if let Some(piece) = delta["content"].as_str() {
                reconstructed.push_str(piece);
            }
            if value["choices"][0]["finish_reason"] == "stop" {
                finish_seen = true;
            }
        }
        assert!(saw_done, "stream must end with [DONE]");
        assert!(role_seen, "stream must start with an assistant role chunk");
        assert!(finish_seen, "stream must end with finish_reason stop");
        assert_eq!(reconstructed, expected);
    }

    #[tokio::test]
    async fn validation_errors_use_openai_shape() {
        let app = test_app(100_000, 0).await;
        let cases = [
            (
                json!({"model": "mock-tiny", "messages": [], "max_tokens": 8}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                json!({"model": "mock-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                json!({"model": "mock-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 257}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                json!({"model": "nope", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                StatusCode::NOT_FOUND,
                "model_not_found",
            ),
        ];
        for (body, expected_status, expected_type) in cases {
            let response = app
                .clone()
                .oneshot(chat_request(body))
                .await
                .expect("response");
            assert_eq!(response.status(), expected_status);
            let value = collect_json(response).await;
            assert_eq!(value["error"]["type"], expected_type);
            assert!(
                value["error"]["message"]
                    .as_str()
                    .is_some_and(|message| !message.is_empty())
            );
        }
    }

    #[tokio::test]
    async fn malformed_json_is_a_bad_request() {
        let app = test_app(100_000, 0).await;
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from("{not json"))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let value = collect_json(response).await;
        assert_eq!(value["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn insufficient_credits_returns_payment_required() {
        let app = test_app(10, 0).await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED);
        let value = collect_json(response).await;
        assert_eq!(value["error"]["type"], "insufficient_credits");
    }

    #[test]
    fn prompt_building_and_delta_splitting() {
        let messages = vec![
            ChatMessage {
                role: "system".to_owned(),
                content: "be brief".to_owned(),
            },
            ChatMessage {
                role: "user".to_owned(),
                content: "hello".to_owned(),
            },
        ];
        assert_eq!(
            build_prompt(&messages).expect("prompt"),
            "system: be brief\nuser: hello"
        );
        assert_eq!(split_deltas("a b c"), vec!["a", " b", " c"]);
        assert!(split_deltas("").is_empty());
        assert_eq!(estimate_context_tokens(""), 1);
        assert_eq!(estimate_context_tokens("hello tensornet"), 4);
    }
}
