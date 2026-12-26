#![forbid(unsafe_code)]
//! OpenAI-compatible HTTP gateway for the local TensorNet swarm.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (JSON or SSE streaming)
//!
//! Requests run on the configured coordinator (local swarm or P2P). Unsupported
//! OpenAI sampling parameters are ignored: both engines generate greedily (the
//! mock engine is deterministic; llama.cpp uses temperature 0, `top_k` 1,
//! seed 0). Validation and placement run before the response format is chosen,
//! so preflight failures keep their HTTP status codes even for `stream: true`.
//! SSE streams content deltas as they are produced; the final chunk with
//! `finish_reason: "stop"`, `usage`, and verified `x_tensornet` metadata is
//! emitted only after the signed receipt verifies and credits settle, followed
//! by `[DONE]`. A failure after streaming started emits a single SSE error
//! event and ends without a finish chunk or `[DONE]`; content emitted before
//! that point is tentative and unverified. Errors always use the OpenAI-style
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
use tensornet_core::{ChatMessage, validate_messages, validate_model_id};
use tensornet_ledger::LedgerError;
use tensornet_node::{ChatOutcome, ChatRequest, Coordinator, NodeError, PreparedChat};
use tokio::sync::mpsc;

/// Output token cap used when the request omits `max_tokens`.
pub const DEFAULT_MAX_TOKENS: u32 = 32;
/// Largest output token count the gateway accepts.
pub const GATEWAY_MAX_TOKENS: u32 = 256;
/// Capacity of the bounded delta channel between the coordinator task and the
/// SSE response stream.
const STREAM_CHANNEL_CAPACITY: usize = 64;

#[derive(Debug, Deserialize)]
struct StreamOptions {
    /// Accepted for OpenAI compatibility (validated as a boolean); the
    /// verified finish chunk always emits usage regardless of this value.
    #[allow(dead_code)]
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
    /// Accepted for OpenAI compatibility; the verified finish chunk always
    /// includes `usage` and `x_tensornet` regardless of `include_usage`.
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    /// Only `n = 1` (or absent) is supported; multi-choice `n > 1` is rejected.
    #[serde(default)]
    n: Option<i64>,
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
            NodeError::NoModelsOffered => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "engine offers no models",
            ),
            NodeError::Transport(error) => Self::new(
                StatusCode::BAD_GATEWAY,
                "transport_error",
                error.to_string(),
            ),
            NodeError::Ledger(LedgerError::Persistence(_)) => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "ledger_error",
                "ledger persistence error",
            ),
            NodeError::Ledger(LedgerError::Corrupt(_)) => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "ledger_error",
                "ledger state is corrupt",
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
            NodeError::Audit(error) => Self::new(
                StatusCode::BAD_GATEWAY,
                "verification_failed",
                error.to_string(),
            ),
            NodeError::AuditStore(_) => Self::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "audit_store_error",
                "audit record store unavailable",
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
            NodeError::ShardConfig(message) => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
            }
            NodeError::Draft(message) => {
                Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", message)
            }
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
    validate_messages(&request.messages)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    validate_model_id(&request.model).map_err(|error| ApiError::bad_request(error.to_string()))?;
    if let Some(n) = request.n
        && n != 1
    {
        return Err(ApiError::bad_request(format!(
            "n must be 1 (multi-choice n>1 is not supported), got {n}"
        )));
    }
    // Validate the optional stream_options object shape (include_usage boolean
    // is accepted as either value or absent; usage is always emitted in the
    // verified finish chunk).
    let _ = &request.stream_options;
    let max_tokens = request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 || max_tokens > GATEWAY_MAX_TOKENS {
        return Err(ApiError::bad_request(format!(
            "max_tokens must be 1..={GATEWAY_MAX_TOKENS}, got {max_tokens}"
        )));
    }
    let context_tokens = estimate_context_tokens(&request.messages);
    let prepared = coordinator
        .prepare_chat(ChatRequest {
            model: request.model.clone(),
            messages: request.messages.clone(),
            context_tokens,
            max_tokens,
        })
        .await?;
    let created = unix_now_secs();
    let completion_id = format!("chatcmpl-{}", prepared.request_id());
    if request.stream {
        return Ok(streaming_response(
            coordinator,
            prepared,
            completion_id,
            created,
            request.model,
        ));
    }
    let outcome = coordinator.chat_prepared(&prepared).await?;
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
        "x_tensornet": x_tensornet_metadata(&outcome),
    });
    Ok(Json(body).into_response())
}

fn x_tensornet_metadata(outcome: &ChatOutcome) -> Value {
    let mut metadata = json!({
        "node": outcome.node.to_string(),
        "cost": outcome.cost,
        "verified": true,
        "audit_selected": outcome.audit_selected,
        "audit_replay": outcome.audit_replay.as_str(),
    });
    if outcome.stages.len() > 1 {
        let ring: Vec<Value> = outcome
            .stages
            .iter()
            .map(|stage| {
                json!({
                    "node": stage.node.to_string(),
                    "layer_lo": stage.layer_lo,
                    "layer_hi": stage.layer_hi,
                    "cost": stage.cost,
                    "receipt_signer": stage.receipt.signer.to_string(),
                    "accepted_tokens": stage.receipt.body.accepted_tokens,
                })
            })
            .collect();
        metadata["ring"] = Value::Array(ring);
    }
    metadata
}

fn estimate_context_tokens(messages: &[ChatMessage]) -> u32 {
    let chars: usize = messages
        .iter()
        .map(|message| message.content.chars().count())
        .sum();
    let tokens = u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX);
    tokens.max(1)
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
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

fn finish_chunk_json(
    completion_id: &str,
    created: u64,
    model: &str,
    outcome: &ChatOutcome,
) -> String {
    json!({
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "total_tokens": outcome.prompt_tokens.saturating_add(outcome.completion_tokens),
        },
        "x_tensornet": x_tensornet_metadata(outcome),
    })
    .to_string()
}

fn error_event_json(error: NodeError) -> String {
    let api = ApiError::from(error);
    json!({
        "error": {
            "message": api.message,
            "type": api.kind,
        }
    })
    .to_string()
}

struct SseStreamState {
    completion_id: String,
    created: u64,
    model: String,
    delta_rx: Option<mpsc::Receiver<String>>,
    task: Option<tokio::task::JoinHandle<Result<ChatOutcome, NodeError>>>,
    role_sent: bool,
    pending_done: bool,
    finished: bool,
}

impl SseStreamState {
    async fn next_event(&mut self) -> Option<Event> {
        if self.finished {
            return None;
        }
        if !self.role_sent {
            self.role_sent = true;
            return Some(Event::default().data(chunk_json(
                &self.completion_id,
                self.created,
                &self.model,
                json!({"role": "assistant", "content": ""}),
                None,
            )));
        }
        loop {
            if self.pending_done {
                self.pending_done = false;
                self.finished = true;
                return Some(Event::default().data("[DONE]"));
            }
            if let Some(rx) = self.delta_rx.as_mut() {
                match rx.recv().await {
                    Some(delta) => {
                        if delta.is_empty() {
                            continue;
                        }
                        return Some(Event::default().data(chunk_json(
                            &self.completion_id,
                            self.created,
                            &self.model,
                            json!({"content": delta}),
                            None,
                        )));
                    }
                    None => {
                        self.delta_rx = None;
                    }
                }
            }
            if let Some(task) = self.task.take() {
                return Some(match task.await {
                    Ok(Ok(outcome)) => {
                        self.pending_done = true;
                        Event::default().data(finish_chunk_json(
                            &self.completion_id,
                            self.created,
                            &self.model,
                            &outcome,
                        ))
                    }
                    Ok(Err(error)) => {
                        self.finished = true;
                        Event::default().data(error_event_json(error))
                    }
                    Err(err) => {
                        self.finished = true;
                        Event::default().data(
                            json!({
                                "error": {
                                    "message": format!("streaming task failed: {err}"),
                                    "type": "internal_error"
                                }
                            })
                            .to_string(),
                        )
                    }
                });
            }
            self.finished = true;
            return None;
        }
    }
}

fn streaming_response(
    coordinator: Arc<Coordinator>,
    prepared: PreparedChat,
    completion_id: String,
    created: u64,
    model: String,
) -> Response {
    let (delta_tx, delta_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let task =
        tokio::spawn(async move { coordinator.chat_prepared_stream(&prepared, delta_tx).await });
    let state = SseStreamState {
        completion_id,
        created,
        model,
        delta_rx: Some(delta_rx),
        task: Some(task),
        role_sent: false,
        pending_done: false,
        finished: false,
    };
    let events = stream::unfold(state, |mut state| async move {
        let event = state.next_event().await?;
        Some((Ok::<Event, Infallible>(event), state))
    });
    Sse::new(events).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use axum::body::Body;
    use axum::http::{Request, header};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use tensornet_core::{DeviceKind, DeviceProfile, GenerateRequest, ModelProfile};
    use tensornet_crypto::Identity;
    use tensornet_engine::shard::{REFERENCE_MODEL_ID, ReferenceShardEngine, ShardEngine};
    use tensornet_engine::{
        DeltaSender as EngineDeltaSender, Engine, EngineError, Generation, MockEngine, mock_model,
    };
    use tensornet_ledger::Ledger;
    use tensornet_net::{
        Directory, InferRequest, InferResponse, LocalNetwork, NetError, NodeService, NodeTransport,
    };
    use tensornet_node::local::{
        build_local_swarm, build_swarm_with_engine, default_device_profile,
    };
    use tensornet_node::{AuditError, Worker};
    use tensornet_trust::{AuditSelector, TrustError};
    use tokio::sync::Notify;

    struct GatewayTamperedMockEngine {
        inner: MockEngine,
    }

    #[async_trait::async_trait]
    impl Engine for GatewayTamperedMockEngine {
        fn engine_digest(&self) -> tensornet_core::Digest {
            Engine::engine_digest(&self.inner)
        }

        fn models(&self) -> Vec<ModelProfile> {
            Engine::models(&self.inner)
        }

        async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
            let mut generation = self.inner.generate(request).await?;
            generation.text.push_str(" tampered");
            Ok(generation)
        }
    }

    struct GatewayUnsupportedEngine {
        model: ModelProfile,
    }

    #[async_trait::async_trait]
    impl Engine for GatewayUnsupportedEngine {
        fn engine_digest(&self) -> tensornet_core::Digest {
            [5u8; 32]
        }

        fn models(&self) -> Vec<ModelProfile> {
            vec![self.model.clone()]
        }

        async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
            if request.model != self.model.id {
                return Err(EngineError::ModelNotOffered(request.model.clone()));
            }
            Ok(Generation {
                text: "custom output".to_owned(),
                prompt_tokens: 1,
                completion_tokens: 2,
            })
        }
    }

    async fn app_with_engine(
        engine: Arc<dyn Engine>,
        audit_bps: u16,
    ) -> (Router, Arc<Coordinator>) {
        let network = Arc::new(LocalNetwork::new());
        let worker_identity = Arc::new(Identity::from_seed([44u8; 32]));
        let worker = Arc::new(Worker::new(
            worker_identity,
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        let manifest = worker.signed_manifest().expect("manifest");
        let service: Arc<dyn NodeService> = worker;
        network.register(manifest, service).await.expect("register");
        let directory: Arc<dyn Directory> = network.clone();
        let transport: Arc<dyn NodeTransport> = network.clone();
        let coordinator = Arc::new(
            Coordinator::new(
                Arc::new(Identity::from_seed([45u8; 32])),
                directory,
                transport,
                Ledger::new(),
                AuditSelector::new(audit_bps).expect("audit"),
                100_000,
            )
            .expect("coordinator"),
        );
        (router(Arc::clone(&coordinator)), coordinator)
    }

    async fn test_app(starter_credit: u64, audit_bps: u16) -> Router {
        let swarm = build_local_swarm(starter_credit, audit_bps)
            .await
            .expect("local swarm");
        router(swarm.coordinator)
    }

    async fn reference_ring_app() -> (Router, Arc<Coordinator>) {
        let network = Arc::new(LocalNetwork::new());
        for seed in [1u8, 2] {
            let identity = Arc::new(Identity::from_seed([seed; 32]));
            let engine = ReferenceShardEngine::new();
            let whole: Arc<dyn Engine> = Arc::new(engine.clone());
            let shard: Arc<dyn ShardEngine> = Arc::new(engine);
            let worker = Arc::new(
                Worker::with_shard_engine(
                    identity,
                    whole,
                    shard,
                    DeviceProfile {
                        kind: DeviceKind::Cpu,
                        memory_mb: 1_064,
                        reserve_mb: 1_000,
                    },
                )
                .expect("worker"),
            );
            let manifest = worker.signed_manifest().expect("manifest");
            let service: Arc<dyn NodeService> = worker;
            network.register(manifest, service).await.expect("register");
        }
        let directory: Arc<dyn Directory> = network.clone();
        let transport: Arc<dyn NodeTransport> = network.clone();
        let coordinator = Coordinator::new(
            Arc::new(Identity::from_seed([90u8; 32])),
            directory,
            transport,
            Ledger::new(),
            AuditSelector::new(0).expect("audit"),
            100_000,
        )
        .expect("coordinator");
        let coordinator = Arc::new(coordinator);
        (router(Arc::clone(&coordinator)), coordinator)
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
        // The mock engine counts prompt tokens as content words.
        assert_eq!(value["usage"]["prompt_tokens"], 2);
        assert_eq!(value["usage"]["total_tokens"], 26);
        assert_eq!(value["x_tensornet"]["verified"], true);
        assert_eq!(value["x_tensornet"]["cost"], 288);
        assert_eq!(value["x_tensornet"]["audit_selected"], false);
        assert_eq!(value["x_tensornet"]["audit_replay"], "not_selected");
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
                json!({"model": "mock-tiny", "messages": [{"role": "user", "content": "   "}], "max_tokens": 8}),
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
            (
                json!({"model": "bad id", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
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

    fn parse_sse_text(text: &str) -> (Vec<Value>, Vec<String>, bool) {
        let mut events = Vec::new();
        let mut raw_events = Vec::new();
        let mut saw_done = false;
        for line in text.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            raw_events.push(data.to_owned());
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            events.push(serde_json::from_str(data).expect("SSE data must be JSON"));
        }
        (events, raw_events, saw_done)
    }

    async fn collect_sse(response: Response) -> (Vec<Value>, Vec<String>, bool) {
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        let text = String::from_utf8(bytes.to_vec()).expect("utf8");
        parse_sse_text(&text)
    }

    #[test]
    fn request_helpers_estimate_context_tokens() {
        let messages = vec![
            ChatMessage::new("system", "be brief"),
            ChatMessage::new("user", "hello"),
        ];
        assert!(validate_messages(&messages).is_ok());
        assert_eq!(estimate_context_tokens(&[]), 1);
        assert_eq!(
            estimate_context_tokens(&[ChatMessage::new("user", "hello tensornet")]),
            4
        );
    }

    #[tokio::test]
    async fn ring_non_stream_metadata_lists_stages_and_total_cost() {
        let (app, coordinator) = reference_ring_app().await;
        let response = app
            .oneshot(chat_request(json!({
                "model": REFERENCE_MODEL_ID,
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 4
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let value = collect_json(response).await;
        assert_eq!(
            value["choices"][0]["message"]["content"],
            "honest peer honest woven"
        );
        assert_eq!(value["usage"]["prompt_tokens"], 2);
        assert_eq!(value["usage"]["completion_tokens"], 4);
        assert_eq!(value["usage"]["total_tokens"], 6);
        let metadata = &value["x_tensornet"];
        assert_eq!(metadata["verified"], true);
        assert_eq!(metadata["cost"], 32);
        assert_eq!(metadata["audit_selected"], false);
        assert_eq!(metadata["audit_replay"], "not_selected");
        let client = Identity::from_seed([90u8; 32]).node_id();
        let worker_a = Identity::from_seed([1u8; 32]).node_id();
        let worker_b = Identity::from_seed([2u8; 32]).node_id();
        assert_eq!(coordinator.balance(client).expect("client").spent, 32);
        assert_eq!(coordinator.balance(worker_a).expect("worker a").earned, 16);
        assert_eq!(coordinator.balance(worker_b).expect("worker b").earned, 16);
        let ring = metadata["ring"].as_array().expect("ring metadata");
        assert_eq!(ring.len(), 2);
        assert_eq!(ring[0]["layer_lo"], 0);
        assert_eq!(ring[0]["layer_hi"], 4);
        assert_eq!(ring[1]["layer_lo"], 4);
        assert_eq!(ring[1]["layer_hi"], 8);
        assert_eq!(ring[0]["cost"], 16);
        assert_eq!(ring[1]["cost"], 16);
        assert_eq!(ring[0]["accepted_tokens"], 4);
        assert_eq!(ring[1]["accepted_tokens"], 4);
        assert_eq!(ring[0]["node"], ring[0]["receipt_signer"]);
        assert_eq!(ring[1]["node"], ring[1]["receipt_signer"]);
        assert_ne!(ring[0]["node"], ring[1]["node"]);
        assert_eq!(metadata["node"], ring[1]["node"]);
        for entry in ring {
            assert_eq!(entry["node"].as_str().expect("node").len(), 64);
        }
    }

    #[tokio::test]
    async fn ring_stream_finish_chunk_includes_ring_metadata_and_deltas() {
        let (app, _coordinator) = reference_ring_app().await;
        let response = app
            .oneshot(chat_request(json!({
                "model": REFERENCE_MODEL_ID,
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 4,
                "stream": true
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let (events, raw, saw_done) = collect_sse(response).await;
        assert!(saw_done);
        let finish_index = raw
            .iter()
            .position(|data| data.contains("\"finish_reason\":\"stop\""))
            .expect("finish chunk");
        let finish = &events[finish_index];
        assert_eq!(finish["usage"]["completion_tokens"], 4);
        let metadata = &finish["x_tensornet"];
        assert_eq!(metadata["verified"], true);
        assert_eq!(metadata["cost"], 32);
        let ring = metadata["ring"].as_array().expect("ring metadata");
        assert_eq!(ring.len(), 2);
        assert_eq!(ring[0]["layer_lo"], 0);
        assert_eq!(ring[1]["layer_hi"], 8);
        assert_eq!(metadata["node"], ring[1]["node"]);
        let mut content = String::new();
        for event in &events[..finish_index] {
            if let Some(piece) = event["choices"][0]["delta"]["content"].as_str() {
                content.push_str(piece);
            }
        }
        assert_eq!(content, "honest peer honest woven");
    }

    #[test]
    fn new_node_errors_map_internal_error() {
        for (error, expected) in [
            (
                NodeError::ShardConfig("bad shard config".to_owned()),
                "bad shard config",
            ),
            (NodeError::Draft("draft failed".to_owned()), "draft failed"),
        ] {
            let api = ApiError::from(error);
            assert_eq!(api.status, StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(api.kind, "internal_error");
            assert_eq!(api.message, expected);
        }
    }

    #[test]
    fn audit_store_and_ledger_persistence_errors_are_sanitized() {
        let audit = ApiError::from(NodeError::AuditStore(
            "/secret/state/audit.wal: disk full".to_owned(),
        ));
        assert_eq!(audit.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(audit.kind, "audit_store_error");
        assert_eq!(audit.message, "audit record store unavailable");
        assert!(!audit.message.contains("/secret"));

        let ledger_persistence = ApiError::from(NodeError::Ledger(LedgerError::Persistence(
            "/secret/state/ledger.wal: permission denied".to_owned(),
        )));
        assert_eq!(ledger_persistence.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(ledger_persistence.kind, "ledger_error");
        assert_eq!(ledger_persistence.message, "ledger persistence error");
        assert!(!ledger_persistence.message.contains("/secret"));

        let ledger_corrupt = ApiError::from(NodeError::Ledger(LedgerError::Corrupt(
            "/secret/state/ledger.snapshot: checksum".to_owned(),
        )));
        assert_eq!(ledger_corrupt.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(ledger_corrupt.kind, "ledger_error");
        assert_eq!(ledger_corrupt.message, "ledger state is corrupt");
        assert!(!ledger_corrupt.message.contains("/secret"));

        let ledger_other = ApiError::from(NodeError::Ledger(LedgerError::InsufficientCredits {
            available: 1,
            needed: 2,
        }));
        assert_eq!(ledger_other.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(ledger_other.kind, "ledger_error");
        assert_eq!(
            ledger_other.message,
            "insufficient credits: need 2, available 1"
        );
    }

    #[test]
    fn audit_errors_map_verification_failed() {
        let node = Identity::from_seed([9u8; 32]).node_id();
        let mismatch = ApiError::from(NodeError::Audit(AuditError::Mismatch {
            stage: 1,
            node,
            reason: "boom",
        }));
        assert_eq!(mismatch.status, StatusCode::BAD_GATEWAY);
        assert_eq!(mismatch.kind, "verification_failed");
        assert!(
            mismatch
                .message
                .contains("audit replay mismatch at stage 1")
        );
        assert!(mismatch.message.contains("boom"));

        let replay = ApiError::from(NodeError::Audit(AuditError::ReplayMismatch(
            "bad trace".to_owned(),
        )));
        assert_eq!(replay.status, StatusCode::BAD_GATEWAY);
        assert_eq!(replay.kind, "verification_failed");
        assert_eq!(replay.message, "audit replay mismatch: bad trace");

        let unsupported = ApiError::from(NodeError::Audit(AuditError::Unsupported {
            model: "custom".to_owned(),
        }));
        assert_eq!(unsupported.status, StatusCode::BAD_GATEWAY);
        assert_eq!(unsupported.kind, "verification_failed");
        assert_eq!(
            unsupported.message,
            "unsupported audit replay for model custom"
        );

        let invalid = ApiError::from(NodeError::Audit(AuditError::InvalidRecord(
            "bad record".to_owned(),
        )));
        assert_eq!(invalid.status, StatusCode::BAD_GATEWAY);
        assert_eq!(invalid.kind, "verification_failed");
        assert_eq!(invalid.message, "invalid audit record: bad record");

        let trust = ApiError::from(NodeError::Audit(AuditError::Trust(TrustError::EmptyChain)));
        assert_eq!(trust.status, StatusCode::BAD_GATEWAY);
        assert_eq!(trust.kind, "verification_failed");
        assert_eq!(trust.message, "trust error: receipt chain is empty");

        let encode = ApiError::from(NodeError::Audit(AuditError::Encode(
            "encode failed".to_owned(),
        )));
        assert_eq!(encode.status, StatusCode::BAD_GATEWAY);
        assert_eq!(encode.kind, "verification_failed");
        assert_eq!(
            encode.message,
            "audit record encoding failed: encode failed"
        );
    }

    #[tokio::test]
    async fn selected_unsupported_model_reports_unavailable_and_settles() {
        let model = ModelProfile {
            id: "custom-tiny".to_owned(),
            digest: [5u8; 32],
            layers: 2,
            weights_mb: 1,
            kv_kb_per_token: 1,
        };
        let (app, coordinator) = app_with_engine(
            Arc::new(GatewayUnsupportedEngine {
                model: model.clone(),
            }),
            10_000,
        )
        .await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "custom-tiny",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let value = collect_json(response).await;
        assert_eq!(value["choices"][0]["message"]["content"], "custom output");
        assert_eq!(value["usage"]["prompt_tokens"], 1);
        assert_eq!(value["usage"]["completion_tokens"], 2);
        let metadata = &value["x_tensornet"];
        assert_eq!(metadata["verified"], true);
        assert_eq!(metadata["audit_selected"], true);
        assert_eq!(metadata["audit_replay"], "unavailable");
        assert_eq!(metadata["cost"], 4);
        assert!(metadata.get("audit_id").is_none());
        assert!(metadata.get("audit_record").is_none());
        let client = coordinator.node_id();
        let worker = Identity::from_seed([44u8; 32]).node_id();
        assert_eq!(coordinator.balance(client).expect("client").spent, 4);
        assert_eq!(coordinator.balance(worker).expect("worker").earned, 4);
    }

    #[tokio::test]
    async fn tampered_audit_returns_502_without_settlement() {
        let (app, coordinator) = app_with_engine(
            Arc::new(GatewayTamperedMockEngine {
                inner: MockEngine::new(),
            }),
            10_000,
        )
        .await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 4
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let value = collect_json(response).await;
        assert_eq!(value["error"]["type"], "verification_failed");
        assert!(
            value["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("output does not match replay")
        );
        let client = coordinator.node_id();
        let worker = Identity::from_seed([44u8; 32]).node_id();
        assert_eq!(coordinator.balance(client).expect("client").spent, 0);
        assert_eq!(coordinator.balance(worker).expect("worker").earned, 0);
    }

    #[tokio::test]
    async fn streaming_audit_failure_emits_error_without_finish_or_done() {
        let (app, coordinator) = app_with_engine(
            Arc::new(GatewayTamperedMockEngine {
                inner: MockEngine::new(),
            }),
            10_000,
        )
        .await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 4,
                "stream": true
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        let text = String::from_utf8(bytes.to_vec()).expect("utf8");
        assert!(
            !text.contains("[DONE]"),
            "failed stream must not send [DONE]: {text}"
        );
        assert!(!text.contains("\"finish_reason\":\"stop\""));
        let (events, raw, saw_done) = parse_sse_text(&text);
        assert!(!saw_done);
        let error_event = events
            .iter()
            .find(|event| event.get("error").is_some())
            .expect("error event");
        assert_eq!(error_event["error"]["type"], "verification_failed");
        assert!(
            error_event["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("output does not match replay")
        );
        assert!(raw.last().expect("last event").contains("\"error\""));
        let content: String = events
            .iter()
            .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
            .collect();
        assert!(
            content.contains("tampered"),
            "tentative content should stream before the audit error: {raw:?}"
        );
        let client = coordinator.node_id();
        let worker = Identity::from_seed([44u8; 32]).node_id();
        assert_eq!(coordinator.balance(client).expect("client").spent, 0);
        assert_eq!(coordinator.balance(worker).expect("worker").earned, 0);
    }

    #[tokio::test]
    async fn single_node_metadata_has_no_ring_key() {
        let app = test_app(100_000, 0).await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 4
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let value = collect_json(response).await;
        assert!(value["x_tensornet"].get("ring").is_none());
        assert_eq!(value["x_tensornet"]["verified"], true);
    }

    #[tokio::test]
    async fn streaming_final_chunk_reports_usage_and_verified_metadata() {
        let app = test_app(100_000, 10_000).await;
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 8,
                "stream": true
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let (events, raw, saw_done) = collect_sse(response).await;
        assert!(saw_done);
        assert_eq!(raw.last().map(String::as_str), Some("[DONE]"));
        let finish_index = raw
            .iter()
            .position(|data| data.contains("\"finish_reason\":\"stop\""))
            .expect("finish chunk");
        assert_eq!(
            finish_index + 2,
            raw.len(),
            "only [DONE] may follow the finish chunk"
        );
        let finish = &events[finish_index];
        assert_eq!(finish["choices"][0]["delta"], json!({}));
        assert_eq!(finish["usage"]["prompt_tokens"], 2);
        assert_eq!(finish["usage"]["completion_tokens"], 8);
        assert_eq!(finish["usage"]["total_tokens"], 10);
        assert_eq!(finish["x_tensornet"]["cost"], 96);
        assert_eq!(finish["x_tensornet"]["verified"], true);
        assert_eq!(finish["x_tensornet"]["audit_selected"], true);
        assert_eq!(finish["x_tensornet"]["audit_replay"], "verified");
        assert!(finish["x_tensornet"].get("audit_id").is_none());
        assert!(finish["x_tensornet"].get("audit_record").is_none());
        let node = finish["x_tensornet"]["node"].as_str().expect("node id");
        assert_eq!(node.len(), 64, "node id should be 64 hex chars: {node}");
        // No event carries finish metadata except the final finish chunk.
        for (index, event) in events.iter().enumerate() {
            if index != finish_index {
                assert!(event.get("x_tensornet").is_none());
            }
        }
    }

    #[tokio::test]
    async fn streaming_preflight_errors_return_http_status_before_sse() {
        let poor = test_app(10, 0).await;
        let response = poor
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32,
                "stream": true
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::PAYMENT_REQUIRED);
        let content_type = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        assert!(
            content_type.starts_with("application/json"),
            "preflight error must be JSON, got {content_type}"
        );
        let value = collect_json(response).await;
        assert_eq!(value["error"]["type"], "insufficient_credits");

        let app = test_app(100_000, 0).await;
        let cases = [
            (
                json!({"model": "nope", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": true}),
                StatusCode::NOT_FOUND,
                "model_not_found",
            ),
            (
                json!({"model": "bad id", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": true}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                json!({"model": "mock-tiny", "messages": [], "max_tokens": 8, "stream": true}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (
                json!({"model": "mock-tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0, "stream": true}),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
        ];
        for (body, expected_status, expected_type) in cases {
            let response = app
                .clone()
                .oneshot(chat_request(body))
                .await
                .expect("response");
            assert_eq!(response.status(), expected_status);
            let content_type = response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .unwrap_or_default()
                .to_owned();
            assert!(
                content_type.starts_with("application/json"),
                "preflight error must be JSON, got {content_type}"
            );
            let value = collect_json(response).await;
            assert_eq!(value["error"]["type"], expected_type);
        }
    }

    struct NotifyOnDrop {
        notify: Arc<Notify>,
    }

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            self.notify.notify_one();
        }
    }

    struct GatedEngine {
        release: Arc<Notify>,
        finished: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl Engine for GatedEngine {
        fn engine_digest(&self) -> [u8; 32] {
            MockEngine::new().engine_digest()
        }

        fn models(&self) -> Vec<ModelProfile> {
            vec![mock_model()]
        }

        async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
            Ok(Generation {
                text: "Hello world".to_owned(),
                prompt_tokens: 1,
                completion_tokens: 2,
            })
        }

        async fn generate_stream(
            &self,
            request: &GenerateRequest,
            deltas: EngineDeltaSender,
        ) -> Result<Generation, EngineError> {
            let _ended = NotifyOnDrop {
                notify: Arc::clone(&self.finished),
            };
            if request.model != "mock-tiny" {
                return Err(EngineError::ModelNotOffered(request.model.clone()));
            }
            if deltas.send("Hello".to_owned()).await.is_err() {
                return Err(EngineError::GenerationFailed(
                    "stream consumer closed".to_owned(),
                ));
            }
            self.release.notified().await;
            if deltas.send(" world".to_owned()).await.is_err() {
                Err(EngineError::GenerationFailed(
                    "stream consumer closed".to_owned(),
                ))
            } else {
                Ok(Generation {
                    text: "Hello world".to_owned(),
                    prompt_tokens: 1,
                    completion_tokens: 2,
                })
            }
        }
    }

    struct GatedSetup {
        app: Router,
        coordinator: Arc<Coordinator>,
        client_id: tensornet_core::NodeId,
        worker_id: tensornet_core::NodeId,
        release: Arc<Notify>,
        finished: Arc<Notify>,
    }

    async fn gated_app(starter_credit: u64) -> GatedSetup {
        let release = Arc::new(Notify::new());
        let finished = Arc::new(Notify::new());
        let engine: Arc<dyn Engine> = Arc::new(GatedEngine {
            release: Arc::clone(&release),
            finished: Arc::clone(&finished),
        });
        let swarm = build_swarm_with_engine(engine, default_device_profile(), starter_credit, 0)
            .await
            .expect("gated swarm");
        let client_id = swarm.client_id;
        let worker_id = swarm.worker_id;
        let coordinator = Arc::clone(&swarm.coordinator);
        let app = router(swarm.coordinator);
        GatedSetup {
            app,
            coordinator,
            client_id,
            worker_id,
            release,
            finished,
        }
    }

    fn gated_stream_request() -> Request<Body> {
        chat_request(json!({
            "model": "mock-tiny",
            "messages": [{"role": "user", "content": "hello tensornet"}],
            "max_tokens": 8,
            "stream": true
        }))
    }

    #[tokio::test]
    async fn streaming_delivers_first_delta_before_generation_completes() {
        let GatedSetup {
            app,
            coordinator,
            client_id,
            worker_id,
            release,
            finished: _finished,
        } = gated_app(100_000).await;
        let response = app.oneshot(gated_stream_request()).await.expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let mut collected = Vec::new();
        let mut saw_hello = false;
        for _ in 0..32 {
            let frame = tokio::time::timeout(Duration::from_secs(2), body.frame())
                .await
                .expect("first delta must arrive while generation is gated")
                .expect("body frame")
                .expect("frame ok");
            if let Ok(data) = frame.into_data() {
                collected.extend_from_slice(&data);
            }
            if String::from_utf8_lossy(&collected).contains("\"content\":\"Hello\"") {
                saw_hello = true;
                break;
            }
        }
        let partial = String::from_utf8_lossy(&collected).to_string();
        assert!(saw_hello, "first content delta not delivered: {partial}");
        assert!(
            partial.contains("\"role\":\"assistant\""),
            "role chunk should precede content: {partial}"
        );
        assert!(
            !partial.contains("world"),
            "second delta must stay gated: {partial}"
        );
        assert!(
            !partial.contains("[DONE]"),
            "stream must not be finished yet"
        );

        release.notify_one();
        while let Some(frame) = body.frame().await {
            let frame = frame.expect("frame ok");
            if let Ok(data) = frame.into_data() {
                collected.extend_from_slice(&data);
            }
        }
        let text = String::from_utf8(collected).expect("utf8");
        let (events, raw, saw_done) = parse_sse_text(&text);
        assert!(saw_done);
        assert_eq!(raw.last().map(String::as_str), Some("[DONE]"));
        let mut reconstructed = String::new();
        for event in &events {
            if let Some(piece) = event["choices"][0]["delta"]["content"].as_str() {
                reconstructed.push_str(piece);
            }
        }
        assert_eq!(reconstructed, "Hello world");
        let finish = events
            .iter()
            .find(|event| event["choices"][0]["finish_reason"] == "stop")
            .expect("finish chunk");
        assert_eq!(finish["usage"]["completion_tokens"], 2);
        assert_eq!(finish["x_tensornet"]["verified"], true);
        assert_eq!(finish["x_tensornet"]["cost"], 24);
        assert_eq!(
            coordinator
                .balance(client_id)
                .expect("client balance")
                .available(),
            100_000 - 24
        );
        assert_eq!(
            coordinator
                .balance(worker_id)
                .expect("worker balance")
                .earned,
            24
        );
    }

    #[tokio::test]
    async fn streaming_client_disconnect_cancels_generation_without_settlement() {
        let GatedSetup {
            app,
            coordinator,
            client_id,
            worker_id,
            release: _release,
            finished,
        } = gated_app(100_000).await;
        let response = app.oneshot(gated_stream_request()).await.expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let mut collected = Vec::new();
        let mut saw_hello = false;
        for _ in 0..32 {
            let frame = tokio::time::timeout(Duration::from_secs(2), body.frame())
                .await
                .expect("delta timeout")
                .expect("frame")
                .expect("frame ok");
            if let Ok(data) = frame.into_data() {
                collected.extend_from_slice(&data);
            }
            if String::from_utf8_lossy(&collected).contains("\"content\":\"Hello\"") {
                saw_hello = true;
                break;
            }
        }
        assert!(saw_hello, "first delta must arrive before disconnect");
        drop(body);
        // Dropping the SSE body cancels the pending engine future (its drop
        // guard signals `finished`) without waiting for the gate to open.
        tokio::time::timeout(Duration::from_secs(2), finished.notified())
            .await
            .expect("engine future cancelled after disconnect");
        // Allow the coordinator task to observe the dropped consumer and exit.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            coordinator
                .balance(client_id)
                .expect("client balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(worker_id)
                .expect("worker balance")
                .earned,
            0
        );
    }

    struct TamperingService {
        inner: Arc<Worker>,
    }

    #[async_trait::async_trait]
    impl NodeService for TamperingService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let mut response = self.inner.handle_infer(request).await?;
            response.output.push_str(" tampered");
            Ok(response)
        }
    }

    #[tokio::test]
    async fn streaming_verification_failure_emits_error_event_without_finish_or_done() {
        let network = Arc::new(LocalNetwork::new());
        let worker_identity = Arc::new(Identity::from_seed([41u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&worker_identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::AppleSilicon,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        network
            .register(
                worker.signed_manifest().expect("manifest"),
                Arc::new(TamperingService {
                    inner: Arc::clone(&worker),
                }),
            )
            .await
            .expect("register");
        let client_identity = Arc::new(Identity::from_seed([42u8; 32]));
        let coordinator = Arc::new(
            Coordinator::new(
                Arc::clone(&client_identity),
                network.clone(),
                network,
                Ledger::new(),
                AuditSelector::new(0).expect("audit"),
                100_000,
            )
            .expect("coordinator"),
        );
        let app = router(Arc::clone(&coordinator));
        let response = app
            .oneshot(chat_request(json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hello tensornet"}],
                "max_tokens": 8,
                "stream": true
            })))
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        let text = String::from_utf8(bytes.to_vec()).expect("utf8");
        assert!(
            !text.contains("[DONE]"),
            "failed stream must not send [DONE]: {text}"
        );
        assert!(!text.contains("\"finish_reason\":\"stop\""));
        let (events, raw, saw_done) = parse_sse_text(&text);
        assert!(!saw_done);
        assert!(
            raw.iter().any(|data| data.contains("tampered")),
            "tentative content should have streamed before verification: {raw:?}"
        );
        let error_event = events
            .iter()
            .find(|event| event.get("error").is_some())
            .expect("error event");
        assert_eq!(error_event["error"]["type"], "verification_failed");
        assert!(
            error_event["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("output digest mismatch")
        );
        assert!(
            events
                .iter()
                .all(|event| event["choices"][0]["finish_reason"] != "stop")
        );
        assert!(
            raw.last().expect("last event").contains("\"error\""),
            "error event must be last: {raw:?}"
        );
        assert_eq!(
            coordinator
                .balance(client_identity.node_id())
                .expect("client balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(worker_identity.node_id())
                .expect("worker balance")
                .earned,
            0
        );
    }
    #[tokio::test]
    async fn streaming_stream_options_variants_keep_verified_usage_finish() {
        let app = test_app(100_000, 0).await;
        for options in [
            json!({"include_usage": true}),
            json!({"include_usage": false}),
            json!({}),
        ] {
            let response = app
                .clone()
                .oneshot(chat_request(json!({
                    "model": "mock-tiny",
                    "messages": [{"role": "user", "content": "hello tensornet"}],
                    "max_tokens": 6,
                    "stream": true,
                    "stream_options": options,
                    "n": 1
                })))
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::OK);
            let (events, raw, saw_done) = collect_sse(response).await;
            assert!(saw_done);
            assert_eq!(raw.last().map(String::as_str), Some("[DONE]"));
            let finish_index = raw
                .iter()
                .position(|data| data.contains("\"finish_reason\":\"stop\""))
                .expect("finish chunk");
            assert_eq!(finish_index + 2, raw.len());
            let finish = &events[finish_index];
            assert_eq!(finish["usage"]["completion_tokens"], 6);
            assert_eq!(finish["usage"]["prompt_tokens"], 2);
            assert_eq!(finish["usage"]["total_tokens"], 8);
            assert_eq!(finish["x_tensornet"]["verified"], true);
        }
    }

    #[tokio::test]
    async fn n_one_is_accepted_and_unsupported_n_is_rejected() {
        let app = test_app(100_000, 0).await;
        for stream in [false, true] {
            let response = app
                .clone()
                .oneshot(chat_request(json!({
                    "model": "mock-tiny",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "stream": stream,
                    "n": 1
                })))
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                let (events, raw, saw_done) = collect_sse(response).await;
                assert!(saw_done);
                assert!(!raw.is_empty());
                assert_eq!(events[0]["object"], "chat.completion.chunk");
            } else {
                let value = collect_json(response).await;
                assert_eq!(value["object"], "chat.completion");
            }
        }
        for n in [0i64, 2, 5, 4_294_967_296] {
            for stream in [false, true] {
                let response = app
                    .clone()
                    .oneshot(chat_request(json!({
                        "model": "mock-tiny",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "stream": stream,
                        "n": n
                    })))
                    .await
                    .expect("response");
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                let value = collect_json(response).await;
                assert_eq!(value["error"]["type"], "invalid_request_error");
                assert_eq!(
                    value["error"]["message"],
                    format!("n must be 1 (multi-choice n>1 is not supported), got {n}")
                );
            }
        }
    }

    #[tokio::test]
    async fn malformed_stream_options_and_n_types_are_rejected() {
        let app = test_app(100_000, 0).await;
        let bodies = [
            json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": 5
            }),
            json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "stream_options": {"include_usage": "yes"}
            }),
            json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "n": "1"
            }),
            json!({
                "model": "mock-tiny",
                "messages": [{"role": "user", "content": "hi"}],
                "n": -1
            }),
        ];
        for body in bodies {
            let response = app
                .clone()
                .oneshot(chat_request(body))
                .await
                .expect("response");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let value = collect_json(response).await;
            assert_eq!(value["error"]["type"], "invalid_request_error");
        }
    }
}
