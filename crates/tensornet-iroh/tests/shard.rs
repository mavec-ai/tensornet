//! Integration tests for the public multiplexed shard RPC over offline loopback QUIC.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tensornet_core::{
    ChatMessage, DeviceKind, DeviceProfile, GenerateRequest, NodeId, RequestId, ShardForwardInput,
    ShardForwardOutput,
};
use tensornet_crypto::{Identity, verify_receipt};
use tensornet_engine::shard::{REFERENCE_MODEL_ID, ReferenceDraftProposer, ReferenceShardEngine};
use tensornet_engine::{Engine, MockEngine};
use tensornet_iroh::{
    ALPN_SHARD_MUX, AbuseConfig, EndpointOptions, IrohClient, IrohClientConfig, IrohNode,
    IrohServerConfig, RateLimitConfig, RelayMode, SecretKey, TokenBucketConfig,
};
use tensornet_ledger::Ledger;
use tensornet_net::shard::{
    ShardFinalize, ShardForward, ShardOpen, ShardRequest, ShardResponse, ShardRollback,
    read_shard_reply, write_shard_request,
};
use tensornet_net::{
    DeltaSender, Directory, InferRequest, InferResponse, NetError, NodeService, NodeTransport,
    REVOCATION_SCHEMA_V1, RemoteErrorCode, Revocation, RevocationReason, SignedRevocation,
    unix_ms_now,
};
use tensornet_node::{ChatRequest, Coordinator, Worker};
use tensornet_trust::{AuditSelector, verify_chain};
use tokio::sync::{Notify, mpsc};

fn secret(seed: u8) -> SecretKey {
    SecretKey::from_bytes(&[seed; 32])
}

fn node_id(seed: u8) -> NodeId {
    NodeId::new(*secret(seed).public().as_bytes())
}

fn offline_endpoint_options() -> EndpointOptions {
    EndpointOptions {
        relay_mode: RelayMode::Disabled,
        bind_addr: Some("127.0.0.1:0".parse().expect("loopback")),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

fn high_rate() -> RateLimitConfig {
    RateLimitConfig {
        ip: TokenBucketConfig {
            burst: 10_000,
            refill_interval: Duration::from_millis(1),
        },
        key: TokenBucketConfig {
            burst: 10_000,
            refill_interval: Duration::from_millis(1),
        },
    }
}

fn server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: offline_endpoint_options(),
        io_timeout: Duration::from_secs(2),
        request_timeout: Duration::from_secs(5),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 64,
        max_in_flight_per_peer: 64,
        abuse: AbuseConfig {
            max_in_flight_per_ip: 64,
            inference_rate: high_rate(),
            abort_budget: high_rate(),
            ..AbuseConfig::default()
        },
        max_concurrent_streams: 32,
        connection_idle_timeout: Duration::from_secs(30),
    }
}

fn client_config() -> IrohClientConfig {
    IrohClientConfig {
        endpoint: offline_endpoint_options(),
        connect_timeout: Duration::from_secs(3),
        manifest_timeout: Duration::from_secs(3),
        infer_timeout: Duration::from_secs(5),
        straggler_grace: Duration::from_millis(800),
        directory_timeout: Duration::from_secs(6),
        pool: Default::default(),
    }
}

fn device(usable_mb: u64) -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb: usable_mb + 1_000,
        reserve_mb: 1_000,
    }
}

fn reference_worker(seed: u8, usable_mb: u64) -> (Arc<Worker>, ReferenceShardEngine, NodeId) {
    let engine = ReferenceShardEngine::new();
    let whole: Arc<dyn Engine> = Arc::new(engine.clone());
    let shard: Arc<dyn tensornet_engine::shard::ShardEngine> = Arc::new(engine.clone());
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let id = identity.node_id();
    let worker =
        Worker::with_shard_engine(identity, whole, shard, device(usable_mb)).expect("worker");
    (Arc::new(worker), engine, id)
}

async fn start_reference_node(
    seed: u8,
    usable_mb: u64,
    config: IrohServerConfig,
    service_override: Option<Arc<dyn NodeService>>,
) -> (IrohNode, ReferenceShardEngine, NodeId) {
    let (worker, engine, id) = reference_worker(seed, usable_mb);
    let service = service_override.unwrap_or_else(|| {
        let service: Arc<dyn NodeService> = worker.clone();
        service
    });
    let node = IrohNode::start(secret(seed), config, service, worker.clone())
        .await
        .expect("start reference node");
    (node, engine, id)
}

async fn client_for(seed: u8, nodes: &[&IrohNode], config: IrohClientConfig) -> Arc<IrohClient> {
    let bootstraps = nodes.iter().map(|node| node.addr()).collect();
    Arc::new(
        IrohClient::bind(secret(seed), config, bootstraps)
            .await
            .expect("bind client"),
    )
}

fn coordinator_for(
    client: &Arc<IrohClient>,
    client_seed: u8,
    speculation: Option<u32>,
) -> Arc<Coordinator> {
    let directory: Arc<dyn Directory> = client.clone();
    let transport: Arc<dyn NodeTransport> = client.clone();
    let coordinator = Coordinator::new(
        Arc::new(Identity::from_seed([client_seed; 32])),
        directory,
        transport,
        Ledger::new(),
        AuditSelector::new(0).expect("audit"),
        100_000,
    )
    .expect("coordinator");
    let coordinator = match speculation {
        Some(k) => coordinator
            .with_speculation(k, Arc::new(ReferenceDraftProposer))
            .expect("speculation"),
        None => coordinator,
    };
    Arc::new(coordinator)
}

fn chat_request(max_tokens: u32) -> ChatRequest {
    ChatRequest {
        model: REFERENCE_MODEL_ID.to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 64,
        max_tokens,
    }
}

async fn whole_text(max_tokens: u32) -> String {
    let engine = ReferenceShardEngine::new();
    engine
        .generate(&GenerateRequest {
            request_id: RequestId::new_random(),
            model: REFERENCE_MODEL_ID.to_owned(),
            messages: vec![ChatMessage::new("user", "hello tensornet")],
            max_tokens,
            context_tokens: 64,
        })
        .await
        .expect("whole reference")
        .text
}

async fn wait_metrics(
    node: &IrohNode,
    label: &str,
    predicate: impl Fn(&tensornet_iroh::ServerMetricsSnapshot) -> bool,
) -> tensornet_iroh::ServerMetricsSnapshot {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let snapshot = node.metrics();
        if predicate(&snapshot) {
            return snapshot;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for metrics ({label}): {snapshot:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn wait_sessions_closed(engine: &ReferenceShardEngine) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while engine.session_count() != 0 {
        assert!(Instant::now() < deadline, "engine session did not close");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn ring_non_stream_and_stream_over_quic_with_pool_and_metrics() {
    let (node_a, _engine_a, node_a_id) = start_reference_node(1, 64, server_config(), None).await;
    let (node_b, _engine_b, node_b_id) = start_reference_node(2, 64, server_config(), None).await;
    let client = client_for(80, &[&node_a, &node_b], client_config()).await;
    let coordinator = coordinator_for(&client, 80, None);
    let expected = whole_text(4).await;
    let outcome = coordinator.chat(chat_request(4)).await.expect("ring quic");
    assert_eq!(outcome.output, expected);
    assert_eq!(outcome.stages.len(), 2);
    assert_eq!(
        outcome
            .stages
            .iter()
            .map(|stage| (stage.layer_lo, stage.layer_hi, stage.cost))
            .collect::<Vec<_>>(),
        vec![(0, 4, 16), (4, 8, 16)]
    );
    assert!(
        outcome
            .stages
            .iter()
            .all(|stage| stage.node == node_a_id || stage.node == node_b_id)
    );
    verify_chain(
        &outcome.request_id,
        &outcome
            .stages
            .iter()
            .map(|stage| stage.receipt.clone())
            .collect::<Vec<_>>(),
        Some(8),
    )
    .expect("chain verifies");
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("payer")
            .spent,
        32
    );
    assert_eq!(coordinator.balance(node_a_id).expect("a").earned, 16);
    assert_eq!(coordinator.balance(node_b_id).expect("b").earned, 16);

    for node in [&node_a, &node_b] {
        let metrics = wait_metrics(node, "shard rpcs", |snapshot| {
            snapshot.inference_responses_total >= 6
        })
        .await;
        assert!(metrics.inference_started_total >= 6, "{metrics:?}");
        assert!(metrics.streams_accepted_total >= 6, "{metrics:?}");
    }
    let stats = client.pool_stats();
    assert!(stats.connections_opened_total >= 2, "{stats:?}");
    assert!(stats.connections_reused_total > 0, "{stats:?}");
    // A second request reuses the existing pooled connections.
    let outcome = coordinator
        .chat(chat_request(4))
        .await
        .expect("second ring");
    assert_eq!(outcome.output, expected);
    let stats_after = client.pool_stats();
    assert_eq!(
        stats_after.connections_opened_total,
        stats.connections_opened_total
    );
    assert!(stats_after.connections_reused_total > stats.connections_reused_total);

    // Streaming with oracle speculation over the same pooled QUIC client.
    let streaming = coordinator_for(&client, 80, Some(2));
    let (tx, mut rx) = mpsc::channel(16);
    let outcome = streaming
        .chat_stream(chat_request(6), tx)
        .await
        .expect("streaming spec ring");
    let mut deltas = Vec::new();
    while let Some(delta) = rx.recv().await {
        deltas.push(delta);
    }
    assert_eq!(outcome.output, whole_text(6).await);
    assert_eq!(deltas.first().map(String::as_str), Some("honest"));
    assert_eq!(deltas.concat(), outcome.output);
    assert_eq!(outcome.stages.len(), 2);
    assert_eq!(
        streaming.balance(streaming.node_id()).expect("payer").spent,
        48
    );
    assert_eq!(streaming.balance(node_a_id).expect("a").earned, 24);
    assert_eq!(streaming.balance(node_b_id).expect("b").earned, 24);
}

#[tokio::test]
async fn shard_session_flow_on_one_pooled_connection_and_verify_receipt() {
    let (node, engine, id) = start_reference_node(1, 64, server_config(), None).await;
    let client = client_for(80, &[&node], client_config()).await;
    let request_id = RequestId::parse("req-quic-session").expect("id");
    let opened = client
        .shard(
            id,
            ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 8,
                context_tokens: 64,
            }),
        )
        .await
        .expect("open");
    assert_eq!(opened, ShardResponse::Opened);
    let prompt = client
        .shard(
            id,
            ShardRequest::Forward(ShardForward {
                request_id: request_id.clone(),
                chunk: 0,
                input: ShardForwardInput::Prompt {
                    messages: vec![ChatMessage::new("user", "hello tensornet")],
                },
            }),
        )
        .await
        .expect("forward prompt");
    let ShardResponse::Forward(prompt) = prompt else {
        panic!("expected forward");
    };
    assert_eq!(prompt.prompt_tokens, Some(2));
    assert_eq!(prompt.logits.expect("logits").rows(), 2);
    let token_step = client
        .shard(
            id,
            ShardRequest::Forward(ShardForward {
                request_id: request_id.clone(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![1] },
            }),
        )
        .await
        .expect("forward token");
    let ShardResponse::Forward(token_step) = token_step else {
        panic!("expected forward");
    };
    assert_eq!(token_step.logits.expect("logits").rows(), 1);
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Rollback(ShardRollback {
                    request_id: request_id.clone(),
                    chunk: 0,
                    tokens: 1,
                }),
            )
            .await
            .expect("rollback"),
        ShardResponse::RolledBack
    );
    let finalized = NodeTransport::shard(
        &*client,
        id,
        ShardRequest::Finalize(ShardFinalize {
            request_id: request_id.clone(),
            chunk: 0,
            accepted_tokens: 1,
            output_text: Some("honest".to_owned()),
        }),
    )
    .await
    .expect("finalize");
    let ShardResponse::Finalized(receipt) = finalized else {
        panic!("expected receipt");
    };
    verify_receipt(&receipt).expect("receipt signature");
    assert_eq!(receipt.signer, id);
    assert_eq!(receipt.body.request_id, request_id);
    assert_eq!((receipt.body.layer_lo, receipt.body.layer_hi), (0, 8));
    assert_eq!(receipt.body.accepted_tokens, 1);
    assert_eq!(engine.session_count(), 0);
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Close(tensornet_net::shard::ShardClose {
                    request_id,
                    chunk: 0,
                }),
            )
            .await
            .expect("close"),
        ShardResponse::Closed
    );
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1, "{stats:?}");
    assert!(stats.connections_reused_total >= 5, "{stats:?}");
}

#[tokio::test]
async fn malformed_shard_stream_resets_only_stream_and_sibling_succeeds() {
    let (node, _engine, id) = start_reference_node(1, 64, server_config(), None).await;
    let client = client_for(81, &[&node], client_config()).await;
    let connection = client
        .endpoint()
        .connect(node.addr(), ALPN_SHARD_MUX)
        .await
        .expect("raw shard connect");
    // Stream 1 declares a length above the 5 MiB cap.
    let (mut bad_send, mut bad_recv) = connection.open_bi().await.expect("bad stream");
    bad_send
        .write_all(&0x00ff_ffffu32.to_be_bytes())
        .await
        .expect("write hostile header");
    let _ = bad_send.finish();
    let mut probe = [0u8; 1];
    let reset = tokio::time::timeout(Duration::from_secs(2), bad_recv.read(&mut probe))
        .await
        .expect("bad stream reset wait");
    assert!(
        matches!(reset, Ok(None) | Err(_)),
        "malformed stream must reset: {reset:?}"
    );
    assert!(
        connection.close_reason().is_none(),
        "connection must survive"
    );
    // A sibling stream on the same connection completes a valid shard RPC.
    let (mut send, mut recv) = connection.open_bi().await.expect("sibling stream");
    let request_id = RequestId::parse("req-sibling").expect("id");
    write_shard_request(
        &mut send,
        &ShardRequest::Open(ShardOpen {
            request_id: request_id.clone(),
            chunk: 0,
            model: REFERENCE_MODEL_ID.to_owned(),
            layer_lo: 0,
            layer_hi: 1,
            context_tokens: 8,
        }),
    )
    .await
    .expect("write open");
    send.finish().expect("finish open");
    let reply = read_shard_reply(&mut recv)
        .await
        .expect("read reply")
        .expect("reply frame");
    assert_eq!(
        reply,
        tensornet_net::shard::ShardReply::Ok(ShardResponse::Opened)
    );
    assert!(connection.close_reason().is_none());
    let metrics = wait_metrics(&node, "malformed sibling", |snapshot| {
        snapshot.streams_accepted_total >= 2
    })
    .await;
    assert!(metrics.streams_active <= 1, "{metrics:?}");
    // A normal pooled client call also opens its connection and reuses it.
    let pooled_id = RequestId::parse("req-pooled-after-malformed").expect("id");
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Open(ShardOpen {
                    request_id: pooled_id.clone(),
                    chunk: 0,
                    model: REFERENCE_MODEL_ID.to_owned(),
                    layer_lo: 0,
                    layer_hi: 1,
                    context_tokens: 8,
                }),
            )
            .await
            .expect("pooled open"),
        ShardResponse::Opened
    );
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Close(tensornet_net::shard::ShardClose {
                    request_id: pooled_id,
                    chunk: 0,
                }),
            )
            .await
            .expect("pooled close"),
        ShardResponse::Closed
    );
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1, "{stats:?}");
    assert!(stats.connections_reused_total >= 1, "{stats:?}");
}

struct BlockingOpenService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

impl BlockingOpenService {
    async fn handle(
        &self,
        caller: Option<NodeId>,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        if matches!(&request, ShardRequest::Open(_)) {
            let response = self.inner.handle_shard(caller, request).await?;
            self.entered.notify_one();
            self.release.notified().await;
            return Ok(response);
        }
        self.inner.handle_shard(caller, request).await
    }
}

#[async_trait]
impl NodeService for BlockingOpenService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        self.inner.handle_infer_stream(request, deltas).await
    }

    async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
        self.handle(None, request).await
    }

    async fn shard_from(
        &self,
        caller: NodeId,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        self.handle(Some(caller), request).await
    }
}

#[tokio::test]
async fn overloaded_admission_returns_overloaded_and_keeps_session() {
    let (worker, service_engine, _) = reference_worker(1, 64);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let service: Arc<dyn NodeService> = Arc::new(BlockingOpenService {
        inner: worker.clone(),
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let mut config = server_config();
    config.max_in_flight_requests = 1;
    config.max_in_flight_per_peer = 1;
    config.abuse.max_in_flight_per_ip = 1;
    let (node, _node_engine, id) = start_reference_node(1, 64, config, Some(service)).await;
    let client = client_for(80, &[&node], client_config()).await;
    let request_id = RequestId::parse("req-overload").expect("id");
    let open0 = ShardRequest::Open(ShardOpen {
        request_id: request_id.clone(),
        chunk: 0,
        model: REFERENCE_MODEL_ID.to_owned(),
        layer_lo: 0,
        layer_hi: 1,
        context_tokens: 8,
    });
    let open1 = ShardRequest::Open(ShardOpen {
        request_id: request_id.clone(),
        chunk: 1,
        model: REFERENCE_MODEL_ID.to_owned(),
        layer_lo: 0,
        layer_hi: 1,
        context_tokens: 8,
    });
    let client_first = Arc::clone(&client);
    let first = tokio::spawn(async move { client_first.shard(id, open0).await });
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("first open entered");
    let second = client.shard(id, open1).await.expect_err("overloaded");
    match second {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded, "{remote:?}");
            assert!(remote.message.contains("too many in-flight"), "{remote:?}");
        }
        other => panic!("expected remote overloaded, got {other:?}"),
    }
    release.notify_one();
    assert_eq!(
        first.await.expect("join").expect("first open"),
        ShardResponse::Opened
    );
    assert_eq!(
        service_engine.session_count(),
        1,
        "overload must keep session alive"
    );
    let forwarded = client
        .shard(
            id,
            ShardRequest::Forward(ShardForward {
                request_id: request_id.clone(),
                chunk: 0,
                input: ShardForwardInput::Prompt {
                    messages: vec![ChatMessage::new("user", "hello tensornet")],
                },
            }),
        )
        .await
        .expect("session usable after overload");
    assert!(matches!(forwarded, ShardResponse::Forward(_)));
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Close(tensornet_net::shard::ShardClose {
                    request_id,
                    chunk: 0,
                }),
            )
            .await
            .expect("session intact close"),
        ShardResponse::Closed
    );
    assert_eq!(service_engine.session_count(), 0);
}

#[tokio::test]
async fn per_peer_quota_enforced_over_quic() {
    let (node, engine, id) = start_reference_node(1, 64, server_config(), None).await;
    let client = client_for(80, &[&node], client_config()).await;
    let request_id = RequestId::parse("req-quota").expect("id");
    for chunk in 0..16u32 {
        let response = client
            .shard(
                id,
                ShardRequest::Open(ShardOpen {
                    request_id: request_id.clone(),
                    chunk,
                    model: REFERENCE_MODEL_ID.to_owned(),
                    layer_lo: 0,
                    layer_hi: 1,
                    context_tokens: 8,
                }),
            )
            .await
            .expect("open within quota");
        assert_eq!(response, ShardResponse::Opened);
    }
    let error = client
        .shard(
            id,
            ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: 16,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("peer quota");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed, "{remote:?}");
            assert_eq!(remote.message, "too many shard sessions for peer");
        }
        other => panic!("expected handler remote error, got {other:?}"),
    }
    assert_eq!(engine.session_count(), 16);
    for chunk in 0..16u32 {
        assert_eq!(
            client
                .shard(
                    id,
                    ShardRequest::Close(tensornet_net::shard::ShardClose {
                        request_id: request_id.clone(),
                        chunk,
                    }),
                )
                .await
                .expect("close"),
            ShardResponse::Closed
        );
    }
    wait_sessions_closed(&engine).await;
}

struct FailOnceOpenService {
    inner: Arc<Worker>,
    failed: Arc<AtomicBool>,
}

#[async_trait]
impl NodeService for FailOnceOpenService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
        self.handle(None, request).await
    }

    async fn shard_from(
        &self,
        caller: NodeId,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        self.handle(Some(caller), request).await
    }
}

impl FailOnceOpenService {
    async fn handle(
        &self,
        caller: Option<NodeId>,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        if matches!(&request, ShardRequest::Open(_)) && !self.failed.swap(true, Ordering::SeqCst) {
            return Err(NetError::Handler("synthetic shard failure".to_owned()));
        }
        self.inner.handle_shard(caller, request).await
    }
}

#[tokio::test]
async fn hot_spare_failure_wrapper_over_quic() {
    let (node_a, _engine_a, id_a) = start_reference_node(1, 70, server_config(), None).await;
    let (worker_b, _engine_b, _) = reference_worker(2, 69);
    let service_b: Arc<dyn NodeService> = Arc::new(FailOnceOpenService {
        inner: worker_b.clone(),
        failed: Arc::new(AtomicBool::new(false)),
    });
    let (node_b, _engine_b, id_b) =
        start_reference_node(2, 69, server_config(), Some(service_b)).await;
    let (node_c, _engine_c, id_c) = start_reference_node(3, 64, server_config(), None).await;
    let client = client_for(80, &[&node_a, &node_b, &node_c], client_config()).await;
    let coordinator = coordinator_for(&client, 80, None);
    let outcome = coordinator
        .chat(chat_request(4))
        .await
        .expect("hot spare quic");
    assert_eq!(outcome.output, whole_text(4).await);
    assert_eq!(
        outcome
            .stages
            .iter()
            .map(|stage| stage.node)
            .collect::<Vec<_>>(),
        vec![id_a, id_c]
    );
    assert_eq!(coordinator.balance(id_a).expect("a").earned, 16);
    assert_eq!(coordinator.balance(id_b).expect("b").earned, 0);
    assert_eq!(coordinator.balance(id_c).expect("c").earned, 16);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("payer")
            .spent,
        32
    );
    let _ = node_b;
}

struct PendingPromptService {
    inner: Arc<Worker>,
}

#[async_trait]
impl NodeService for PendingPromptService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
        self.handle(None, request).await
    }

    async fn shard_from(
        &self,
        caller: NodeId,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        self.handle(Some(caller), request).await
    }
}

impl PendingPromptService {
    async fn handle(
        &self,
        caller: Option<NodeId>,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        if matches!(
            &request,
            ShardRequest::Forward(ShardForward {
                input: ShardForwardInput::Prompt { .. },
                ..
            })
        ) {
            return std::future::pending::<Result<ShardResponse, NetError>>().await;
        }
        self.inner.handle_shard(caller, request).await
    }
}

#[tokio::test]
async fn shard_timeout_resets_stream_and_connection_still_works() {
    let (worker, _engine, _) = reference_worker(1, 64);
    let service: Arc<dyn NodeService> = Arc::new(PendingPromptService { inner: worker });
    let (node, _engine, id) = start_reference_node(1, 64, server_config(), Some(service)).await;
    let mut config = client_config();
    config.infer_timeout = Duration::from_millis(150);
    let client = client_for(80, &[&node], config).await;
    let request_id = RequestId::parse("req-timeout").expect("id");
    client
        .shard(
            id,
            ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 8,
                context_tokens: 64,
            }),
        )
        .await
        .expect("open");
    let before_aborted = node.metrics().inference_aborted_by_client_total;
    let error = client
        .shard(
            id,
            ShardRequest::Forward(ShardForward {
                request_id: request_id.clone(),
                chunk: 0,
                input: ShardForwardInput::Prompt {
                    messages: vec![ChatMessage::new("user", "hello tensornet")],
                },
            }),
        )
        .await
        .expect_err("timeout");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("shard request timed out after")),
        "got {error:?}"
    );
    // The client reset is observed by the server (stream reset/no reply).
    let _ = wait_metrics(&node, "timeout reset", |snapshot| {
        snapshot.inference_aborted_by_client_total > before_aborted
            || snapshot.inference_write_failed_total > 0
    })
    .await;
    // Connection survives the timed-out stream and remains usable.
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(
        client
            .shard(
                id,
                ShardRequest::Close(tensornet_net::shard::ShardClose {
                    request_id,
                    chunk: 0,
                }),
            )
            .await
            .expect("close after timeout"),
        ShardResponse::Closed
    );
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1, "{stats:?}");
    assert!(stats.connections_reused_total >= 2, "{stats:?}");
}

#[tokio::test]
async fn unsupported_service_returns_handler_failed_remote() {
    let identity = Arc::new(Identity::from_seed([30u8; 32]));
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let worker = Arc::new(Worker::new(
        identity,
        engine,
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 4_096,
            reserve_mb: 1_024,
        },
    ));
    let node = IrohNode::start(secret(30), server_config(), worker.clone(), worker)
        .await
        .expect("mock node");
    let client = client_for(80, &[&node], client_config()).await;
    let request_id = RequestId::parse("req-unsupported").expect("id");
    let error = client
        .shard(
            node_id(30),
            ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: 0,
                model: "mock-tiny".to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("unsupported");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed, "{remote:?}");
            assert_eq!(remote.message, "shard RPC is not supported");
            assert_eq!(remote.request_id, Some(request_id));
        }
        other => panic!("expected handler failed remote, got {other:?}"),
    }
}

#[tokio::test]
async fn three_stage_ring_over_quic_settles_all_stages() {
    // 46 MiB usable fits exactly 3 shard layers for the reference model at
    // context 64 (45 MiB weights + 1 MiB KV), forcing 3+3+2 across three nodes.
    let (node_a, _ea, id_a) = start_reference_node(1, 46, server_config(), None).await;
    let (node_b, _eb, id_b) = start_reference_node(2, 46, server_config(), None).await;
    let (node_c, _ec, id_c) = start_reference_node(3, 46, server_config(), None).await;
    let client = client_for(80, &[&node_a, &node_b, &node_c], client_config()).await;
    let coordinator = coordinator_for(&client, 80, None);
    let outcome = coordinator
        .chat(chat_request(4))
        .await
        .expect("3-stage ring");
    assert_eq!(outcome.output, whole_text(4).await);
    assert_eq!(outcome.stages.len(), 3);
    assert_eq!(
        outcome
            .stages
            .iter()
            .map(|stage| (stage.layer_lo, stage.layer_hi, stage.cost))
            .collect::<Vec<_>>(),
        vec![(0, 3, 12), (3, 6, 12), (6, 8, 8)]
    );
    assert_eq!(outcome.cost, 32);
    verify_chain(
        &outcome.request_id,
        &outcome
            .stages
            .iter()
            .map(|stage| stage.receipt.clone())
            .collect::<Vec<_>>(),
        Some(8),
    )
    .expect("3-stage chain");
    let mut nodes = vec![
        outcome.stages[0].node,
        outcome.stages[1].node,
        outcome.stages[2].node,
    ];
    nodes.sort();
    let mut expected = vec![id_a, id_b, id_c];
    expected.sort();
    assert_eq!(nodes, expected);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("payer")
            .spent,
        32
    );
    assert_eq!(
        coordinator
            .balance(outcome.stages[0].node)
            .expect("s0")
            .earned,
        12
    );
    assert_eq!(
        coordinator
            .balance(outcome.stages[1].node)
            .expect("s1")
            .earned,
        12
    );
    assert_eq!(
        coordinator
            .balance(outcome.stages[2].node)
            .expect("s2")
            .earned,
        8
    );
}

#[tokio::test]
async fn global_session_quota_enforced_over_quic() {
    let (node, engine, id) = start_reference_node(1, 64, server_config(), None).await;
    let mut clients = Vec::new();
    for peer in 0u8..8 {
        let client = client_for(100 + peer, &[&node], client_config()).await;
        let request_id = RequestId::parse(format!("req-global-{peer}")).expect("id");
        for chunk in 0..16u32 {
            let response = client
                .shard(
                    id,
                    ShardRequest::Open(ShardOpen {
                        request_id: request_id.clone(),
                        chunk,
                        model: REFERENCE_MODEL_ID.to_owned(),
                        layer_lo: 0,
                        layer_hi: 1,
                        context_tokens: 8,
                    }),
                )
                .await
                .expect("open under global cap");
            assert_eq!(response, ShardResponse::Opened);
        }
        clients.push(client);
    }
    assert_eq!(engine.session_count(), 128);
    let ninth = client_for(120, &[&node], client_config()).await;
    let request_id = RequestId::parse("req-global-over").expect("id");
    let error = ninth
        .shard(
            id,
            ShardRequest::Open(ShardOpen {
                request_id,
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("global cap");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed, "{remote:?}");
            assert_eq!(remote.message, "too many active shard sessions");
        }
        other => panic!("expected global cap handler error, got {other:?}"),
    }
    assert_eq!(engine.session_count(), 128);
}

enum BadServiceMode {
    InvalidReply,
    InternalError,
}

struct BadShardService {
    inner: Arc<Worker>,
    mode: BadServiceMode,
}

#[async_trait]
impl NodeService for BadShardService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn shard(&self, _request: ShardRequest) -> Result<ShardResponse, NetError> {
        match self.mode {
            BadServiceMode::InvalidReply => Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: None,
                logits: None,
                prompt_tokens: Some(0),
            })),
            BadServiceMode::InternalError => Err(NetError::Transport("oops\nsecret".to_owned())),
        }
    }
}

#[tokio::test]
async fn invalid_reply_and_internal_errors_are_sanitized_over_quic() {
    let (inner, _engine, _) = reference_worker(1, 64);
    let invalid_service: Arc<dyn NodeService> = Arc::new(BadShardService {
        inner: Arc::clone(&inner),
        mode: BadServiceMode::InvalidReply,
    });
    let (node_invalid, _e, id_invalid) =
        start_reference_node(1, 64, server_config(), Some(invalid_service)).await;
    let client = client_for(80, &[&node_invalid], client_config()).await;
    let request_id = RequestId::parse("req-bad-reply").expect("id");
    let error = client
        .shard(
            id_invalid,
            ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("invalid service reply");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Internal, "{remote:?}");
            assert_eq!(remote.message, "shard response validation failed");
        }
        other => panic!("expected internal replacement error, got {other:?}"),
    }

    let (inner, _engine, _) = reference_worker(2, 64);
    let internal_service: Arc<dyn NodeService> = Arc::new(BadShardService {
        inner,
        mode: BadServiceMode::InternalError,
    });
    let (node_internal, _e, id_internal) =
        start_reference_node(2, 64, server_config(), Some(internal_service)).await;
    let client = client_for(81, &[&node_internal], client_config()).await;
    let error = client
        .shard(
            id_internal,
            ShardRequest::Open(ShardOpen {
                request_id: RequestId::parse("req-internal").expect("id"),
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("internal error");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Internal, "{remote:?}");
            assert!(remote.message.contains("oops secret"), "{remote:?}");
            assert!(!remote.message.contains('\n'), "{remote:?}");
        }
        other => panic!("expected sanitized internal error, got {other:?}"),
    }
}

#[tokio::test]
async fn self_revoked_node_denies_shard_rpc() {
    let (node, _engine, id) = start_reference_node(1, 64, server_config(), None).await;
    let now = unix_ms_now().expect("clock");
    let identity = Identity::from_seed([1u8; 32]);
    let revocation = SignedRevocation::sign(
        &identity,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: id,
            issued_unix_ms: now,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("sign revocation");
    let sync_client = client_for(80, &[&node], client_config()).await;
    sync_client
        .add_revocation(revocation)
        .expect("seed revocation");
    let view = sync_client.directory_view().await.expect("sync");
    assert!(view.manifests.is_empty());
    let fresh = client_for(81, &[&node], client_config()).await;
    let error = fresh
        .shard(
            id,
            ShardRequest::Open(ShardOpen {
                request_id: RequestId::parse("req-revoked").expect("id"),
                chunk: 0,
                model: REFERENCE_MODEL_ID.to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("revoked shard denial");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed, "{remote:?}");
            assert!(remote.message.contains("revoked"), "{remote:?}");
        }
        other => panic!("expected revoked handler error, got {other:?}"),
    }
}
