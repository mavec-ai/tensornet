//! Integration tests for the iroh transport over localhost (offline direct mode,
//! no relays/DNS, no external network).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use iroh::endpoint::{Connection, presets};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, RelayMode};
use tensornet_core::{
    ChatMessage, DeviceKind, DeviceProfile, GenerateRequest, ModelProfile, NodeId, RequestId,
};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, EngineError, Generation, MockEngine, mock_model};
use tensornet_iroh::directory::{
    DirectoryMessage, DirectoryMessageV2, read_directory_frame, read_directory_v2_frame,
    write_directory_frame, write_directory_v2_frame,
};
use tensornet_iroh::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_STREAM, AbuseConfig,
    EndpointAddr, EndpointOptions, IrohClient, IrohClientConfig, IrohError, IrohNode,
    IrohServerConfig, SecretKey,
};
use tensornet_ledger::Ledger;
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, DeltaSender, Directory, DirectoryView, InferRequest, InferResponse,
    MANIFEST_SCHEMA_V1, MAX_CHUNK_BYTES, NetError, NodeManifest, NodeService, NodeTransport,
    REVOCATION_SCHEMA_V1, RemoteError, RemoteErrorCode, Revocation, RevocationReason,
    STREAM_CHANNEL_CAPACITY, SignedNodeManifest, SignedRevocation, StreamChunk, WireBody,
    WireFrame, read_frame, unix_ms_now, write_frame,
};
use tensornet_node::{ChatRequest, Coordinator, Worker};
use tensornet_trust::AuditSelector;
use tokio::sync::Notify;

fn offline_endpoint_options() -> EndpointOptions {
    EndpointOptions {
        relay_mode: tensornet_iroh::RelayMode::Disabled,
        bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

fn offline_client_config() -> IrohClientConfig {
    IrohClientConfig {
        endpoint: offline_endpoint_options(),
        connect_timeout: Duration::from_secs(2),
        manifest_timeout: Duration::from_secs(3),
        infer_timeout: Duration::from_secs(5),
        straggler_grace: Duration::from_millis(1_500),
        directory_timeout: Duration::from_secs(6),
        pool: Default::default(),
    }
}

fn offline_server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: offline_endpoint_options(),
        io_timeout: Duration::from_secs(2),
        request_timeout: Duration::from_secs(5),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 8,
        max_in_flight_per_peer: 2,
        abuse: AbuseConfig::default(),
        max_concurrent_streams: 16,
        connection_idle_timeout: Duration::from_secs(30),
    }
}

fn device(memory_mb: u64, reserve_mb: u64) -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb,
        reserve_mb,
    }
}

fn mock_worker(seed: u8, device: DeviceProfile) -> Arc<Worker> {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    Arc::new(Worker::new(identity, engine, device))
}

fn secret(seed: u8) -> SecretKey {
    SecretKey::from_bytes(&[seed; 32])
}

async fn start_worker_node(seed: u8, device: DeviceProfile) -> (IrohNode, Arc<Worker>) {
    let worker = mock_worker(seed, device);
    let service: Arc<dyn NodeService> = worker.clone();
    let node = IrohNode::start(
        secret(seed),
        offline_server_config(),
        service,
        worker.clone(),
    )
    .await
    .expect("start worker node");
    (node, worker)
}

async fn start_service_node(
    seed: u8,
    device: DeviceProfile,
    service: Arc<dyn NodeService>,
    config: IrohServerConfig,
) -> IrohNode {
    let manifests = mock_worker(seed, device);
    IrohNode::start(secret(seed), config, service, manifests)
        .await
        .expect("start service node")
}

async fn client_with(
    seed: u8,
    bootstraps: Vec<EndpointAddr>,
    config: IrohClientConfig,
) -> IrohClient {
    IrohClient::bind(secret(seed), config, bootstraps)
        .await
        .expect("bind client")
}

fn chat_request(max_tokens: u32) -> ChatRequest {
    ChatRequest {
        model: "mock-tiny".to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 32,
        max_tokens,
    }
}

fn infer_request(prompt: &str, max_tokens: u32) -> InferRequest {
    InferRequest {
        request_id: RequestId::new_random(),
        model: "mock-tiny".to_owned(),
        messages: vec![ChatMessage::new("user", prompt)],
        max_tokens,
        context_tokens: 32,
    }
}

fn coordinator_for(client: &Arc<IrohClient>, client_seed: u8, starter_credit: u64) -> Coordinator {
    let directory: Arc<dyn Directory> = client.clone();
    let transport: Arc<dyn tensornet_net::NodeTransport> = client.clone();
    Coordinator::new(
        Arc::new(Identity::from_seed([client_seed; 32])),
        directory,
        transport,
        Ledger::new(),
        AuditSelector::new(0).expect("audit selector"),
        starter_credit,
    )
    .expect("coordinator")
}

#[tokio::test]
async fn manifest_exchange_verifies_signatures_and_endpoint_binding() {
    let (node_a, _worker_a) = start_worker_node(41, device(4_096, 1_024)).await;
    let (node_b, _worker_b) = start_worker_node(42, device(4_096, 1_024)).await;
    let id_a = node_a.node_id();
    let id_b = node_b.node_id();
    assert_eq!(id_a, Identity::from_seed([41u8; 32]).node_id());
    assert_eq!(id_b, Identity::from_seed([42u8; 32]).node_id());
    assert_eq!(node_a.endpoint_id().as_bytes(), id_a.as_bytes());

    let client = client_with(
        50,
        vec![node_a.addr(), node_b.addr()],
        offline_client_config(),
    )
    .await;
    let manifests = client.manifests().await.expect("manifests");
    assert_eq!(manifests.len(), 2);
    let ids: Vec<NodeId> = manifests
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert!(ids.contains(&id_a));
    assert!(ids.contains(&id_b));
    let now = tensornet_net::unix_ms_now().expect("clock");
    for manifest in &manifests {
        manifest.verify_at(now).expect("manifest verifies");
        assert_eq!(
            manifest.manifest.models[0].id, "mock-tiny",
            "model digests come from signed node manifests"
        );
    }
    client.close().await;
    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn end_to_end_inference_verifies_receipt_and_settles_over_quic() {
    let (node, _worker) = start_worker_node(51, device(4_096, 1_024)).await;
    let worker_id = node.node_id();
    let client = Arc::new(client_with(52, vec![node.addr()], offline_client_config()).await);
    let coordinator = coordinator_for(&client, 53, 100_000);

    let outcome = coordinator.chat(chat_request(8)).await.expect("chat");
    assert_eq!(outcome.node, worker_id);
    assert!(!outcome.output.is_empty());
    assert_eq!(outcome.completion_tokens, 8);
    assert_eq!(outcome.cost, 96);
    assert_eq!(outcome.receipt.signer, worker_id);
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        96
    );
    assert_eq!(
        coordinator
            .balance(Identity::from_seed([53u8; 32]).node_id())
            .expect("client balance")
            .available(),
        100_000 - 96
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct TamperingService {
    inner: Arc<Worker>,
}

#[async_trait]
impl NodeService for TamperingService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        let mut response = self.inner.handle_infer(request).await?;
        response.output.push_str(" tampered");
        Ok(response)
    }
}

#[tokio::test]
async fn tampered_output_is_rejected_over_quic_and_not_settled() {
    let worker = mock_worker(61, device(4_096, 1_024));
    let node = start_service_node(
        61,
        device(4_096, 1_024),
        Arc::new(TamperingService {
            inner: worker.clone(),
        }),
        offline_server_config(),
    )
    .await;
    let worker_id = node.node_id();
    let client = Arc::new(client_with(62, vec![node.addr()], offline_client_config()).await);
    let coordinator = coordinator_for(&client, 63, 100_000);
    let error = coordinator
        .chat(chat_request(8))
        .await
        .expect_err("tampered output must be rejected");
    assert!(matches!(
        error,
        tensornet_node::NodeError::ReceiptMismatch("output digest mismatch")
    ));
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        0
    );
    assert_eq!(
        coordinator
            .balance(Identity::from_seed([63u8; 32]).node_id())
            .expect("client balance")
            .available(),
        100_000
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct FailingService;

#[async_trait]
impl NodeService for FailingService {
    async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
        Err(NetError::Handler("synthetic node failure".to_owned()))
    }
}

#[tokio::test]
async fn remote_handler_error_and_fallback_to_next_candidate() {
    // Failing node advertises less usable memory so best-fit picks it first.
    let failing = start_service_node(
        71,
        device(1_536, 512),
        Arc::new(FailingService),
        offline_server_config(),
    )
    .await;
    let failing_id = failing.node_id();
    let (good, _worker) = start_worker_node(72, device(8_192, 2_048)).await;
    let good_id = good.node_id();

    let client = Arc::new(
        client_with(
            73,
            vec![failing.addr(), good.addr()],
            offline_client_config(),
        )
        .await,
    );

    // Direct call surfaces the structured remote error over the wire.
    let remote = client
        .infer(failing_id, infer_request("hi", 4))
        .await
        .expect_err("failing node must return remote error");
    match remote {
        NetError::Remote(error) => {
            assert_eq!(error.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(error.message, "synthetic node failure");
        }
        other => panic!("expected remote error, got {other:?}"),
    }

    // Coordinator falls back to the healthy node and settles only with it.
    let coordinator = coordinator_for(&client, 74, 100_000);
    let outcome = coordinator.chat(chat_request(8)).await.expect("fallback");
    assert_eq!(outcome.node, good_id);
    assert_eq!(outcome.receipt.signer, good_id);
    assert_eq!(
        coordinator.balance(good_id).expect("good balance").earned,
        96
    );
    assert_eq!(
        coordinator
            .balance(failing_id)
            .expect("failing balance")
            .earned,
        0
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    failing.shutdown().await.expect("shutdown failing");
    good.shutdown().await.expect("shutdown good");
}

fn signed_manifest(seed: u8, now: u64) -> SignedNodeManifest {
    let identity = Identity::from_seed([seed; 32]);
    let body = NodeManifest {
        schema: MANIFEST_SCHEMA_V1,
        node_id: identity.node_id(),
        device: device(4_096, 1_024),
        models: vec![mock_model()],
        engine_digest: [9u8; 32],
        issued_unix_ms: now,
        expires_unix_ms: now + DEFAULT_MANIFEST_TTL_MS,
    };
    SignedNodeManifest::sign(&identity, body).expect("sign manifest")
}

struct RawDirectoryHandler {
    response: Arc<dyn Fn() -> DirectoryMessage + Send + Sync>,
    delay: Duration,
}

impl std::fmt::Debug for RawDirectoryHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawDirectoryHandler")
    }
}

impl ProtocolHandler for RawDirectoryHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_directory_frame(&mut recv).await;
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let message = (self.response)();
        if write_directory_frame(&mut send, &message).await.is_ok() {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

struct RawDirectoryServer {
    router: Router,
    addr: EndpointAddr,
}

impl RawDirectoryServer {
    async fn shutdown(self) {
        self.router
            .shutdown()
            .await
            .expect("shutdown raw directory");
    }
}

async fn start_raw_directory_server(
    seed: u8,
    response: impl Fn() -> DirectoryMessage + Send + Sync + 'static,
) -> RawDirectoryServer {
    start_delayed_raw_directory_server(seed, Duration::ZERO, response).await
}

async fn start_delayed_raw_directory_server(
    seed: u8,
    delay: Duration,
    response: impl Fn() -> DirectoryMessage + Send + Sync + 'static,
) -> RawDirectoryServer {
    let endpoint = Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(vec![ALPN_DIRECTORY.to_vec()])
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(
            "127.0.0.1:0"
                .parse::<std::net::SocketAddr>()
                .expect("loopback bind addr"),
        )
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind raw directory server");
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryHandler {
                response: Arc::new(response),
                delay,
            },
        )
        .spawn();
    RawDirectoryServer { router, addr }
}

async fn raw_endpoint(seed: u8, alpns: Vec<Vec<u8>>) -> Endpoint {
    let builder = Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(alpns)
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(
            "127.0.0.1:0"
                .parse::<std::net::SocketAddr>()
                .expect("loopback bind addr"),
        )
        .expect("valid bind addr");
    builder.bind().await.expect("bind raw endpoint")
}

fn signed_revocation(seed: u8, issued_unix_ms: u64) -> SignedRevocation {
    let identity = Identity::from_seed([seed; 32]);
    SignedRevocation::sign(
        &identity,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: identity.node_id(),
            issued_unix_ms,
            reason: RevocationReason::Retired,
        },
    )
    .expect("sign revocation")
}

struct RawDirectoryV2Handler {
    response: Arc<dyn Fn() -> DirectoryMessageV2 + Send + Sync>,
}

impl std::fmt::Debug for RawDirectoryV2Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawDirectoryV2Handler")
    }
}

impl ProtocolHandler for RawDirectoryV2Handler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_directory_v2_frame(&mut recv).await;
        let message = (self.response)();
        if write_directory_v2_frame(&mut send, &message).await.is_ok() {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

async fn start_raw_directory_v2_server(
    seed: u8,
    response: impl Fn() -> DirectoryMessageV2 + Send + Sync + 'static,
) -> RawDirectoryServer {
    let endpoint = raw_endpoint(seed, vec![ALPN_DIRECTORY_V2.to_vec()]).await;
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY_V2,
            RawDirectoryV2Handler {
                response: Arc::new(response),
            },
        )
        .spawn();
    RawDirectoryServer { router, addr }
}

#[tokio::test]
async fn malicious_directory_responses_are_filtered_or_rejected() {
    let now = unix_ms_now().expect("clock");

    // Server 81 returns its valid own manifest plus an invalid tampered extra.
    let good = signed_manifest(81, now);
    let mut tampered = signed_manifest(82, now);
    tampered.manifest.models[0].digest[0] ^= 0xff;
    let good_for_server = good.clone();
    let tampered_for_server = tampered.clone();
    let server_a = start_raw_directory_server(81, move || {
        DirectoryMessage::ManifestResponse(vec![
            good_for_server.clone(),
            tampered_for_server.clone(),
        ])
    })
    .await;
    let client = client_with(1, vec![server_a.addr.clone()], offline_client_config()).await;
    let manifests = client
        .manifests()
        .await
        .expect("valid own manifest survives tampered extra");
    assert_eq!(manifests, vec![good.clone()]);
    client.close().await;
    server_a.shutdown().await;

    // Server 82 returns only a tampered manifest claiming its own id.
    let tampered_only = tampered.clone();
    let server_b = start_raw_directory_server(82, move || {
        DirectoryMessage::ManifestResponse(vec![tampered_only.clone()])
    })
    .await;
    let client = client_with(2, vec![server_b.addr.clone()], offline_client_config()).await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    server_b.shutdown().await;

    // Server 83 returns a valid manifest for someone else, not its own.
    let other_manifest = good.clone();
    let server_c = start_raw_directory_server(83, move || {
        DirectoryMessage::ManifestResponse(vec![other_manifest.clone()])
    })
    .await;
    let client = client_with(3, vec![server_c.addr.clone()], offline_client_config()).await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    server_c.shutdown().await;

    // Server 84 returns a sanitized remote error.
    let server_d = start_raw_directory_server(84, move || {
        DirectoryMessage::Error(RemoteError::new(
            None,
            RemoteErrorCode::Internal,
            "directory down",
        ))
    })
    .await;
    let client = client_with(4, vec![server_d.addr.clone()], offline_client_config()).await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    server_d.shutdown().await;
}

#[tokio::test]
async fn multiple_bootstraps_skip_unreachable_and_add_peer_is_live() {
    let (node_a, _worker_a) = start_worker_node(84, device(4_096, 1_024)).await;
    let (node_b, _worker_b) = start_worker_node(85, device(4_096, 1_024)).await;
    let id_a = node_a.node_id();
    let id_b = node_b.node_id();

    // A bound UDP socket that never speaks QUIC: the dial stalls until timeout.
    let blackhole = std::net::UdpSocket::bind("127.0.0.1:0").expect("blackhole udp socket");
    let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
    let unreachable_id = secret(86).public();
    let unreachable = EndpointAddr::new(unreachable_id).with_ip_addr(blackhole_addr);
    let mut config = offline_client_config();
    config.connect_timeout = Duration::from_secs(5);
    config.manifest_timeout = Duration::from_secs(5);
    let client = Arc::new(client_with(87, vec![unreachable, node_a.addr()], config).await);

    let started = std::time::Instant::now();
    let manifests = client.manifests().await.expect("healthy bootstrap wins");
    let elapsed = started.elapsed();
    assert_eq!(manifests.len(), 1);
    assert_eq!(manifests[0].manifest.node_id, id_a);
    assert!(
        elapsed < Duration::from_secs(3),
        "straggler grace should bound directory latency, took {elapsed:?}"
    );
    drop(blackhole);

    // A peer added after bind is immediately queried by Directory and dialable.
    client.add_peer(node_b.addr());
    let manifests = client.manifests().await.expect("both peers");
    let ids: Vec<NodeId> = manifests
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert_eq!(ids, vec![id_a, id_b]);

    let response = client
        .infer(id_b, infer_request("hi", 4))
        .await
        .expect("infer via added peer");
    assert_eq!(response.receipt.signer, id_b);

    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

struct BlockingService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl NodeService for BlockingService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.entered.notify_one();
        self.release.notified().await;
        self.inner.handle_infer(request).await
    }
}

#[tokio::test]
async fn overload_returns_structured_remote_error_and_releases_slot() {
    let worker = mock_worker(91, device(4_096, 1_024));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = offline_server_config();
    config.max_in_flight_requests = 1;
    config.max_in_flight_per_peer = 2;
    let node = start_service_node(
        91,
        device(4_096, 1_024),
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(92, vec![node.addr()], offline_client_config()).await);

    let first_client = Arc::clone(&client);
    let first =
        tokio::spawn(async move { first_client.infer(node_id, infer_request("first", 4)).await });
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("first request reached service");

    let second = client
        .infer(node_id, infer_request("second", 4))
        .await
        .expect_err("second concurrent request must be rejected");
    match second {
        NetError::Remote(error) => {
            assert_eq!(error.code, RemoteErrorCode::Overloaded);
            assert!(error.message.contains("in-flight"));
        }
        other => panic!("expected overloaded remote error, got {other:?}"),
    }

    release.notify_one();
    let first = first
        .await
        .expect("first task")
        .expect("first request succeeds after release");
    assert!(!first.output.is_empty());

    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct DelayedService {
    inner: Arc<Worker>,
    delay_ms: Arc<AtomicU64>,
}

#[async_trait]
impl NodeService for DelayedService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        let delay = self.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
        self.inner.handle_infer(request).await
    }
}

#[tokio::test]
async fn server_timeout_returns_generation_failed_and_stays_healthy() {
    let worker = mock_worker(93, device(4_096, 1_024));
    let delay_ms = Arc::new(AtomicU64::new(500));
    let mut config = offline_server_config();
    config.request_timeout = Duration::from_millis(100);
    config.max_in_flight_requests = 2;
    let node = start_service_node(
        93,
        device(4_096, 1_024),
        Arc::new(DelayedService {
            inner: worker,
            delay_ms: Arc::clone(&delay_ms),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = client_with(94, vec![node.addr()], offline_client_config()).await;

    let error = client
        .infer(node_id, infer_request("slow", 4))
        .await
        .expect_err("slow request must time out server-side");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert!(remote.message.contains("timed out"));
        }
        other => panic!("expected generation_failed timeout, got {other:?}"),
    }

    delay_ms.store(0, Ordering::Relaxed);
    let response = client
        .infer(node_id, infer_request("fast", 4))
        .await
        .expect("server remains healthy after timeout");
    assert!(!response.output.is_empty());
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn client_timeout_bounds_slow_server() {
    let worker = mock_worker(95, device(4_096, 1_024));
    let delay_ms = Arc::new(AtomicU64::new(500));
    let mut server_config = offline_server_config();
    server_config.request_timeout = Duration::from_secs(5);
    let node = start_service_node(
        95,
        device(4_096, 1_024),
        Arc::new(DelayedService {
            inner: worker,
            delay_ms,
        }),
        server_config,
    )
    .await;
    let node_id = node.node_id();
    let mut client_config = offline_client_config();
    client_config.infer_timeout = Duration::from_millis(100);
    let client = client_with(96, vec![node.addr()], client_config).await;

    let error = client
        .infer(node_id, infer_request("slow", 4))
        .await
        .expect_err("client timeout must fire");
    match error {
        NetError::Transport(message) => assert!(message.contains("timed out"), "{message}"),
        other => panic!("expected transport timeout, got {other:?}"),
    }
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn malformed_streams_do_not_kill_server() {
    let (node, _worker) = start_worker_node(101, device(4_096, 1_024)).await;
    let node_id = node.node_id();

    // 1. Truncated frame on a raw QUIC stream.
    let raw = raw_endpoint(102, Vec::new()).await;
    let conn = raw
        .connect(node.addr(), ALPN_INFERENCE)
        .await
        .expect("raw connect 1");
    let (mut send, _recv) = conn.open_bi().await.expect("open bi 1");
    send.write_all(&[0, 0, 0, 10, 0, 2])
        .await
        .expect("write partial frame");
    let _ = send.finish();
    conn.close(0u32.into(), b"done");

    // 2. Valid wire frame but wrong body kind (StreamChunk instead of Request).
    let conn = raw
        .connect(node.addr(), ALPN_INFERENCE)
        .await
        .expect("raw connect 2");
    let (mut send, mut recv) = conn.open_bi().await.expect("open bi 2");
    let wrong = WireFrame::new(WireBody::StreamChunk(StreamChunk {
        request_id: RequestId::new_random(),
        delta: "x".to_owned(),
    }));
    write_frame(&mut send, &wrong)
        .await
        .expect("write wrong frame");
    let _ = send.finish();
    let reply = tokio::time::timeout(Duration::from_secs(2), read_frame(&mut recv))
        .await
        .expect("reply timeout");
    match reply {
        Ok(Some(frame)) => match frame.body {
            WireBody::Error(remote) => {
                assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
            }
            other => panic!("expected invalid-request error, got {other:?}"),
        },
        other => panic!("unexpected reply: {other:?}"),
    }
    conn.close(0u32.into(), b"done");
    raw.close().await;

    // Server is still healthy.
    let client = client_with(103, vec![node.addr()], offline_client_config()).await;
    let response = client
        .infer(node_id, infer_request("still alive", 4))
        .await
        .expect("server handles request after malformed streams");
    assert!(!response.output.is_empty());
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn directory_overall_timeout_bounds_unreachable_only_peers() {
    let blackhole = std::net::UdpSocket::bind("127.0.0.1:0").expect("blackhole udp socket");
    let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
    let target = EndpointAddr::new(secret(88).public()).with_ip_addr(blackhole_addr);
    let mut config = offline_client_config();
    config.connect_timeout = Duration::from_secs(5);
    config.manifest_timeout = Duration::from_secs(5);
    config.directory_timeout = Duration::from_millis(300);
    let client = client_with(89, vec![target], config).await;

    let started = std::time::Instant::now();
    let error = client
        .manifests()
        .await
        .expect_err("unreachable bootstrap must time out");
    let elapsed = started.elapsed();
    match error {
        NetError::Transport(message) => assert!(message.contains("timed out"), "{message}"),
        other => panic!("expected transport timeout, got {other:?}"),
    }
    assert!(
        elapsed < Duration::from_secs(2),
        "directory_timeout should bound the query, took {elapsed:?}"
    );
    client.close().await;
    drop(blackhole);
}

#[tokio::test]
async fn delayed_healthy_bootstrap_survives_straggler_grace() {
    let now = unix_ms_now().expect("clock");
    let fast_manifest = signed_manifest(91, now);
    let slow_manifest = signed_manifest(92, now);
    let fast_for_server = fast_manifest.clone();
    let fast_server = start_raw_directory_server(91, move || {
        DirectoryMessage::ManifestResponse(vec![fast_for_server.clone()])
    })
    .await;
    let slow_for_server = slow_manifest.clone();
    let slow_server =
        start_delayed_raw_directory_server(92, Duration::from_millis(600), move || {
            DirectoryMessage::ManifestResponse(vec![slow_for_server.clone()])
        })
        .await;

    let client = client_with(
        93,
        vec![fast_server.addr.clone(), slow_server.addr.clone()],
        offline_client_config(),
    )
    .await;
    let started = std::time::Instant::now();
    let manifests = client
        .manifests()
        .await
        .expect("fast first response must not cut off delayed healthy peer");
    let elapsed = started.elapsed();
    let ids: Vec<NodeId> = manifests
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert_eq!(ids.len(), 2, "both manifests expected");
    assert!(ids.contains(&Identity::from_seed([91u8; 32]).node_id()));
    assert!(ids.contains(&Identity::from_seed([92u8; 32]).node_id()));
    assert!(
        elapsed >= Duration::from_millis(500),
        "delayed peer should have been awaited, took {elapsed:?}"
    );
    assert!(elapsed < Duration::from_secs(3));
    client.close().await;
    fast_server.shutdown().await;
    slow_server.shutdown().await;
}

struct RawWrongRequestIdHandler {
    worker: Arc<Worker>,
}

impl std::fmt::Debug for RawWrongRequestIdHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawWrongRequestIdHandler")
    }
}

impl ProtocolHandler for RawWrongRequestIdHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let Ok(Some(frame)) = read_frame(&mut recv).await else {
            return Ok(());
        };
        let WireBody::Request(request) = frame.body else {
            return Ok(());
        };
        let mut response = self
            .worker
            .handle_infer(request)
            .await
            .expect("worker inference");
        response.request_id = RequestId::new_random();
        let frame = WireFrame::new(WireBody::Response(Box::new(response)));
        if write_frame(&mut send, &frame).await.is_ok() {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

#[tokio::test]
async fn response_with_wrong_request_id_is_rejected() {
    let worker = mock_worker(104, device(4_096, 1_024));
    let endpoint = Endpoint::builder(presets::Minimal)
        .secret_key(secret(104))
        .alpns(vec![ALPN_INFERENCE.to_vec()])
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(
            "127.0.0.1:0"
                .parse::<std::net::SocketAddr>()
                .expect("loopback bind addr"),
        )
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind wrong-id server");
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE,
            RawWrongRequestIdHandler {
                worker: worker.clone(),
            },
        )
        .spawn();
    let node_id = NodeId::new(*addr.id.as_bytes());
    let client = client_with(105, vec![addr], offline_client_config()).await;
    let error = client
        .infer(node_id, infer_request("hi", 4))
        .await
        .expect_err("mismatched request id must be rejected");
    match error {
        NetError::Transport(message) => {
            assert!(message.contains("request id mismatch"), "{message}");
        }
        other => panic!("expected transport error, got {other:?}"),
    }
    client.close().await;
    router.shutdown().await.expect("shutdown wrong-id router");
}

fn collect_channel(capacity: usize) -> (DeltaSender, tokio::task::JoinHandle<Vec<String>>) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(capacity);
    let handle = tokio::spawn(async move {
        let mut deltas = Vec::new();
        while let Some(delta) = rx.recv().await {
            assert!(!delta.is_empty());
            deltas.push(delta);
        }
        deltas
    });
    (tx, handle)
}

#[tokio::test]
async fn streaming_chat_over_quic_forwards_deltas_verifies_receipt_and_settles() {
    let (node, worker) = start_worker_node(110, device(4_096, 1_024)).await;
    let worker_id = node.node_id();
    let client = Arc::new(client_with(111, vec![node.addr()], offline_client_config()).await);
    let coordinator = coordinator_for(&client, 112, 100_000);
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let outcome = coordinator
        .chat_stream(chat_request(24), tx)
        .await
        .expect("streaming chat");
    let deltas = collect.await.expect("collect deltas");
    assert!(deltas.len() > 1, "expected token deltas, got {deltas:?}");
    assert_eq!(deltas.concat(), outcome.output);
    assert_eq!(outcome.node, worker_id);
    assert_eq!(outcome.completion_tokens, 24);
    assert_eq!(outcome.cost, 288);
    assert_eq!(outcome.receipt.signer, worker_id);
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        288
    );
    assert_eq!(
        coordinator
            .balance(Identity::from_seed([112u8; 32]).node_id())
            .expect("client balance")
            .available(),
        100_000 - 288
    );

    // Non-streaming inference still works on the same node and server.
    let response = client
        .infer(worker_id, infer_request("hi", 4))
        .await
        .expect("non-stream infer");
    assert!(!response.output.is_empty());
    assert_eq!(response.receipt.signer, worker_id);

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
    drop(worker);
}

struct BigEngine;

#[async_trait]
impl Engine for BigEngine {
    fn engine_digest(&self) -> [u8; 32] {
        [0xAB; 32]
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![mock_model()]
    }

    async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
        Ok(Generation {
            text: format!("{}tail", "é".repeat(40_000)),
            prompt_tokens: 1,
            completion_tokens: 1,
        })
    }
}

#[tokio::test]
async fn streaming_large_fallback_output_is_split_into_legal_chunks() {
    let seed = 113u8;
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let engine: Arc<dyn Engine> = Arc::new(BigEngine);
    let worker = Arc::new(Worker::new(
        Arc::clone(&identity),
        engine,
        device(4_096, 1_024),
    ));
    let service: Arc<dyn NodeService> = worker.clone();
    let node = IrohNode::start(
        secret(seed),
        offline_server_config(),
        service,
        worker.clone(),
    )
    .await
    .expect("start big-output node");
    let worker_id = node.node_id();
    let client = Arc::new(client_with(114, vec![node.addr()], offline_client_config()).await);
    let coordinator = coordinator_for(&client, 115, 100_000);
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let outcome = coordinator
        .chat_stream(chat_request(4), tx)
        .await
        .expect("large streaming chat");
    let deltas = collect.await.expect("collect deltas");
    assert!(outcome.output.len() > MAX_CHUNK_BYTES);
    assert!(deltas.len() >= 2, "80 KiB output must span multiple chunks");
    assert!(
        deltas
            .iter()
            .all(|delta| !delta.is_empty() && delta.len() <= MAX_CHUNK_BYTES)
    );
    assert_eq!(deltas.concat(), outcome.output);
    assert_eq!(outcome.cost, 12);
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        12
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn streaming_tampered_output_is_rejected_without_settlement() {
    let worker = mock_worker(116, device(4_096, 1_024));
    let node = start_service_node(
        116,
        device(4_096, 1_024),
        Arc::new(TamperingService {
            inner: worker.clone(),
        }),
        offline_server_config(),
    )
    .await;
    let worker_id = node.node_id();
    let client = Arc::new(client_with(117, vec![node.addr()], offline_client_config()).await);
    let coordinator = coordinator_for(&client, 118, 100_000);
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let error = coordinator
        .chat_stream(chat_request(8), tx)
        .await
        .expect_err("tampered stream must be rejected");
    let deltas = collect.await.expect("collect deltas");
    assert!(!deltas.is_empty());
    assert!(deltas.concat().ends_with(" tampered"));
    assert!(matches!(
        error,
        tensornet_node::NodeError::ReceiptMismatch("output digest mismatch")
    ));
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        0
    );
    assert_eq!(
        coordinator
            .balance(Identity::from_seed([118u8; 32]).node_id())
            .expect("client balance")
            .available(),
        100_000
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[derive(Clone, Copy)]
enum RawStreamBehavior {
    WrongChunkRequestId,
    OutputMismatch,
    CleanEof,
    UnexpectedRequestFrame,
    EmptyChunk,
    TooMuchOutput,
}

struct RawStreamHandler {
    worker: Arc<Worker>,
    behavior: RawStreamBehavior,
}

impl std::fmt::Debug for RawStreamHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawStreamHandler")
    }
}

impl ProtocolHandler for RawStreamHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let Ok(Some(frame)) = read_frame(&mut recv).await else {
            return Ok(());
        };
        let WireBody::Request(request) = frame.body else {
            return Ok(());
        };
        let request_id = request.request_id.clone();
        match self.behavior {
            RawStreamBehavior::WrongChunkRequestId => {
                let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                    request_id: RequestId::new_random(),
                    delta: "x".to_owned(),
                }));
                let _ = write_frame(&mut send, &chunk).await;
            }
            RawStreamBehavior::OutputMismatch => {
                let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                    request_id: request_id.clone(),
                    delta: "hello".to_owned(),
                }));
                if write_frame(&mut send, &chunk).await.is_ok() {
                    let mut response = self.worker.handle_infer(request).await.expect("worker");
                    response.output = "different".to_owned();
                    let frame = WireFrame::new(WireBody::Response(Box::new(response)));
                    let _ = write_frame(&mut send, &frame).await;
                }
            }
            RawStreamBehavior::CleanEof => {}
            RawStreamBehavior::UnexpectedRequestFrame => {
                let frame = WireFrame::new(WireBody::Request(request));
                let _ = write_frame(&mut send, &frame).await;
            }
            RawStreamBehavior::EmptyChunk => {
                let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                    request_id: request_id.clone(),
                    delta: String::new(),
                }));
                let _ = write_frame(&mut send, &chunk).await;
            }
            RawStreamBehavior::TooMuchOutput => {
                let piece = "x".repeat(MAX_CHUNK_BYTES);
                for _ in 0..64 {
                    let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: request_id.clone(),
                        delta: piece.clone(),
                    }));
                    if write_frame(&mut send, &chunk).await.is_err() {
                        break;
                    }
                }
            }
        }
        let _ = send.finish();
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

async fn start_raw_stream_server(seed: u8, behavior: RawStreamBehavior) -> (Router, EndpointAddr) {
    let endpoint = raw_endpoint(seed, vec![ALPN_INFERENCE_STREAM.to_vec()]).await;
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE_STREAM,
            RawStreamHandler {
                worker: mock_worker(seed, device(4_096, 1_024)),
                behavior,
            },
        )
        .spawn();
    (router, addr)
}

#[tokio::test]
async fn streaming_client_rejects_protocol_violations_and_eof() {
    let cases = [
        (
            RawStreamBehavior::WrongChunkRequestId,
            "stream chunk request id mismatch",
        ),
        (
            RawStreamBehavior::OutputMismatch,
            "streamed chunks do not match final output",
        ),
        (
            RawStreamBehavior::CleanEof,
            "connection closed before streamed inference completed",
        ),
        (
            RawStreamBehavior::UnexpectedRequestFrame,
            "unexpected frame in streaming inference response",
        ),
        (RawStreamBehavior::EmptyChunk, "empty stream chunk delta"),
        (RawStreamBehavior::TooMuchOutput, "streamed output exceeds"),
    ];
    for (index, (behavior, expected)) in cases.into_iter().enumerate() {
        let server_seed = 120 + u8::try_from(index).expect("index");
        let client_seed = 130 + u8::try_from(index).expect("index");
        let (router, addr) = start_raw_stream_server(server_seed, behavior).await;
        let node_id = NodeId::new(*addr.id.as_bytes());
        let client = client_with(client_seed, vec![addr], offline_client_config()).await;
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let drain = tokio::spawn(async move { while rx.recv().await.is_some() {} });
        let error = client
            .infer_stream(node_id, infer_request("hi", 4), tx)
            .await
            .expect_err(expected);
        match error {
            NetError::Transport(message) => {
                assert!(
                    message.contains(expected),
                    "case {index}: expected {expected:?} in {message:?}"
                );
            }
            other => panic!("case {index}: expected transport error, got {other:?}"),
        }
        drain.await.expect("drain deltas");
        client.close().await;
        router.shutdown().await.expect("shutdown raw stream server");
    }
}

#[tokio::test]
async fn streaming_server_rejects_wrong_frame_kind_and_malformed_streams() {
    let (node, _worker) = start_worker_node(136, device(4_096, 1_024)).await;
    let node_addr = node.addr();
    let client = client_with(137, vec![node_addr.clone()], offline_client_config()).await;

    // Wrong frame kind: a valid Error frame instead of a Request.
    let connection = client
        .endpoint()
        .connect(node_addr.clone(), ALPN_INFERENCE_STREAM)
        .await
        .expect("connect raw stream");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    let wrong = WireFrame::new(WireBody::Error(RemoteError::new(
        None,
        RemoteErrorCode::Internal,
        "wrong kind",
    )));
    write_frame(&mut send, &wrong)
        .await
        .expect("write wrong frame");
    let _ = send.finish();
    let reply = tokio::time::timeout(Duration::from_secs(2), read_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("terminal frame");
    match reply.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
            assert_eq!(remote.message, "expected an inference request frame");
        }
        other => panic!("expected invalid request error, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");

    // Truncated frame on the streaming ALPN must close that connection only.
    let raw = raw_endpoint(138, Vec::new()).await;
    let conn = raw
        .connect(node_addr.clone(), ALPN_INFERENCE_STREAM)
        .await
        .expect("raw streaming connect");
    let (mut send, _recv) = conn.open_bi().await.expect("open bi");
    send.write_all(&[0, 0, 0, 10, 0, 2]).await.expect("partial");
    let _ = send.finish();
    conn.close(0u32.into(), b"done");
    raw.close().await;

    // Server remains healthy for streaming clients.
    let node_id = node.node_id();
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let response = client
        .infer_stream(node_id, infer_request("alive", 4), tx)
        .await
        .expect("stream after malformed clients");
    let deltas = collect.await.expect("collect");
    assert_eq!(deltas.concat(), response.output);

    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct SlowCancelService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    stopped: Arc<Notify>,
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[async_trait]
impl NodeService for SlowCancelService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let cancel = request
            .messages
            .iter()
            .any(|message| message.content == "cancel");
        if !cancel {
            return self.inner.handle_infer_stream(request, deltas).await;
        }
        let _stopped_on_drop = NotifyOnDrop(Arc::clone(&self.stopped));
        self.entered.notify_one();
        for index in 0..1000u32 {
            if deltas.send(format!("tok{index} ")).await.is_err() {
                return Err(NetError::Handler("stream cancelled".to_owned()));
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.inner.handle_infer_stream(request, deltas).await
    }
}

#[tokio::test]
async fn streaming_client_cancel_stops_server_service_and_releases_permit() {
    let worker = mock_worker(139, device(4_096, 1_024));
    let entered = Arc::new(Notify::new());
    let stopped = Arc::new(Notify::new());
    let mut config = offline_server_config();
    config.max_in_flight_requests = 1;
    let node = start_service_node(
        139,
        device(4_096, 1_024),
        Arc::new(SlowCancelService {
            inner: worker,
            entered: Arc::clone(&entered),
            stopped: Arc::clone(&stopped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(140, vec![node.addr()], offline_client_config()).await);

    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(2);
    let cancel_client = Arc::clone(&client);
    let task = tokio::spawn(async move {
        cancel_client
            .infer_stream(node_id, infer_request("cancel", 4), tx)
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("service entered");
    let first = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("delta timeout")
        .expect("first delta");
    assert!(!first.is_empty());
    drop(rx);
    let error = task
        .await
        .expect("join")
        .expect_err("cancelled stream must fail");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("stream consumer disconnected")),
        "got {error:?}"
    );
    tokio::time::timeout(Duration::from_secs(2), stopped.notified())
        .await
        .expect("server service observed cancellation");

    // Permit released and server healthy: a normal streaming request works.
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let response = client
        .infer_stream(node_id, infer_request("hi", 4), tx)
        .await
        .expect("healthy after cancel");
    let deltas = collect.await.expect("collect");
    assert_eq!(deltas.concat(), response.output);

    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn streaming_overload_returns_remote_error_with_no_chunks_and_releases_permit() {
    let worker = mock_worker(141, device(4_096, 1_024));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = offline_server_config();
    config.max_in_flight_requests = 1;
    config.max_in_flight_per_peer = 2;
    let node = start_service_node(
        141,
        device(4_096, 1_024),
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(142, vec![node.addr()], offline_client_config()).await);

    let first_client = Arc::clone(&client);
    let (first_tx, first_collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let first = tokio::spawn(async move {
        first_client
            .infer_stream(node_id, infer_request("first", 4), first_tx)
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("first request reached service");

    let (second_tx, mut second_rx) = tokio::sync::mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let second = client
        .infer_stream(node_id, infer_request("second", 4), second_tx)
        .await
        .expect_err("second concurrent stream must be rejected");
    assert!(
        second_rx.try_recv().is_err(),
        "overload response must not emit chunks"
    );
    match second {
        NetError::Remote(error) => {
            assert_eq!(error.code, RemoteErrorCode::Overloaded);
            assert!(error.message.contains("in-flight"));
        }
        other => panic!("expected overloaded remote error, got {other:?}"),
    }

    release.notify_one();
    let first = first
        .await
        .expect("join")
        .expect("first streaming request succeeds after release");
    let deltas = first_collect.await.expect("collect first");
    assert_eq!(deltas.concat(), first.output);
    assert!(!first.output.is_empty());

    // Permit was released: another request succeeds.
    let third_client = Arc::clone(&client);
    let (third_tx, third_collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let third = tokio::spawn(async move {
        third_client
            .infer_stream(node_id, infer_request("third", 4), third_tx)
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), entered.notified())
        .await
        .expect("third request reached service");
    release.notify_one();
    let third = third.await.expect("join").expect("third stream succeeds");
    let third_deltas = third_collect.await.expect("collect third");
    assert_eq!(third_deltas.concat(), third.output);

    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn streaming_server_timeout_returns_generation_failed_and_stays_healthy() {
    let worker = mock_worker(143, device(4_096, 1_024));
    let delay_ms = Arc::new(AtomicU64::new(500));
    let mut config = offline_server_config();
    config.request_timeout = Duration::from_millis(100);
    config.max_in_flight_requests = 2;
    let node = start_service_node(
        143,
        device(4_096, 1_024),
        Arc::new(DelayedService {
            inner: worker,
            delay_ms: Arc::clone(&delay_ms),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = client_with(144, vec![node.addr()], offline_client_config()).await;

    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let error = client
        .infer_stream(node_id, infer_request("slow", 4), tx)
        .await
        .expect_err("slow stream must time out server-side");
    assert!(rx.try_recv().is_err(), "timeout must not emit chunks");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert!(remote.message.contains("timed out"));
        }
        other => panic!("expected generation_failed timeout, got {other:?}"),
    }

    delay_ms.store(0, Ordering::Relaxed);
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let response = client
        .infer_stream(node_id, infer_request("fast", 4), tx)
        .await
        .expect("server remains healthy after timeout");
    let deltas = collect.await.expect("collect");
    assert_eq!(deltas.concat(), response.output);
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct OldInferHandler {
    worker: Arc<Worker>,
}

impl std::fmt::Debug for OldInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OldInferHandler")
    }
}

impl ProtocolHandler for OldInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let Ok(Some(frame)) = read_frame(&mut recv).await else {
            return Ok(());
        };
        let WireBody::Request(request) = frame.body else {
            return Ok(());
        };
        if let Ok(response) = self.worker.handle_infer(request).await {
            let frame = WireFrame::new(WireBody::Response(Box::new(response)));
            if write_frame(&mut send, &frame).await.is_ok() {
                let _ = send.finish();
            }
        }
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

#[tokio::test]
async fn old_peer_without_streaming_alpn_fails_stream_and_keeps_non_stream() {
    let worker = mock_worker(145, device(4_096, 1_024));
    let endpoint = Endpoint::builder(presets::Minimal)
        .secret_key(secret(145))
        .alpns(vec![ALPN_INFERENCE.to_vec()])
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(
            "127.0.0.1:0"
                .parse::<std::net::SocketAddr>()
                .expect("loopback bind addr"),
        )
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind old-style server");
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE,
            OldInferHandler {
                worker: worker.clone(),
            },
        )
        .spawn();
    let node_id = NodeId::new(*addr.id.as_bytes());
    let mut config = offline_client_config();
    config.connect_timeout = Duration::from_secs(2);
    let client = client_with(146, vec![addr], config).await;

    let (tx, _rx) = tokio::sync::mpsc::channel::<String>(8);
    let error = client
        .infer_stream(node_id, infer_request("hi", 4), tx)
        .await
        .expect_err("old peer lacks the streaming ALPN");
    assert!(
        matches!(error, NetError::Transport(_)),
        "expected transport failure, got {error:?}"
    );

    // Non-streaming inference keeps working with M4-B style peers.
    let response = client
        .infer(node_id, infer_request("hi", 4))
        .await
        .expect("non-stream inference still works");
    assert!(!response.output.is_empty());
    assert_eq!(response.receipt.signer, node_id);

    client.close().await;
    router.shutdown().await.expect("shutdown old-style server");
}

#[tokio::test]
async fn new_node_still_serves_legacy_v1_directory_requests() {
    let (node, _worker) = start_worker_node(150, device(4_096, 1_024)).await;
    let raw = raw_endpoint(151, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_DIRECTORY)
        .await
        .expect("connect v1 directory");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_directory_frame(&mut send, &DirectoryMessage::ManifestRequest)
        .await
        .expect("write manifest request");
    let _ = send.finish();
    let reply = tokio::time::timeout(Duration::from_secs(2), read_directory_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("frame");
    match reply {
        DirectoryMessage::ManifestResponse(manifests) => {
            let own = manifests
                .iter()
                .find(|manifest| manifest.manifest.node_id == node.node_id())
                .expect("own manifest in v1 response");
            own.verify_at(unix_ms_now().expect("clock"))
                .expect("own manifest verifies");
        }
        other => panic!("expected manifest response, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn directory_v2_sync_gossips_manifests_transitively() {
    let (node_a, _worker_a) = start_worker_node(152, device(4_096, 1_024)).await;
    let (node_b, _worker_b) = start_worker_node(153, device(4_096, 1_024)).await;
    let id_a = node_a.node_id();
    let id_b = node_b.node_id();

    let client1 = client_with(
        154,
        vec![node_a.addr(), node_b.addr()],
        offline_client_config(),
    )
    .await;
    let first = client1.manifests().await.expect("first sync");
    assert_eq!(first.len(), 2);
    // A second query offers client1's cache to both servers, seeding A with B.
    let second = client1.manifests().await.expect("second sync offers cache");
    assert_eq!(second.len(), 2);
    assert!(second.iter().any(|m| m.manifest.node_id == id_a));
    assert!(second.iter().any(|m| m.manifest.node_id == id_b));

    // A fresh client bootstrapping only A discovers B's signed manifest via
    // A's gossip cache.
    let client2 = client_with(155, vec![node_a.addr()], offline_client_config()).await;
    let gossiped = client2.manifests().await.expect("gossip from A");
    let ids: Vec<NodeId> = gossiped
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert_eq!(ids.len(), 2, "expected A and B from one bootstrap: {ids:?}");
    assert!(ids.contains(&id_a));
    assert!(ids.contains(&id_b));
    let now = unix_ms_now().expect("clock");
    for manifest in &gossiped {
        manifest.verify_at(now).expect("gossiped manifest verifies");
    }

    client1.close().await;
    client2.close().await;
    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn revocation_propagates_and_running_self_revoked_node_fails_closed() {
    let (node_a, _worker_a) = start_worker_node(156, device(4_096, 1_024)).await;
    let id_a = node_a.node_id();
    let addr_a = node_a.addr();
    let now = unix_ms_now().expect("clock");
    let identity_a = Identity::from_seed([156u8; 32]);
    let revocation = SignedRevocation::sign(
        &identity_a,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: id_a,
            issued_unix_ms: now,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("sign revocation");

    // A client seeded with the revocation offers it to A during sync; A
    // observes its own revocation and answers with its revocation only.
    let client1 = client_with(157, vec![addr_a.clone()], offline_client_config()).await;
    client1
        .add_revocation(revocation.clone())
        .expect("seed revocation");
    let view1 = client1
        .directory_view()
        .await
        .expect("sync revocation to A");
    assert!(view1.manifests.is_empty());
    assert_eq!(view1.revocations, vec![revocation.clone()]);

    // A fresh client learns the revocation from the revoked node itself and
    // refuses to route inference to it.
    let client2 = client_with(158, vec![addr_a.clone()], offline_client_config()).await;
    let view2 = client2
        .directory_view()
        .await
        .expect("revoked node serves own revocation");
    assert!(view2.manifests.is_empty());
    assert!(
        view2
            .revocations
            .iter()
            .any(|r| r.revocation.node_id == id_a && r.verify_at(now).is_ok())
    );
    let error = client2
        .infer(id_a, infer_request("hi", 4))
        .await
        .expect_err("known-revoked target must be refused");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("revoked")),
        "got {error:?}"
    );

    // Even a client that never synced the directory is rejected server-side.
    let client3 = client_with(159, vec![addr_a.clone()], offline_client_config()).await;
    match client3.infer(id_a, infer_request("hi", 4)).await {
        Err(NetError::Remote(remote)) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(remote.message.contains("revoked"), "{}", remote.message);
        }
        other => panic!("expected revoked HandlerFailed error, got {other:?}"),
    }
    // Streaming inference is rejected before any deltas are emitted.
    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    match client3.infer_stream(id_a, infer_request("hi", 4), tx).await {
        Err(NetError::Remote(remote)) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(remote.message.contains("revoked"), "{}", remote.message);
        }
        other => panic!("expected revoked streaming HandlerFailed error, got {other:?}"),
    }
    assert!(
        collect.await.expect("collect stream").is_empty(),
        "revoked node must not emit deltas"
    );

    // Legacy v1 directory requests also fail closed for a revoked node.
    let raw = raw_endpoint(160, Vec::new()).await;
    let connection = raw
        .connect(addr_a.clone(), ALPN_DIRECTORY)
        .await
        .expect("connect v1 directory");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_directory_frame(&mut send, &DirectoryMessage::ManifestRequest)
        .await
        .expect("write manifest request");
    let _ = send.finish();
    match tokio::time::timeout(Duration::from_secs(2), read_directory_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("frame")
    {
        DirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Internal);
            assert!(remote.message.contains("revoked"), "{}", remote.message);
        }
        other => panic!("expected revoked error, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;

    client1.close().await;
    client2.close().await;
    client3.close().await;
    node_a.shutdown().await.expect("shutdown a");
}

#[tokio::test]
async fn startup_rejects_bad_or_self_revocations_and_accepts_other_revocations() {
    let now = unix_ms_now().expect("clock");

    // Own identity revoked in the initial list -> Revocation error.
    let own_worker = mock_worker(161, device(4_096, 1_024));
    let own_identity = Identity::from_seed([161u8; 32]);
    let self_revocation = SignedRevocation::sign(
        &own_identity,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: own_identity.node_id(),
            issued_unix_ms: now,
            reason: RevocationReason::Retired,
        },
    )
    .expect("sign self revocation");
    let result = IrohNode::start_with_revocations(
        secret(161),
        offline_server_config(),
        own_worker.clone(),
        own_worker,
        vec![self_revocation],
    )
    .await;
    match result {
        Err(IrohError::Revocation(message)) => {
            assert!(message.contains("own identity is revoked"), "{message}");
        }
        Err(other) => panic!("expected Revocation error, got {other:?}"),
        Ok(node) => {
            node.shutdown().await.expect("shutdown");
            panic!("own revocation must fail startup");
        }
    }

    // Tampered revocation -> Revocation error.
    let mut tampered = signed_revocation(162, now);
    tampered.revocation.reason = RevocationReason::Compromised;
    let worker_162 = mock_worker(162, device(4_096, 1_024));
    let result = IrohNode::start_with_revocations(
        secret(162),
        offline_server_config(),
        worker_162.clone(),
        worker_162,
        vec![tampered],
    )
    .await;
    assert!(
        matches!(result, Err(IrohError::Revocation(_))),
        "tampered revocation must be rejected"
    );

    // Future-dated revocation -> Revocation error.
    let future = signed_revocation(
        163,
        now + tensornet_net::MAX_REVOCATION_CLOCK_SKEW_MS + 5_000,
    );
    let worker_163 = mock_worker(163, device(4_096, 1_024));
    let result = IrohNode::start_with_revocations(
        secret(163),
        offline_server_config(),
        worker_163.clone(),
        worker_163,
        vec![future],
    )
    .await;
    assert!(
        matches!(result, Err(IrohError::Revocation(_))),
        "future revocation must be rejected"
    );

    // More than 64 distinct initial revocations -> Revocation error.
    let too_many: Vec<SignedRevocation> =
        (0..=u8::try_from(tensornet_net::MAX_DIRECTORY_REVOCATIONS).expect("cap fits in u8"))
            .map(|index| signed_revocation(100 + index, now))
            .collect();
    assert_eq!(too_many.len(), tensornet_net::MAX_DIRECTORY_REVOCATIONS + 1);
    let worker_190 = mock_worker(190, device(4_096, 1_024));
    let result = IrohNode::start_with_revocations(
        secret(190),
        offline_server_config(),
        worker_190.clone(),
        worker_190,
        too_many,
    )
    .await;
    assert!(
        matches!(result, Err(IrohError::Revocation(_))),
        "over-capacity initial revocations must be rejected"
    );

    // A valid revocation for a different node is accepted, served, and
    // gossiped to clients.
    let other_revocation = signed_revocation(164, now);
    let worker_165 = mock_worker(165, device(4_096, 1_024));
    let node = IrohNode::start_with_revocations(
        secret(165),
        offline_server_config(),
        worker_165.clone(),
        worker_165,
        vec![other_revocation.clone()],
    )
    .await
    .expect("valid other-node revocation accepted");
    let client = client_with(166, vec![node.addr()], offline_client_config()).await;
    let view = client.directory_view().await.expect("directory view");
    assert!(
        view.manifests
            .iter()
            .any(|m| m.manifest.node_id == node.node_id())
    );
    assert_eq!(view.revocations, vec![other_revocation]);
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct ShortLivedManifestSource {
    seed: u8,
    ttl_ms: u64,
    calls: AtomicUsize,
}

#[async_trait]
impl tensornet_net::ManifestSource for ShortLivedManifestSource {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        let identity = Identity::from_seed([self.seed; 32]);
        let now = unix_ms_now()?;
        // Only the startup-cached manifest is short-lived so the test can
        // deterministically create an expired cached own entry. Refreshes use
        // the normal default TTL, avoiding timing flakes on slow CI runners.
        let ttl_ms = if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            self.ttl_ms
        } else {
            DEFAULT_MANIFEST_TTL_MS
        };
        let manifest = SignedNodeManifest::sign(
            &identity,
            NodeManifest {
                schema: MANIFEST_SCHEMA_V1,
                node_id: identity.node_id(),
                device: device(4_096, 1_024),
                models: vec![mock_model()],
                engine_digest: [9u8; 32],
                issued_unix_ms: now,
                expires_unix_ms: now + ttl_ms,
            },
        )
        .map_err(NetError::InvalidManifest)?;
        Ok(vec![manifest])
    }
}

#[tokio::test]
async fn expired_own_manifest_survives_hostile_manifest_crowding_on_server() {
    let worker = mock_worker(230, device(4_096, 1_024));
    let service: Arc<dyn NodeService> = worker.clone();
    let manifests: Arc<dyn tensornet_net::ManifestSource> = Arc::new(ShortLivedManifestSource {
        seed: 230,
        ttl_ms: 400,
        calls: AtomicUsize::new(0),
    });
    let node = IrohNode::start(secret(230), offline_server_config(), service, manifests)
        .await
        .expect("start short-lived node");
    let node_id = node.node_id();
    let addr = node.addr();

    // Let the cached own manifest expire, then offer 64 fresh valid remote
    // manifests in one sync. Without a pinned own slot the pruning path would
    // evict the expired own manifest, the 64 offers would fill the cache, and
    // the refreshed own manifest from ManifestSource would be dropped.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let now = unix_ms_now().expect("clock");
    let offers: Vec<SignedNodeManifest> =
        (1..=64u8).map(|seed| signed_manifest(seed, now)).collect();
    let raw = raw_endpoint(231, Vec::new()).await;
    let connection = raw
        .connect(addr.clone(), ALPN_DIRECTORY_V2)
        .await
        .expect("connect v2 directory");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_directory_v2_frame(
        &mut send,
        &DirectoryMessageV2::SyncRequest(DirectoryView {
            manifests: offers,
            revocations: vec![],
        }),
    )
    .await
    .expect("write crowding sync request");
    let _ = send.finish();
    let response = tokio::time::timeout(Duration::from_secs(2), read_directory_v2_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("frame");
    match response {
        DirectoryMessageV2::SyncResponse(view) => {
            assert!(
                view.manifests
                    .iter()
                    .any(|manifest| manifest.manifest.node_id == node_id),
                "refreshed own manifest must survive a full remote manifest cache"
            );
            assert!(view.manifests.len() <= 64, "wire view stays capped");
            assert_eq!(
                view.manifests[0].manifest.node_id, node_id,
                "own manifest is packed first as the required record"
            );
        }
        other => panic!("expected sync response with own manifest, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;

    let client = client_with(232, vec![addr], offline_client_config()).await;
    let view = client
        .directory_view()
        .await
        .expect("server still serves its own manifest");
    assert!(
        view.manifests
            .iter()
            .any(|manifest| manifest.manifest.node_id == node_id)
    );
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn server_ignores_invalid_offered_records_in_v2_sync() {
    let now = unix_ms_now().expect("clock");
    let (node, _worker) = start_worker_node(181, device(4_096, 1_024)).await;
    let node_id = node.node_id();
    let addr = node.addr();

    // Hostile SyncRequest: tampered + future-dated revocations, expired and
    // tampered manifests, plus one valid third-party revocation.
    let valid_revocation = signed_revocation(182, now);
    let mut tampered_revocation = signed_revocation(183, now);
    tampered_revocation.signature[0] ^= 0xff;
    let future_revocation = signed_revocation(
        184,
        now + tensornet_net::MAX_REVOCATION_CLOCK_SKEW_MS + 5_000,
    );
    let expired_manifest = signed_manifest(185, now - DEFAULT_MANIFEST_TTL_MS - 5_000);
    let mut tampered_manifest = signed_manifest(186, now);
    tampered_manifest.signature[0] ^= 0xff;
    let offers = DirectoryView {
        manifests: vec![expired_manifest, tampered_manifest],
        revocations: vec![
            tampered_revocation,
            future_revocation,
            valid_revocation.clone(),
        ],
    };
    let raw = raw_endpoint(187, Vec::new()).await;
    let connection = raw
        .connect(addr.clone(), ALPN_DIRECTORY_V2)
        .await
        .expect("connect v2 directory");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_directory_v2_frame(&mut send, &DirectoryMessageV2::SyncRequest(offers))
        .await
        .expect("write sync request");
    let _ = send.finish();
    let response = tokio::time::timeout(Duration::from_secs(2), read_directory_v2_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("frame");
    match response {
        DirectoryMessageV2::SyncResponse(view) => {
            assert_eq!(
                view.manifests
                    .iter()
                    .map(|manifest| manifest.manifest.node_id)
                    .collect::<Vec<_>>(),
                vec![node_id],
                "expired and tampered offered manifests must be ignored"
            );
            assert_eq!(
                view.revocations,
                vec![valid_revocation],
                "invalid offered revocations are ignored and the valid one is retained"
            );
        }
        other => panic!("expected sync response, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;

    // Server stays healthy and did not cache the bad records.
    let client = client_with(188, vec![addr], offline_client_config()).await;
    let view = client.directory_view().await.expect("healthy directory");
    assert_eq!(view.manifests.len(), 1);
    assert_eq!(view.manifests[0].manifest.node_id, node_id);
    assert_eq!(view.revocations.len(), 1);
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn directory_v2_rollback_and_hostile_responses_are_handled() {
    let now = unix_ms_now().expect("clock");

    // Anti-rollback across queries: newer manifest first, older second.
    let newer = signed_manifest(167, now);
    let older = signed_manifest(167, now - 1_000);
    let counter = Arc::new(AtomicUsize::new(0));
    let newer_for_server = newer.clone();
    let older_for_server = older.clone();
    let rollback_server = start_raw_directory_v2_server(167, move || {
        let index = counter.fetch_add(1, Ordering::SeqCst);
        let manifest = if index == 0 {
            newer_for_server.clone()
        } else {
            older_for_server.clone()
        };
        DirectoryMessageV2::SyncResponse(DirectoryView {
            manifests: vec![manifest],
            revocations: vec![],
        })
    })
    .await;
    let client = client_with(
        168,
        vec![rollback_server.addr.clone()],
        offline_client_config(),
    )
    .await;
    let first = client.manifests().await.expect("newer manifest");
    assert_eq!(first.len(), 1);
    assert_eq!(first[0], newer);
    let second = client.manifests().await.expect("older response is stale");
    assert_eq!(second, vec![newer]);
    client.close().await;
    rollback_server.shutdown().await;

    // Missing responder own manifest/revocation is rejected.
    let missing = start_raw_directory_v2_server(169, || {
        DirectoryMessageV2::SyncResponse(DirectoryView::default())
    })
    .await;
    let client = client_with(170, vec![missing.addr.clone()], offline_client_config()).await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    missing.shutdown().await;

    // Wrong message kind is rejected.
    let own171 = signed_manifest(171, now);
    let own171_for_server = own171.clone();
    let wrong_kind = start_raw_directory_v2_server(171, move || {
        DirectoryMessageV2::SyncRequest(DirectoryView {
            manifests: vec![own171_for_server.clone()],
            revocations: vec![],
        })
    })
    .await;
    let client = client_with(172, vec![wrong_kind.addr.clone()], offline_client_config()).await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    wrong_kind.shutdown().await;

    // Remote error frame is rejected.
    let remote_error = start_raw_directory_v2_server(173, || {
        DirectoryMessageV2::Error(RemoteError::new(
            None,
            RemoteErrorCode::Internal,
            "directory down",
        ))
    })
    .await;
    let client = client_with(
        174,
        vec![remote_error.addr.clone()],
        offline_client_config(),
    )
    .await;
    assert!(matches!(
        client.manifests().await,
        Err(NetError::Transport(_))
    ));
    client.close().await;
    remote_error.shutdown().await;

    // Invalid extra revocation is ignored; a valid revocation blocks the
    // third node's manifest in the same response.
    let own175 = signed_manifest(175, now);
    let third_manifest = signed_manifest(176, now);
    let third_revocation = signed_revocation(176, now);
    let mut tampered_revocation = signed_revocation(177, now);
    tampered_revocation.signature[0] ^= 0xff;
    let own175_for_server = own175.clone();
    let third_manifest_for_server = third_manifest.clone();
    let third_revocation_for_server = third_revocation.clone();
    let invalid_revocation_server = start_raw_directory_v2_server(175, move || {
        DirectoryMessageV2::SyncResponse(DirectoryView {
            manifests: vec![own175_for_server.clone(), third_manifest_for_server.clone()],
            revocations: vec![
                third_revocation_for_server.clone(),
                tampered_revocation.clone(),
            ],
        })
    })
    .await;
    let client = client_with(
        178,
        vec![invalid_revocation_server.addr.clone()],
        offline_client_config(),
    )
    .await;
    let view = client.directory_view().await.expect("mixed response");
    assert_eq!(view.manifests, vec![own175]);
    assert_eq!(view.revocations, vec![third_revocation]);
    client.close().await;
    invalid_revocation_server.shutdown().await;
}

#[tokio::test]
async fn pinned_own_revocation_survives_full_remote_revocation_cache_on_server() {
    let (node_a, _worker_a) = start_worker_node(210, device(4_096, 1_024)).await;
    let id_a = node_a.node_id();
    let addr_a = node_a.addr();
    let now = unix_ms_now().expect("clock");

    // Fill the server's remote revocation cache to its 64-entry cap.
    let client_fill = client_with(211, vec![addr_a.clone()], offline_client_config()).await;
    for index in 0..64u8 {
        let identity = Identity::from_seed([
            index, 0xAA, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0,
        ]);
        let revocation = SignedRevocation::sign(
            &identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms: now,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign dummy revocation");
        client_fill
            .add_revocation(revocation)
            .expect("fill client revocation cache");
    }
    let _ = client_fill
        .directory_view()
        .await
        .expect("push revocations");
    // Wait until A's response reflects the populated cache (the same sync is
    // sufficient; a second query reads the merged cache).
    let _ = client_fill.directory_view().await.expect("confirm sync");

    // A second client offers A's own valid owner-signed revocation. A's pinned
    // identity slot must accept it despite the full remote revocation cache.
    let identity_a = Identity::from_seed([210u8; 32]);
    let own_revocation = SignedRevocation::sign(
        &identity_a,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: id_a,
            issued_unix_ms: now,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("sign own revocation");
    let client_revoke = client_with(212, vec![addr_a.clone()], offline_client_config()).await;
    client_revoke
        .add_revocation(own_revocation.clone())
        .expect("seed own revocation on client");
    let view = client_revoke
        .directory_view()
        .await
        .expect("offer own revocation to A");
    assert!(view.manifests.is_empty());
    assert!(view.revocations.iter().any(
        |revocation| revocation.revocation.node_id == id_a && revocation.verify_at(now).is_ok()
    ));

    // A fresh client sees A's own revocation (not its manifest), and A
    // rejects inference server-side as revoked.
    let client_fresh = client_with(213, vec![addr_a.clone()], offline_client_config()).await;
    let view = client_fresh
        .directory_view()
        .await
        .expect("revoked node serves own revocation");
    assert!(view.manifests.is_empty());
    assert!(
        view.revocations
            .iter()
            .any(|revocation| revocation.revocation.node_id == id_a)
    );
    let local_error = client_fresh
        .infer(id_a, infer_request("hi", 4))
        .await
        .expect_err("known-revoked target refused locally");
    assert!(
        matches!(local_error, NetError::Transport(ref message) if message.contains("revoked")),
        "got {local_error:?}"
    );
    // A client that never synced the directory is still rejected server-side.
    let client_unsynced = client_with(214, vec![addr_a.clone()], offline_client_config()).await;
    match client_unsynced.infer(id_a, infer_request("hi", 4)).await {
        Err(NetError::Remote(remote)) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(remote.message.contains("revoked"), "{}", remote.message);
        }
        other => panic!("expected revoked HandlerFailed error, got {other:?}"),
    }

    client_fill.close().await;
    client_revoke.close().await;
    client_fresh.close().await;
    client_unsynced.close().await;
    node_a.shutdown().await.expect("shutdown a");
}

#[tokio::test]
async fn client_add_revocation_validates_rejects_future_and_caps_cache() {
    let now = unix_ms_now().expect("clock");
    let client = client_with(180, Vec::new(), offline_client_config()).await;

    let mut tampered = signed_revocation(181, now);
    tampered.signature[0] ^= 0xff;
    assert!(matches!(
        client.add_revocation(tampered),
        Err(IrohError::Revocation(_))
    ));
    let future = signed_revocation(
        182,
        now + tensornet_net::MAX_REVOCATION_CLOCK_SKEW_MS + 5_000,
    );
    assert!(matches!(
        client.add_revocation(future),
        Err(IrohError::Revocation(_))
    ));

    let mut first_node = None;
    for index in 0..64u8 {
        let mut seed = [0u8; 32];
        seed[0] = index;
        let identity = Identity::from_seed(seed);
        if first_node.is_none() {
            first_node = Some(identity.node_id());
        }
        let revocation = SignedRevocation::sign(
            &identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms: now,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign revocation");
        client
            .add_revocation(revocation)
            .expect("capacity available");
    }
    let overflow = signed_revocation(190, now);
    assert!(matches!(
        client.add_revocation(overflow),
        Err(IrohError::Revocation(ref message)) if message.contains("full")
    ));

    // A known-revoked target is refused before any network dial.
    let target = first_node.expect("first node id");
    let error = client
        .infer(target, infer_request("hi", 4))
        .await
        .expect_err("revoked target refused");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("revoked")),
        "got {error:?}"
    );
    client.close().await;
}
