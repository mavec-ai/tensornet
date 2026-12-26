//! Integration tests for M4-E-1 abuse controls: connection caps, token buckets,
//! concurrency caps, cancellation/abort budgets, permit lifetimes and metrics.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use iroh::endpoint::{Connection, RecvStream, presets};
use iroh::{Endpoint, RelayMode};
use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile, RequestId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine};
use tensornet_iroh::directory::{DirectoryMessage, read_directory_frame, write_directory_frame};
use tensornet_iroh::{
    ALPN_DIRECTORY, ALPN_INFERENCE, ALPN_INFERENCE_STREAM, AbuseConfig, EndpointAddr,
    EndpointOptions, IrohClient, IrohClientConfig, IrohNode, IrohServerConfig, RateLimitConfig,
    SecretKey, ServerMetricsSnapshot, TokenBucketConfig,
};
use tensornet_net::{
    DeltaSender, Directory, InferRequest, InferResponse, ManifestSource, NetError, NodeService,
    NodeTransport, RemoteErrorCode, STREAM_CHANNEL_CAPACITY, SignedNodeManifest, WireBody,
    WireFrame, read_frame, write_frame,
};
use tensornet_node::Worker;
use tokio::sync::{Notify, mpsc, watch};

fn device() -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb: 4_096,
        reserve_mb: 1_024,
    }
}

fn secret(seed: u8) -> SecretKey {
    SecretKey::from_bytes(&[seed; 32])
}

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().expect("loopback")
}

fn endpoint_options_on(bind: SocketAddr) -> EndpointOptions {
    EndpointOptions {
        relay_mode: RelayMode::Disabled,
        bind_addr: Some(bind),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

fn client_config_on(bind: SocketAddr) -> IrohClientConfig {
    IrohClientConfig {
        endpoint: endpoint_options_on(bind),
        connect_timeout: Duration::from_secs(5),
        manifest_timeout: Duration::from_secs(8),
        infer_timeout: Duration::from_secs(15),
        straggler_grace: Duration::from_millis(1_500),
        directory_timeout: Duration::from_secs(15),
        pool: Default::default(),
    }
}

fn client_config() -> IrohClientConfig {
    client_config_on(loopback())
}

fn server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: endpoint_options_on(loopback()),
        io_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(5),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 8,
        max_in_flight_per_peer: 2,
        abuse: AbuseConfig::default(),
        max_concurrent_streams: 16,
        connection_idle_timeout: Duration::from_secs(30),
    }
}

fn token_bucket(burst: u32, refill_ms: u64) -> TokenBucketConfig {
    TokenBucketConfig {
        burst,
        refill_interval: Duration::from_millis(refill_ms),
    }
}

fn rate_limit(ip: TokenBucketConfig, key: TokenBucketConfig) -> RateLimitConfig {
    RateLimitConfig { ip, key }
}

fn high_rate() -> RateLimitConfig {
    rate_limit(token_bucket(64, 60_000), token_bucket(64, 60_000))
}

fn mock_worker(seed: u8) -> Arc<Worker> {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    Arc::new(Worker::new(identity, engine, device()))
}

async fn start_worker_node(seed: u8, config: IrohServerConfig) -> IrohNode {
    let worker = mock_worker(seed);
    IrohNode::start(secret(seed), config, worker.clone(), worker)
        .await
        .expect("start worker node")
}

async fn start_service_node(
    seed: u8,
    service: Arc<dyn NodeService>,
    config: IrohServerConfig,
) -> IrohNode {
    let manifests = mock_worker(seed);
    IrohNode::start(secret(seed), config, service, manifests)
        .await
        .expect("start service node")
}

async fn start_manifest_node(
    seed: u8,
    manifests: Arc<dyn ManifestSource>,
    config: IrohServerConfig,
) -> IrohNode {
    let worker = mock_worker(seed);
    let service: Arc<dyn NodeService> = worker;
    IrohNode::start(secret(seed), config, service, manifests)
        .await
        .expect("start manifest node")
}

async fn client_with(seed: u8, addr: EndpointAddr, config: IrohClientConfig) -> IrohClient {
    IrohClient::bind(secret(seed), config, vec![addr])
        .await
        .expect("bind client")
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

async fn wait_metrics(
    node: &IrohNode,
    label: &str,
    predicate: impl Fn(&ServerMetricsSnapshot) -> bool,
) -> ServerMetricsSnapshot {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let snapshot = node.metrics();
        if predicate(&snapshot) {
            return snapshot;
        }
        if tokio::time::Instant::now() >= deadline {
            panic!("timed out waiting for metrics ({label}): {snapshot:?}");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn raw_endpoint_bound(seed: u8, bind: SocketAddr) -> Endpoint {
    Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(Vec::new())
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(bind)
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind raw endpoint")
}

async fn raw_endpoint(seed: u8) -> Endpoint {
    raw_endpoint_bound(seed, loopback()).await
}

async fn raw_send_infer(
    seed: u8,
    addr: EndpointAddr,
    alpn: &[u8],
    request: InferRequest,
) -> (Endpoint, Connection, RecvStream) {
    let raw = raw_endpoint(seed).await;
    let connection = raw.connect(addr, alpn).await.expect("raw connect");
    let (mut send, recv) = connection.open_bi().await.expect("open bi");
    write_frame(&mut send, &WireFrame::new(WireBody::Request(request)))
        .await
        .expect("write request");
    let _ = send.finish();
    (raw, connection, recv)
}

struct NotifyOnDrop(Arc<Notify>);

impl Drop for NotifyOnDrop {
    fn drop(&mut self) {
        self.0.notify_one();
    }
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

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        self.entered.notify_one();
        self.release.notified().await;
        self.inner.handle_infer_stream(request, deltas).await
    }
}

struct WatchGateService {
    inner: Arc<Worker>,
    release: watch::Sender<bool>,
}

#[async_trait]
impl NodeService for WatchGateService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        let mut receiver = self.release.subscribe();
        let _ = receiver.wait_for(|released| *released).await;
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let mut receiver = self.release.subscribe();
        let _ = receiver.wait_for(|released| *released).await;
        self.inner.handle_infer_stream(request, deltas).await
    }
}

struct ToggleHangService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    dropped: Arc<Notify>,
}

fn is_hang(request: &InferRequest) -> bool {
    request
        .messages
        .iter()
        .any(|message| message.content == "hang")
}

#[async_trait]
impl NodeService for ToggleHangService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        if is_hang(&request) {
            let _dropped = NotifyOnDrop(Arc::clone(&self.dropped));
            self.entered.notify_one();
            std::future::pending::<()>().await;
        }
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        if is_hang(&request) {
            let _dropped = NotifyOnDrop(Arc::clone(&self.dropped));
            self.entered.notify_one();
            std::future::pending::<()>().await;
        }
        self.inner.handle_infer_stream(request, deltas).await
    }
}

struct DeltaLoopService {
    entered: Arc<Notify>,
    dropped: Arc<Notify>,
}

#[async_trait]
impl NodeService for DeltaLoopService {
    async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
        Err(NetError::Handler("unused".to_owned()))
    }

    async fn infer_stream(
        &self,
        _request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let _dropped = NotifyOnDrop(Arc::clone(&self.dropped));
        self.entered.notify_one();
        for index in 0..10_000u32 {
            if deltas.send(format!("tok{index} ")).await.is_err() {
                return Err(NetError::Handler("stream cancelled".to_owned()));
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        Err(NetError::Handler("loop finished".to_owned()))
    }
}

struct FailingService;

#[async_trait]
impl NodeService for FailingService {
    async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
        Err(NetError::Handler("synthetic failure".to_owned()))
    }
}

struct BlockingManifestSource {
    inner: Arc<Worker>,
    block_next: Arc<AtomicBool>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ManifestSource for BlockingManifestSource {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        if self.block_next.swap(false, Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
        self.inner.manifests().await
    }
}

#[tokio::test]
async fn connection_cap_rejects_excess_and_releases_after_close() {
    let worker = mock_worker(50);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_connections = 1;
    config.abuse.max_connections_per_ip = 8;
    config.abuse.max_connections_per_key = 8;
    let node = start_service_node(
        50,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let addr = node.addr();
    let client1 = Arc::new(client_with(51, addr.clone(), client_config()).await);
    let first_client = Arc::clone(&client1);
    let first =
        tokio::spawn(async move { first_client.infer(node_id, infer_request("first", 4)).await });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("first request entered service");
    let client2 = client_with(52, addr.clone(), client_config()).await;
    let error = tokio::time::timeout(
        Duration::from_secs(5),
        client2.infer(node_id, infer_request("second", 4)),
    )
    .await
    .expect("second request completes")
    .expect_err("connection cap must reject second connection");
    assert!(matches!(error, NetError::Transport(_)), "got {error:?}");
    wait_metrics(&node, "one accepted one rejected", |m| {
        m.connections_accepted_total == 1
            && m.connections_rejected_global_total == 1
            && m.connections_active == 1
    })
    .await;

    release.notify_one();
    let response = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .expect("first completes")
        .expect("join")
        .expect("first response");
    assert!(!response.output.is_empty());
    client1.close().await;
    client2.close().await;
    let snapshot = wait_metrics(&node, "first connection released", |m| {
        m.connections_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.inference_responses_total, 1);

    let client3 = client_with(53, addr, client_config()).await;
    release.notify_one();
    let after = tokio::time::timeout(
        Duration::from_secs(5),
        client3.infer(node_id, infer_request("after", 4)),
    )
    .await
    .expect("after cap completes")
    .expect("after cap response");
    assert!(!after.output.is_empty());
    client3.close().await;
    let snapshot = wait_metrics(&node, "final counters", |m| {
        m.connections_accepted_total == 2
            && m.inference_responses_total == 2
            && m.connections_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn public_directory_rate_limit_rejects_and_recovers() {
    let mut config = server_config();
    config.abuse.directory_rate = rate_limit(token_bucket(16, 60_000), token_bucket(1, 60_000));
    let node = start_worker_node(54, config).await;
    let client = client_with(55, node.addr(), client_config()).await;
    client.directory_view().await.expect("first directory sync");
    let error = client
        .directory_view()
        .await
        .expect_err("second directory sync must be rate limited");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("directory rate limit exceeded")),
        "got {error:?}"
    );
    let snapshot = node.metrics();
    assert_eq!(snapshot.directory_started_total, 1);
    assert_eq!(snapshot.directory_rate_limited_total, 1);
    assert_eq!(snapshot.directory_overloaded_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown");

    // Recovery is timing-safe: sleep past the short refill interval, then
    // assert only that the next sync succeeds (no tight deny window).
    let mut config = server_config();
    config.abuse.directory_rate = rate_limit(token_bucket(16, 60_000), token_bucket(1, 150));
    let node = start_worker_node(56, config).await;
    let client = client_with(57, node.addr(), client_config()).await;
    client
        .directory_view()
        .await
        .expect("first sync on refill node");
    tokio::time::sleep(Duration::from_millis(300)).await;
    client
        .directory_view()
        .await
        .expect("directory rate token refilled");
    let snapshot = node.metrics();
    assert_eq!(snapshot.directory_started_total, 2);
    assert_eq!(snapshot.directory_rate_limited_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn directory_overload_does_not_drain_rate_bucket() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let block_next = Arc::new(AtomicBool::new(false));
    let worker = mock_worker(56);
    let source = Arc::new(BlockingManifestSource {
        inner: Arc::clone(&worker),
        block_next: Arc::clone(&block_next),
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let mut config = server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_directory_in_flight = 1;
    config.abuse.max_directory_per_ip = 4;
    config.abuse.max_directory_per_peer = 4;
    config.abuse.directory_rate = rate_limit(token_bucket(16, 60_000), token_bucket(2, 60_000));
    let node = start_manifest_node(56, source, config).await;
    let addr = node.addr();
    block_next.store(true, Ordering::SeqCst);
    let client = Arc::new(client_with(57, addr, client_config()).await);
    let first_client = Arc::clone(&client);
    let first = tokio::spawn(async move { first_client.directory_view().await });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("manifest source entered");
    for attempt in 0..2 {
        let error = client
            .directory_view()
            .await
            .expect_err("second concurrent directory request must be overloaded");
        assert!(
            matches!(error, NetError::Transport(ref message) if message.contains("too many in-flight directory requests")),
            "attempt {attempt}: got {error:?}"
        );
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.directory_overloaded_total, 2);
    assert_eq!(snapshot.directory_rate_limited_total, 0);
    assert_eq!(snapshot.directory_started_total, 1);
    release.notify_one();
    first
        .await
        .expect("join")
        .expect("first directory view completes");
    client
        .directory_view()
        .await
        .expect("remaining directory rate token survived overload rejections");
    let snapshot = node.metrics();
    assert_eq!(snapshot.directory_started_total, 2);
    assert_eq!(snapshot.directory_overloaded_total, 2);
    assert_eq!(snapshot.directory_rate_limited_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn public_inference_rate_limit_and_overload_precedence() {
    let worker = mock_worker(58);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.max_in_flight_requests = 1;
    config.max_in_flight_per_peer = 1;
    config.abuse.inference_rate = rate_limit(token_bucket(16, 60_000), token_bucket(2, 60_000));
    let node = start_service_node(
        58,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(59, node.addr(), client_config()).await);
    let first_client = Arc::clone(&client);
    let first =
        tokio::spawn(async move { first_client.infer(node_id, infer_request("first", 4)).await });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("first request entered");
    for _ in 0..3 {
        let error = client
            .infer(node_id, infer_request("overload", 4))
            .await
            .expect_err("concurrency cap rejects");
        match error {
            NetError::Remote(remote) => {
                assert_eq!(remote.code, RemoteErrorCode::Overloaded);
                assert!(remote.message.contains("in-flight"), "{remote:?}");
            }
            other => panic!("expected overloaded remote error, got {other:?}"),
        }
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_overloaded_total, 3);
    assert_eq!(snapshot.inference_rate_limited_total, 0);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    release.notify_one();
    first.await.expect("join").expect("first succeeds");
    release.notify_one();
    client
        .infer(node_id, infer_request("second", 4))
        .await
        .expect("remaining rate token survived overload rejections");
    let error = client
        .infer(node_id, infer_request("third", 4))
        .await
        .expect_err("third request exceeds rate burst");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference rate limit exceeded");
        }
        other => panic!("expected rate limit error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 2);
    assert_eq!(snapshot.inference_rate_limited_total, 1);
    assert_eq!(snapshot.inference_overloaded_total, 3);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn public_inference_per_ip_rate_limit_on_loopback() {
    let mut config = server_config();
    config.abuse.inference_rate = rate_limit(token_bucket(1, 60_000), token_bucket(8, 60_000));
    let node = start_worker_node(60, config).await;
    let node_id = node.node_id();
    let client = client_with(61, node.addr(), client_config()).await;
    client
        .infer(node_id, infer_request("first", 4))
        .await
        .expect("first request");
    let error = client
        .infer(node_id, infer_request("second", 4))
        .await
        .expect_err("same loopback IP must hit the per-IP bucket");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference rate limit exceeded");
        }
        other => panic!("expected per-IP rate limit error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_rate_limited_total, 1);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn public_inference_per_ip_isolation_when_second_loopback_available() {
    if tokio::net::UdpSocket::bind("127.0.0.2:0").await.is_err() {
        eprintln!("skipping per-IP isolation e2e: 127.0.0.2 loopback alias unavailable");
        return;
    }
    let mut config = server_config();
    config.abuse.inference_rate = rate_limit(token_bucket(1, 60_000), token_bucket(8, 60_000));
    let node = start_worker_node(62, config).await;
    let node_id = node.node_id();
    let bind_b: SocketAddr = "127.0.0.2:0".parse().expect("second loopback");
    let client_a = client_with(63, node.addr(), client_config()).await;
    let client_b = client_with(64, node.addr(), client_config_on(bind_b)).await;
    client_a
        .infer(node_id, infer_request("a1", 4))
        .await
        .expect("IP A first request");
    let error = client_a
        .infer(node_id, infer_request("a2", 4))
        .await
        .expect_err("IP A second request rate limited");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference rate limit exceeded");
        }
        other => panic!("expected per-IP rate limit error, got {other:?}"),
    }
    client_b
        .infer(node_id, infer_request("b1", 4))
        .await
        .expect("IP B has an independent bucket");
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 2);
    assert_eq!(snapshot.inference_rate_limited_total, 1);
    client_a.close().await;
    client_b.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn streaming_cancel_drops_service_promptly_and_consumes_abort_budget() {
    let worker = mock_worker(65);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        65,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(66, node.addr(), client_config()).await);
    let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let stream_client = Arc::clone(&client);
    let task = tokio::spawn(async move {
        stream_client
            .infer_stream(node_id, infer_request("hang", 4), tx)
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("hang service entered");
    wait_metrics(&node, "stream active", |m| {
        m.inference_active == 1 && m.inference_started_total == 1
    })
    .await;
    let started = std::time::Instant::now();
    drop(rx);
    let error = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("client task completes")
        .expect("join")
        .expect_err("cancelled stream errors");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("stream consumer disconnected")),
        "got {error:?}"
    );
    tokio::time::timeout(Duration::from_secs(2), dropped.notified())
        .await
        .expect("server dropped hanging service future promptly");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "service drop must not wait for request_timeout"
    );
    let snapshot = wait_metrics(&node, "aborted metrics", |m| {
        m.inference_active == 0 && m.inference_aborted_by_client_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    let error = client
        .infer(node_id, infer_request("normal", 4))
        .await
        .expect_err("abort budget exhausted");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort budget error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 1);
    assert_eq!(snapshot.inference_started_total, 1);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn abort_budget_refunds_completed_and_service_error_terminals() {
    let mut config = server_config();
    config.abuse.abort_budget = rate_limit(token_bucket(8, 60_000), token_bucket(1, 60_000));
    let node = start_worker_node(67, config).await;
    let node_id = node.node_id();
    let client = client_with(68, node.addr(), client_config()).await;
    for index in 0..3 {
        client
            .infer(node_id, infer_request(&format!("ok-{index}"), 4))
            .await
            .expect("normal request refunds abort budget");
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 3);
    assert_eq!(snapshot.inference_responses_total, 3);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown");

    let mut config = server_config();
    config.abuse.abort_budget = rate_limit(token_bucket(8, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(69, Arc::new(FailingService), config).await;
    let node_id = node.node_id();
    let client = client_with(70, node.addr(), client_config()).await;
    for _ in 0..2 {
        let error = client
            .infer(node_id, infer_request("fail", 4))
            .await
            .expect_err("failing service returns remote handler error");
        match error {
            NetError::Remote(remote) => {
                assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
                assert_eq!(remote.message, "synthetic failure");
            }
            other => panic!("expected handler error, got {other:?}"),
        }
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 2);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn abort_budget_exhaustion_and_refill_recovery() {
    let worker = mock_worker(71);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(8, 60_000), token_bucket(2, 60_000));
    let node = start_service_node(
        71,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(72, node.addr(), client_config()).await);
    for _ in 0..3 {
        client
            .infer(node_id, infer_request("normal", 4))
            .await
            .expect("normal request refunded");
    }
    let abort_one = |entered: Arc<Notify>, dropped: Arc<Notify>, client: Arc<IrohClient>| async move {
        let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let task = tokio::spawn(async move {
            client
                .infer_stream(node_id, infer_request("hang", 4), tx)
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("entered");
        drop(rx);
        let _ = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("task");
        tokio::time::timeout(Duration::from_secs(2), dropped.notified())
            .await
            .expect("dropped");
    };
    abort_one(
        Arc::clone(&entered),
        Arc::clone(&dropped),
        Arc::clone(&client),
    )
    .await;
    client
        .infer(node_id, infer_request("between", 4))
        .await
        .expect("refunded request between aborts");
    abort_one(
        Arc::clone(&entered),
        Arc::clone(&dropped),
        Arc::clone(&client),
    )
    .await;
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("burst of two aborts exhausts budget");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort budget error, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "abort budget consumed", |m| {
        m.inference_active == 0 && m.inference_aborted_by_client_total == 2
    })
    .await;
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 1);
    assert_eq!(snapshot.inference_responses_total, 4);
    client.close().await;
    node.shutdown().await.expect("shutdown");

    let worker = mock_worker(73);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(8, 60_000), token_bucket(1, 300));
    let node = start_service_node(
        73,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(74, node.addr(), client_config()).await);
    let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let stream_client = Arc::clone(&client);
    let task = tokio::spawn(async move {
        stream_client
            .infer_stream(node_id, infer_request("hang", 4), tx)
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("entered");
    drop(rx);
    let _ = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("task");
    tokio::time::timeout(Duration::from_secs(2), dropped.notified())
        .await
        .expect("dropped");
    tokio::time::sleep(Duration::from_millis(500)).await;
    client
        .infer(node_id, infer_request("after refill", 4))
        .await
        .expect("abort budget token refilled");
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn non_stream_disconnect_cancels_service_and_consumes_budget() {
    let worker = mock_worker(75);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        75,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let (raw, connection, _recv) =
        raw_send_infer(76, node.addr(), ALPN_INFERENCE, infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("non-stream hang entered");
    let started = std::time::Instant::now();
    connection.close(0u32.into(), b"bye");
    raw.close().await;
    tokio::time::timeout(Duration::from_secs(2), dropped.notified())
        .await
        .expect("non-stream service future dropped promptly");
    assert!(started.elapsed() < Duration::from_secs(2));
    let snapshot = wait_metrics(&node, "non-stream abort", |m| {
        m.inference_active == 0 && m.inference_aborted_by_client_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    let client = client_with(77, node.addr(), client_config()).await;
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("abort budget exhausted");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort budget error, got {other:?}"),
    }
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn streaming_chunk_writer_failure_drops_service_and_counts_write_failed() {
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        78,
        Arc::new(DeltaLoopService {
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let (raw, connection, mut recv) = raw_send_infer(
        79,
        node.addr(),
        ALPN_INFERENCE_STREAM,
        infer_request("stream", 4),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("streaming service entered");
    recv.stop(0u32.into()).expect("stop receiving");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("writer failure drops streaming service promptly");
    let snapshot = wait_metrics(&node, "writer failure metrics", |m| {
        m.inference_active == 0 && m.inference_write_failed_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    let client = client_with(80, node.addr(), client_config()).await;
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("abort budget consumed by writer failure");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort budget error, got {other:?}"),
    }
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn terminal_write_failure_and_timeout_write_failure_accounting() {
    // Part A: service completes, terminal response write fails because the
    // client stopped receiving.
    let worker = mock_worker(81);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        81,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let (raw, connection, mut recv) =
        raw_send_infer(82, node.addr(), ALPN_INFERENCE, infer_request("ok", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("service entered");
    recv.stop(0u32.into()).expect("stop receiving");
    tokio::time::sleep(Duration::from_millis(300)).await;
    release.notify_one();
    let snapshot = wait_metrics(&node, "terminal write failed", |m| {
        m.inference_active == 0 && m.inference_write_failed_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    let client = client_with(83, node.addr(), client_config()).await;
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("terminal write failure consumes abort budget");
    assert!(matches!(
        error,
        NetError::Remote(ref remote)
            if remote.code == RemoteErrorCode::Overloaded
                && remote.message == "inference abort budget exhausted"
    ));
    client.close().await;
    node.shutdown().await.expect("shutdown");

    // Part B: request times out while the terminal write is also stopped.
    let worker = mock_worker(84);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_millis(400);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        84,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let (raw, connection, mut recv) =
        raw_send_infer(85, node.addr(), ALPN_INFERENCE, infer_request("timeout", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("service entered");
    recv.stop(0u32.into()).expect("stop receiving");
    let snapshot = wait_metrics(&node, "timeout plus write failure", |m| {
        m.inference_active == 0
            && m.inference_timed_out_total == 1
            && m.inference_write_failed_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    let client = client_with(86, node.addr(), client_config()).await;
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("timeout consumed abort budget");
    assert!(matches!(
        error,
        NetError::Remote(ref remote)
            if remote.code == RemoteErrorCode::Overloaded
                && remote.message == "inference abort budget exhausted"
    ));
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn permits_release_before_close_grace() {
    let mut config = server_config();
    config.io_timeout = Duration::from_secs(20);
    config.close_grace = Duration::from_secs(10);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(8, 60_000), token_bucket(1, 60_000));
    let node = start_worker_node(87, config).await;
    let node_id = node.node_id();
    let addr = node.addr();
    let (raw, connection, mut recv) = raw_send_infer(
        88,
        addr.clone(),
        ALPN_INFERENCE,
        infer_request("keep-open", 4),
    )
    .await;
    let terminal = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("read")
        .expect("frame");
    assert!(matches!(terminal.body, WireBody::Response(_)));
    let snapshot = wait_metrics(&node, "inference permit released before close_grace", |m| {
        m.inference_responses_total == 1 && m.inference_active == 0 && m.connections_active >= 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);

    // Abort token was refunded before close_grace: a second request succeeds
    // even though the first raw connection is still open.
    let client = client_with(89, addr.clone(), client_config()).await;
    client
        .infer(node_id, infer_request("second", 4))
        .await
        .expect("second request while first connection still open");
    wait_metrics(&node, "second response", |m| {
        m.inference_responses_total == 2 && m.inference_active == 0
    })
    .await;
    client.close().await;

    let (raw_dir, conn_dir, mut dir_recv) = {
        let raw_dir = raw_endpoint(90).await;
        let conn_dir = raw_dir
            .connect(addr.clone(), ALPN_DIRECTORY)
            .await
            .expect("connect directory");
        let (mut send, recv) = conn_dir.open_bi().await.expect("open directory bi");
        write_directory_frame(&mut send, &DirectoryMessage::ManifestRequest)
            .await
            .expect("write manifest request");
        let _ = send.finish();
        (raw_dir, conn_dir, recv)
    };
    let response =
        tokio::time::timeout(Duration::from_secs(5), read_directory_frame(&mut dir_recv))
            .await
            .expect("directory reply timeout")
            .expect("read")
            .expect("frame");
    assert!(matches!(response, DirectoryMessage::ManifestResponse(_)));
    wait_metrics(&node, "directory permit released before close_grace", |m| {
        m.directory_started_total == 1 && m.directory_active == 0 && m.connections_active >= 1
    })
    .await;

    connection.close(0u32.into(), b"done");
    conn_dir.close(0u32.into(), b"done");
    raw.close().await;
    raw_dir.close().await;
    wait_metrics(&node, "connections released", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn timeout_with_successful_terminal_counts_response_and_consumes_budget() {
    // Non-streaming timeout whose terminal error is delivered normally.
    let worker = mock_worker(93);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_millis(200);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        93,
        Arc::new(ToggleHangService {
            inner: worker,
            entered,
            dropped,
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = client_with(94, node.addr(), client_config()).await;
    let error = tokio::time::timeout(
        Duration::from_secs(5),
        client.infer(node_id, infer_request("hang", 4)),
    )
    .await
    .expect("timeout call completes")
    .expect_err("server timeout");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert_eq!(remote.message, "inference request timed out");
        }
        other => panic!("expected timeout error, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "non-stream timeout terminal", |m| {
        m.inference_timed_out_total == 1
            && m.inference_responses_total == 1
            && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(
        snapshot.inference_started_total,
        snapshot.inference_responses_total
            + snapshot.inference_aborted_by_client_total
            + snapshot.inference_write_failed_total
    );
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("timeout consumed abort budget");
    assert!(matches!(
        error,
        NetError::Remote(ref remote)
            if remote.code == RemoteErrorCode::Overloaded
                && remote.message == "inference abort budget exhausted"
    ));
    client.close().await;
    node.shutdown().await.expect("shutdown");

    // Streaming timeout whose terminal error is delivered normally.
    let worker = mock_worker(95);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_millis(200);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(1, 60_000), token_bucket(1, 60_000));
    let node = start_service_node(
        95,
        Arc::new(ToggleHangService {
            inner: worker,
            entered,
            dropped,
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = client_with(96, node.addr(), client_config()).await;
    let (tx, mut rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
    let error = tokio::time::timeout(
        Duration::from_secs(5),
        client.infer_stream(node_id, infer_request("hang", 4), tx),
    )
    .await
    .expect("stream timeout call completes")
    .expect_err("server timeout");
    assert!(rx.try_recv().is_err(), "timeout must not emit chunks");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert_eq!(remote.message, "inference request timed out");
        }
        other => panic!("expected timeout error, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "stream timeout terminal", |m| {
        m.inference_timed_out_total == 1
            && m.inference_responses_total == 1
            && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    let error = client
        .infer(node_id, infer_request("blocked", 4))
        .await
        .expect_err("streaming timeout consumed abort budget");
    assert!(matches!(
        error,
        NetError::Remote(ref remote)
            if remote.code == RemoteErrorCode::Overloaded
                && remote.message == "inference abort budget exhausted"
    ));
    client.close().await;
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn load_style_caps_and_metrics_accounting() {
    let worker = mock_worker(91);
    let (release, _) = watch::channel(false);
    let mut config = server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.max_in_flight_requests = 2;
    config.max_in_flight_per_peer = 2;
    config.abuse.max_in_flight_per_ip = 2;
    config.abuse.max_connections = 32;
    config.abuse.max_connections_per_ip = 16;
    config.abuse.max_connections_per_key = 16;
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = rate_limit(token_bucket(64, 60_000), token_bucket(32, 60_000));
    let node = start_service_node(
        91,
        Arc::new(WatchGateService {
            inner: worker,
            release: release.clone(),
        }),
        config,
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(client_with(92, node.addr(), client_config()).await);
    let mut tasks = Vec::new();
    for index in 0..12 {
        let client = Arc::clone(&client);
        tasks.push(tokio::spawn(async move {
            client
                .infer(node_id, infer_request(&format!("load-{index}"), 4))
                .await
        }));
    }
    wait_metrics(&node, "two requests blocked in service", |m| {
        m.inference_active == 2 && m.inference_started_total == 2
    })
    .await;
    wait_metrics(&node, "all excess requests rejected", |m| {
        m.inference_overloaded_total == 10 && m.inference_active == 2
    })
    .await;
    release.send(true).expect("release blocked services");
    let mut successes = 0usize;
    let mut overloaded = 0usize;
    for task in tasks {
        match tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("task timeout")
            .expect("join")
        {
            Ok(response) => {
                assert!(!response.output.is_empty());
                successes += 1;
            }
            Err(NetError::Remote(remote)) => {
                assert_eq!(remote.code, RemoteErrorCode::Overloaded);
                assert!(remote.message.contains("in-flight"), "{remote:?}");
                overloaded += 1;
            }
            Err(other) => panic!("unexpected load-test error: {other:?}"),
        }
    }
    assert_eq!(successes, 2);
    assert_eq!(overloaded, 10);
    // The pooled client keeps one multiplexed connection open across all 12
    // requests; quiescence is defined by inference/stream activity, not by
    // connection closure.
    let snapshot = wait_metrics(&node, "quiescent metrics", |m| {
        m.inference_active == 0 && m.streams_active == 0 && m.connections_active == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 2);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_overloaded_total, 10);
    assert_eq!(snapshot.inference_rate_limited_total, 0);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    assert_eq!(
        snapshot.inference_started_total,
        snapshot.inference_responses_total
            + snapshot.inference_aborted_by_client_total
            + snapshot.inference_write_failed_total
    );
    client
        .infer(node_id, infer_request("final", 4))
        .await
        .expect("server healthy after load");
    let snapshot = wait_metrics(&node, "final healthy metrics", |m| {
        m.inference_responses_total == 3 && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 3);
    client.close().await;
    wait_metrics(&node, "connection released after client close", |m| {
        m.connections_active == 0
    })
    .await;
    node.shutdown().await.expect("shutdown");
}
