//! Integration tests for M4-E-2 client connection pooling, multiplexed RPC
//! routing, timeout coverage and legacy ALPN fallback.

use std::fs;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use iroh::endpoint::{Connection, presets};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, RelayMode};
use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile, NodeId, RequestId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine, mock_model};
use tensornet_iroh::directory::{
    DirectoryMessage, DirectoryMessageV2, read_directory_frame, read_directory_v2_frame,
    write_directory_frame, write_directory_v2_frame,
};
use tensornet_iroh::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM,
    AbuseConfig, ConnectionPoolConfig, EndpointOptions, IrohClient, IrohClientConfig, IrohNode,
    IrohServerConfig, ServerMetricsSnapshot,
};
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, DeltaSender, Directory, DirectoryView, InferRequest, InferResponse,
    MANIFEST_SCHEMA_V1, MAX_CHUNK_BYTES, NetError, NodeManifest, NodeService, NodeTransport,
    RemoteError, RemoteErrorCode, SignedNodeManifest, StreamChunk, WireBody, WireFrame, read_frame,
    split_text_chunks, unix_ms_now, write_frame,
};
use tensornet_node::Worker;
use tensornet_store::Store;
use tokio::sync::{Semaphore, mpsc};

fn device() -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb: 4_096,
        reserve_mb: 1_024,
    }
}

fn secret(seed: u8) -> iroh::SecretKey {
    iroh::SecretKey::from_bytes(&[seed; 32])
}

fn loopback() -> SocketAddr {
    "127.0.0.1:0".parse().expect("loopback")
}

fn endpoint_options() -> EndpointOptions {
    EndpointOptions {
        relay_mode: RelayMode::Disabled,
        bind_addr: Some(loopback()),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

fn client_config_with_pool(pool: ConnectionPoolConfig) -> IrohClientConfig {
    IrohClientConfig {
        endpoint: endpoint_options(),
        connect_timeout: Duration::from_secs(5),
        manifest_timeout: Duration::from_secs(5),
        infer_timeout: Duration::from_secs(10),
        straggler_grace: Duration::from_millis(200),
        directory_timeout: Duration::from_secs(10),
        pool,
    }
}

fn client_config() -> IrohClientConfig {
    client_config_with_pool(ConnectionPoolConfig::default())
}

fn server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: endpoint_options(),
        io_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(10),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 8,
        max_in_flight_per_peer: 8,
        abuse: AbuseConfig::default(),
        max_concurrent_streams: 16,
        connection_idle_timeout: Duration::from_secs(30),
    }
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

async fn bind_client(
    seed: u8,
    addrs: Vec<iroh::EndpointAddr>,
    config: IrohClientConfig,
) -> IrohClient {
    IrohClient::bind(secret(seed), config, addrs)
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
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for metrics ({label}): {snapshot:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn collect_stream(
    client: &IrohClient,
    node: NodeId,
    request: InferRequest,
) -> Result<(InferResponse, String), NetError> {
    let (tx, mut rx) = mpsc::channel::<String>(64);
    let drain = tokio::spawn(async move {
        let mut output = String::new();
        while let Some(piece) = rx.recv().await {
            output.push_str(&piece);
        }
        output
    });
    let result = client.infer_stream(node, request, tx).await;
    let output = drain.await.expect("drain join");
    result.map(|response| (response, output))
}

struct GateService {
    inner: Arc<Worker>,
    entered: Arc<Semaphore>,
    release: Arc<Semaphore>,
}

#[async_trait]
impl NodeService for GateService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.entered.add_permits(1);
        let permit = self.release.acquire().await.expect("release gate open");
        permit.forget();
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        self.entered.add_permits(1);
        let permit = self.release.acquire().await.expect("release gate open");
        permit.forget();
        self.inner.handle_infer_stream(request, deltas).await
    }
}

#[tokio::test]
async fn client_reuses_pooled_connections_across_directory_infer_and_stream() {
    let node = start_worker_node(100, server_config()).await;
    let node_id = node.node_id();
    let client = bind_client(101, vec![node.addr()], client_config()).await;

    client.directory_view().await.expect("directory sync");
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1);
    assert_eq!(stats.connections_reused_total, 0);
    assert_eq!(stats.connections_open, 1);

    let first = client
        .infer(node_id, infer_request("first", 4))
        .await
        .expect("first infer");
    assert!(!first.output.is_empty());
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_reused_total, 0);
    assert_eq!(stats.connections_open, 2);

    let second = client
        .infer(node_id, infer_request("second", 4))
        .await
        .expect("second infer");
    assert!(!second.output.is_empty());
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_reused_total, 1);
    assert_eq!(stats.connections_open, 2);

    let (streamed, output) = collect_stream(&client, node_id, infer_request("stream-one", 4))
        .await
        .expect("first stream");
    assert_eq!(streamed.output, output);
    assert!(!output.is_empty());
    let (streamed, output) = collect_stream(&client, node_id, infer_request("stream-two", 4))
        .await
        .expect("second stream");
    assert_eq!(streamed.output, output);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 3);
    assert_eq!(stats.connections_reused_total, 2);
    assert_eq!(stats.connections_open, 3);

    let snapshot = wait_metrics(&node, "pooled server metrics", |m| {
        m.inference_responses_total == 4 && m.streams_active == 0 && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 3);
    assert_eq!(snapshot.connections_active, 3);
    assert_eq!(snapshot.streams_accepted_total, 5);
    assert_eq!(snapshot.inference_started_total, 4);

    client.close().await;
    assert_eq!(client.pool_stats().connections_open, 0);
    let snapshot = wait_metrics(&node, "pooled connections closed", |m| {
        m.connections_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 3);
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn concurrent_inference_calls_share_one_pooled_connection() {
    let worker = mock_worker(102);
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    let node = start_service_node(
        102,
        Arc::new(GateService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        server_config(),
    )
    .await;
    let node_id = node.node_id();
    let client = Arc::new(bind_client(103, vec![node.addr()], client_config()).await);

    let client_a = Arc::clone(&client);
    let client_b = Arc::clone(&client);
    let task_a = tokio::spawn(async move {
        client_a
            .infer(node_id, infer_request("concurrent-a", 4))
            .await
    });
    let task_b = tokio::spawn(async move {
        client_b
            .infer(node_id, infer_request("concurrent-b", 4))
            .await
    });
    let snapshot = wait_metrics(&node, "two active streams on one connection", |m| {
        m.inference_active == 2
            && m.streams_active == 2
            && m.connections_accepted_total == 1
            && m.connections_active == 1
    })
    .await;
    assert_eq!(snapshot.streams_accepted_total, 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1);
    assert_eq!(stats.connections_reused_total, 1);
    assert_eq!(stats.connections_open, 1);

    release.add_permits(2);
    let response_a = task_a.await.expect("join a").expect("response a");
    let response_b = task_b.await.expect("join b").expect("response b");
    assert!(!response_a.output.is_empty());
    assert!(!response_b.output.is_empty());
    let snapshot = wait_metrics(&node, "both concurrent requests completed", |m| {
        m.inference_responses_total == 2 && m.inference_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(client.pool_stats().connections_opened_total, 1);
    client.close().await;
    wait_metrics(&node, "connection closed", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn server_idle_close_reconnects_pooled_client() {
    let mut config = server_config();
    config.connection_idle_timeout = Duration::from_millis(250);
    let node = start_worker_node(104, config).await;
    // Client pool idle timeout is the default 20 s, longer than the server's.
    let client = bind_client(105, vec![node.addr()], client_config()).await;

    client
        .directory_view()
        .await
        .expect("initial directory sync");
    assert_eq!(client.pool_stats().connections_opened_total, 1);
    assert_eq!(client.pool_stats().connections_open, 1);

    wait_metrics(&node, "server idle close", |m| {
        m.connections_accepted_total == 1
            && m.connections_idle_closed_total == 1
            && m.connections_active == 0
    })
    .await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if client.pool_stats().connections_open == 0 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "client pool never observed closed connection: {:?}",
            client.pool_stats()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // Next RPC replaces the closed connection lazily and succeeds.
    client
        .directory_view()
        .await
        .expect("directory sync after server idle close");
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_reused_total, 0);
    assert_eq!(stats.connections_open, 1);
    let snapshot = wait_metrics(&node, "reconnected after idle close", |m| {
        m.connections_accepted_total == 2 && m.connections_active == 1
    })
    .await;
    assert_eq!(snapshot.connections_idle_closed_total, 1);
    client.close().await;
    wait_metrics(&node, "closed", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn client_lazy_idle_replace_expires_connection() {
    let node = start_worker_node(106, server_config()).await;
    let config = client_config_with_pool(ConnectionPoolConfig {
        idle_timeout: Duration::from_millis(100),
        max_connections: 64,
    });
    let client = bind_client(107, vec![node.addr()], config).await;

    client
        .directory_view()
        .await
        .expect("initial directory sync");
    assert_eq!(client.pool_stats().connections_opened_total, 1);
    assert_eq!(client.pool_stats().connections_reused_total, 0);
    tokio::time::sleep(Duration::from_millis(250)).await;

    client
        .directory_view()
        .await
        .expect("directory sync after idle expiry");
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_replaced_total, 1);
    assert_eq!(stats.connections_reused_total, 0);
    assert_eq!(stats.connections_open, 1);
    wait_metrics(&node, "idle-expired connection replaced", |m| {
        m.connections_accepted_total == 2 && m.connections_active == 1
    })
    .await;
    client.close().await;
    wait_metrics(&node, "closed", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn active_pool_capacity_fails_closed_without_legacy_probe_then_evicts_when_idle() {
    let worker_a = mock_worker(110);
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    let node_a = start_service_node(
        110,
        Arc::new(GateService {
            inner: worker_a,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        server_config(),
    )
    .await;
    let node_b = start_worker_node(111, server_config()).await;
    let node_a_id = node_a.node_id();
    let node_b_id = node_b.node_id();
    let config = client_config_with_pool(ConnectionPoolConfig {
        idle_timeout: Duration::from_secs(20),
        max_connections: 1,
    });
    let client = Arc::new(bind_client(112, vec![node_a.addr(), node_b.addr()], config).await);

    let client_a = Arc::clone(&client);
    let first =
        tokio::spawn(async move { client_a.infer(node_a_id, infer_request("hold-a", 4)).await });
    tokio::time::timeout(Duration::from_secs(5), entered.acquire())
        .await
        .expect("node A service entered")
        .expect("entered semaphore open")
        .forget();
    wait_metrics(&node_a, "node A active", |m| {
        m.inference_active == 1 && m.connections_active == 1
    })
    .await;

    // Pool is full of one active connection: a different peer must fail closed
    // quickly with no legacy ALPN probe/connection attempt to node B.
    let started = Instant::now();
    let error = client
        .infer(node_b_id, infer_request("blocked-b", 4))
        .await
        .expect_err("active full pool must fail closed");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "pool-full rejection must not wait for connect timeout"
    );
    match error {
        NetError::Transport(message) => {
            assert!(
                message.contains("connection pool is full of active connections"),
                "{message}"
            );
        }
        other => panic!("expected transport pool-full error, got {other:?}"),
    }
    let stats = client.pool_stats();
    assert_eq!(stats.pool_full_errors_total, 1);
    assert_eq!(stats.connections_opened_total, 1);
    assert_eq!(stats.connections_reused_total, 0);
    let node_b_snapshot = node_b.metrics();
    assert_eq!(
        node_b_snapshot.connections_accepted_total, 0,
        "pool-full must not probe legacy ALPN on node B"
    );

    release.add_permits(1);
    let response_a = first.await.expect("join first").expect("first response");
    assert!(!response_a.output.is_empty());
    wait_metrics(&node_a, "node A request complete", |m| {
        m.inference_active == 0 && m.inference_responses_total == 1
    })
    .await;

    // Once node A's lease is released its idle entry is the LRU eviction
    // candidate, so node B succeeds and node A's connection is closed.
    let response_b = client
        .infer(node_b_id, infer_request("after-release-b", 4))
        .await
        .expect("node B after release");
    assert!(!response_b.output.is_empty());
    let stats = client.pool_stats();
    assert_eq!(stats.connections_evicted_total, 1);
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_open, 1);
    let snapshot = wait_metrics(&node_b, "node B served", |m| {
        m.connections_accepted_total == 1 && m.inference_responses_total == 1
    })
    .await;
    assert_eq!(snapshot.connections_active, 1);
    wait_metrics(&node_a, "node A evicted connection closed", |m| {
        m.connections_active == 0
    })
    .await;
    client.close().await;
    wait_metrics(&node_b, "node B closed", |m| m.connections_active == 0).await;
    node_a.shutdown().await.expect("shutdown node A");
    node_b.shutdown().await.expect("shutdown node B");
}

// --- Raw legacy servers for fallback tests ---

async fn raw_endpoint(seed: u8, alpns: Vec<&'static [u8]>) -> Endpoint {
    Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(alpns.into_iter().map(|alpn| alpn.to_vec()).collect())
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(loopback())
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind raw endpoint")
}

struct LegacyInferHandler {
    worker: Arc<Worker>,
    connections: Arc<AtomicUsize>,
    streaming: bool,
}

impl std::fmt::Debug for LegacyInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LegacyInferHandler")
    }
}

impl ProtocolHandler for LegacyInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.connections.fetch_add(1, Ordering::SeqCst);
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
        if self.streaming {
            let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
            let worker = Arc::clone(&self.worker);
            let service =
                tokio::spawn(async move { worker.handle_infer_stream(request, delta_tx).await });
            while let Some(delta) = delta_rx.recv().await {
                if delta.is_empty() {
                    continue;
                }
                for piece in split_text_chunks(&delta, MAX_CHUNK_BYTES) {
                    let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: request_id.clone(),
                        delta: piece.to_owned(),
                    }));
                    if write_frame(&mut send, &chunk).await.is_err() {
                        return Ok(());
                    }
                }
            }
            let result = service.await.expect("legacy streaming service task");
            let terminal = match result {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(error) => {
                    let (code, message) = match error {
                        NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                        other => (RemoteErrorCode::Internal, other.to_string()),
                    };
                    WireFrame::new(WireBody::Error(RemoteError::new(
                        Some(request_id),
                        code,
                        message,
                    )))
                }
            };
            let _ = write_frame(&mut send, &terminal).await;
        } else {
            let terminal = match self.worker.handle_infer(request).await {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(error) => {
                    let (code, message) = match error {
                        NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                        other => (RemoteErrorCode::Internal, other.to_string()),
                    };
                    WireFrame::new(WireBody::Error(RemoteError::new(
                        Some(request_id),
                        code,
                        message,
                    )))
                }
            };
            let _ = write_frame(&mut send, &terminal).await;
        }
        let _ = send.finish();
        let _ = tokio::time::timeout(Duration::from_millis(150), connection.closed()).await;
        Ok(())
    }
}

async fn start_legacy_infer_server(
    seed: u8,
    alpn: &'static [u8],
    streaming: bool,
) -> (Router, iroh::EndpointAddr, Arc<AtomicUsize>) {
    let endpoint = raw_endpoint(seed, vec![alpn]).await;
    let addr = endpoint.addr();
    let connections = Arc::new(AtomicUsize::new(0));
    let router = Router::builder(endpoint)
        .accept(
            alpn,
            LegacyInferHandler {
                worker: mock_worker(seed),
                connections: Arc::clone(&connections),
                streaming,
            },
        )
        .spawn();
    (router, addr, connections)
}

#[tokio::test]
async fn legacy_only_inference_and_streaming_servers_fall_back_unpooled() {
    let (router_plain, addr_plain, plain_connections) =
        start_legacy_infer_server(120, ALPN_INFERENCE, false).await;
    let (router_stream, addr_stream, stream_connections) =
        start_legacy_infer_server(121, ALPN_INFERENCE_STREAM, true).await;
    let plain_id = NodeId::new(*addr_plain.id.as_bytes());
    let stream_id = NodeId::new(*addr_stream.id.as_bytes());
    let client = bind_client(122, vec![addr_plain, addr_stream], client_config()).await;

    for prompt in ["legacy-one", "legacy-two"] {
        let response = client
            .infer(plain_id, infer_request(prompt, 4))
            .await
            .expect("legacy non-stream inference");
        assert!(!response.output.is_empty());
    }
    assert_eq!(plain_connections.load(Ordering::SeqCst), 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);

    for prompt in ["legacy-stream-one", "legacy-stream-two"] {
        let (response, output) = collect_stream(&client, stream_id, infer_request(prompt, 4))
            .await
            .expect("legacy streaming inference");
        assert_eq!(response.output, output);
        assert!(!output.is_empty());
    }
    assert_eq!(stream_connections.load(Ordering::SeqCst), 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);

    client.close().await;
    router_plain.shutdown().await.expect("shutdown plain");
    router_stream.shutdown().await.expect("shutdown stream");
}

struct RawDirectoryV2Handler {
    message: DirectoryMessageV2,
    connections: Arc<AtomicUsize>,
    delay: Duration,
}

impl std::fmt::Debug for RawDirectoryV2Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawDirectoryV2Handler")
    }
}

impl ProtocolHandler for RawDirectoryV2Handler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.connections.fetch_add(1, Ordering::SeqCst);
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_directory_v2_frame(&mut recv).await;
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if write_directory_v2_frame(&mut send, &self.message)
            .await
            .is_ok()
        {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(150), connection.closed()).await;
        Ok(())
    }
}

struct RawDirectoryV1Handler {
    message: DirectoryMessage,
    connections: Arc<AtomicUsize>,
}

impl std::fmt::Debug for RawDirectoryV1Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawDirectoryV1Handler")
    }
}

impl ProtocolHandler for RawDirectoryV1Handler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.connections.fetch_add(1, Ordering::SeqCst);
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_directory_frame(&mut recv).await;
        if write_directory_frame(&mut send, &self.message)
            .await
            .is_ok()
        {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(150), connection.closed()).await;
        Ok(())
    }
}

fn signed_manifest(seed: u8, now: u64) -> SignedNodeManifest {
    let identity = Identity::from_seed([seed; 32]);
    SignedNodeManifest::sign(
        &identity,
        NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: device(),
            models: vec![mock_model()],
            engine_digest: [9u8; 32],
            issued_unix_ms: now,
            expires_unix_ms: now + DEFAULT_MANIFEST_TTL_MS,
        },
    )
    .expect("sign manifest")
}

#[tokio::test]
async fn directory_legacy_v2_and_v1_fallbacks_work_unpooled() {
    let now = unix_ms_now().expect("clock");

    // Legacy v2 only (no mux ALPN): mux Connect rejection falls back to v2.
    let manifest_v2 = signed_manifest(130, now);
    let endpoint_v2 = raw_endpoint(130, vec![ALPN_DIRECTORY_V2]).await;
    let addr_v2 = endpoint_v2.addr();
    let v2_connections = Arc::new(AtomicUsize::new(0));
    let router_v2 = Router::builder(endpoint_v2)
        .accept(
            ALPN_DIRECTORY_V2,
            RawDirectoryV2Handler {
                message: DirectoryMessageV2::SyncResponse(DirectoryView {
                    manifests: vec![manifest_v2.clone()],
                    revocations: vec![],
                }),
                connections: Arc::clone(&v2_connections),
                delay: Duration::ZERO,
            },
        )
        .spawn();
    let client = bind_client(131, vec![addr_v2], client_config()).await;
    client
        .directory_view()
        .await
        .expect("legacy v2 directory fallback");
    client
        .directory_view()
        .await
        .expect("second legacy v2 directory fallback");
    assert_eq!(v2_connections.load(Ordering::SeqCst), 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);
    client.close().await;
    router_v2.shutdown().await.expect("shutdown v2 server");

    // Legacy v1 only: mux and legacy v2 Connect failures chain to v1.
    let manifest_v1 = signed_manifest(132, now);
    let endpoint_v1 = raw_endpoint(132, vec![ALPN_DIRECTORY]).await;
    let addr_v1 = endpoint_v1.addr();
    let v1_connections = Arc::new(AtomicUsize::new(0));
    let router_v1 = Router::builder(endpoint_v1)
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![manifest_v1.clone()]),
                connections: Arc::clone(&v1_connections),
            },
        )
        .spawn();
    let client = bind_client(133, vec![addr_v1], client_config()).await;
    client
        .directory_view()
        .await
        .expect("legacy v1 directory fallback");
    assert_eq!(v1_connections.load(Ordering::SeqCst), 1);
    client.close().await;
    router_v1.shutdown().await.expect("shutdown v1 server");
}

#[tokio::test]
async fn legacy_v1_fallback_propagates_state_errors() {
    let now = unix_ms_now().expect("clock");
    let manifest_v1 = signed_manifest(132, now);
    let endpoint_v1 = raw_endpoint(132, vec![ALPN_DIRECTORY]).await;
    let addr_v1 = endpoint_v1.addr();
    let v1_connections = Arc::new(AtomicUsize::new(0));
    let router_v1 = Router::builder(endpoint_v1)
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![manifest_v1]),
                connections: Arc::clone(&v1_connections),
            },
        )
        .spawn();
    let base = std::env::temp_dir().join(format!(
        "tensornet-iroh-v1-state-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&base).expect("temp dir");
    fs::set_permissions(&base, fs::Permissions::from_mode(0o700)).expect("chmod");
    let state = base.join("state");
    let store = Arc::new(Store::open(&state).expect("open store"));
    let client = IrohClient::bind_with_state(
        secret(133),
        client_config(),
        vec![addr_v1],
        Arc::clone(&store),
    )
    .await
    .expect("bind state client");
    // Block snapshot persistence so observing the valid v1 manifest fails.
    fs::create_dir(state.join("directory.snapshot")).expect("block snapshot");
    let error = client
        .directory_view()
        .await
        .expect_err("v1 state persistence failure");
    let message = error.to_string();
    assert!(matches!(error, NetError::Transport(_)), "{error:?}");
    assert!(
        message.contains("state persistence error: directory state persistence failed"),
        "{message}"
    );
    assert!(!message.contains("v1 fallback"), "{message}");
    assert_eq!(v1_connections.load(Ordering::SeqCst), 1);
    client.close().await;
    drop(client);
    drop(store);
    router_v1.shutdown().await.expect("shutdown v1 server");
    let _ = fs::remove_dir_all(Path::new(&base));
}

#[tokio::test]
async fn legacy_v2_post_connect_error_does_not_downgrade_to_v1() {
    // Endpoint accepts both legacy v2 and v1 ALPNs; v2 connects and returns a
    // wrong message kind. The client must surface the error without probing v1.
    let endpoint = raw_endpoint(134, vec![ALPN_DIRECTORY_V2, ALPN_DIRECTORY]).await;
    let addr = endpoint.addr();
    let v2_connections = Arc::new(AtomicUsize::new(0));
    let v1_connections = Arc::new(AtomicUsize::new(0));
    let now = unix_ms_now().expect("clock");
    let manifest_v1 = signed_manifest(134, now);
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY_V2,
            RawDirectoryV2Handler {
                message: DirectoryMessageV2::SyncRequest(DirectoryView::default()),
                connections: Arc::clone(&v2_connections),
                delay: Duration::ZERO,
            },
        )
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![manifest_v1]),
                connections: Arc::clone(&v1_connections),
            },
        )
        .spawn();
    let client = bind_client(135, vec![addr], client_config()).await;
    let error = client
        .directory_view()
        .await
        .expect_err("post-connect v2 protocol error must not downgrade to v1");
    assert!(matches!(error, NetError::Transport(_)), "got {error:?}");
    assert_eq!(v2_connections.load(Ordering::SeqCst), 1);
    assert_eq!(
        v1_connections.load(Ordering::SeqCst),
        0,
        "must not probe legacy v1 after a connected v2 exchange fails"
    );
    client.close().await;
    router.shutdown().await.expect("shutdown router");
}

struct BadMuxInferHandler {
    connections: Arc<AtomicUsize>,
}

impl std::fmt::Debug for BadMuxInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadMuxInferHandler")
    }
}

impl ProtocolHandler for BadMuxInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.connections.fetch_add(1, Ordering::SeqCst);
        let Ok((_send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_frame(&mut recv).await;
        connection.close(1u32.into(), b"bad mux response");
        Ok(())
    }
}

#[tokio::test]
async fn mux_post_connect_failure_does_not_fall_back_to_legacy_inference() {
    let endpoint = raw_endpoint(136, vec![ALPN_INFERENCE_MUX, ALPN_INFERENCE]).await;
    let addr = endpoint.addr();
    let mux_connections = Arc::new(AtomicUsize::new(0));
    let legacy_connections = Arc::new(AtomicUsize::new(0));
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE_MUX,
            BadMuxInferHandler {
                connections: Arc::clone(&mux_connections),
            },
        )
        .accept(
            ALPN_INFERENCE,
            LegacyInferHandler {
                worker: mock_worker(136),
                connections: Arc::clone(&legacy_connections),
                streaming: false,
            },
        )
        .spawn();
    let node_id = NodeId::new(*addr.id.as_bytes());
    let client = bind_client(137, vec![addr], client_config()).await;
    let error = client
        .infer(node_id, infer_request("post-connect-fail", 4))
        .await
        .expect_err("post-mux-connect failure must surface");
    assert!(matches!(error, NetError::Transport(_)), "got {error:?}");
    assert_eq!(mux_connections.load(Ordering::SeqCst), 1);
    assert_eq!(
        legacy_connections.load(Ordering::SeqCst),
        0,
        "must not downgrade to legacy inference after a mux connection succeeded"
    );
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 1);
    assert_eq!(stats.connections_reused_total, 0);
    client.close().await;
    router.shutdown().await.expect("shutdown router");
}

#[tokio::test]
async fn mux_connect_timeout_does_not_double_probe_legacy() {
    let blackhole = std::net::UdpSocket::bind(loopback()).expect("blackhole socket");
    let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
    let target = iroh::EndpointAddr::new(secret(138).public()).with_ip_addr(blackhole_addr);
    let target_id = NodeId::new(*target.id.as_bytes());
    let mut config = client_config();
    config.connect_timeout = Duration::from_secs(1);
    config.infer_timeout = Duration::from_secs(5);
    let client = bind_client(139, vec![target.clone()], config).await;
    let started = Instant::now();
    let error = client
        .infer(target_id, infer_request("blackhole", 4))
        .await
        .expect_err("blackhole connect must time out");
    let elapsed = started.elapsed();
    match error {
        NetError::Transport(message) => assert!(message.contains("timed out"), "{message}"),
        other => panic!("expected timeout transport error, got {other:?}"),
    }
    assert!(
        elapsed >= Duration::from_millis(700),
        "connect timeout should have been awaited, took {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(1_750),
        "connect timeout must not be followed by a legacy connect probe, took {elapsed:?}"
    );
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);
    client.close().await;
    drop(blackhole);
}

#[tokio::test]
async fn legacy_v2_exchange_timeout_does_not_downgrade_to_v1() {
    let endpoint = raw_endpoint(140, vec![ALPN_DIRECTORY_V2, ALPN_DIRECTORY]).await;
    let addr = endpoint.addr();
    let v2_connections = Arc::new(AtomicUsize::new(0));
    let v1_connections = Arc::new(AtomicUsize::new(0));
    let now = unix_ms_now().expect("clock");
    let manifest_v1 = signed_manifest(140, now);
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY_V2,
            RawDirectoryV2Handler {
                message: DirectoryMessageV2::SyncResponse(DirectoryView {
                    manifests: vec![manifest_v1.clone()],
                    revocations: vec![],
                }),
                connections: Arc::clone(&v2_connections),
                delay: Duration::from_millis(600),
            },
        )
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![manifest_v1]),
                connections: Arc::clone(&v1_connections),
            },
        )
        .spawn();
    let mut config = client_config();
    config.manifest_timeout = Duration::from_millis(150);
    config.directory_timeout = Duration::from_secs(5);
    let client = bind_client(141, vec![addr], config).await;
    let error = client
        .directory_view()
        .await
        .expect_err("legacy v2 exchange timeout must propagate");
    match error {
        NetError::Transport(message) => {
            assert!(message.contains("timed out"), "{message}");
        }
        other => panic!("expected timeout transport error, got {other:?}"),
    }
    assert_eq!(v2_connections.load(Ordering::SeqCst), 1);
    assert_eq!(
        v1_connections.load(Ordering::SeqCst),
        0,
        "legacy v2 exchange timeout must not downgrade to v1"
    );
    client.close().await;
    router.shutdown().await.expect("shutdown router");
}

#[tokio::test]
async fn closed_pool_directory_does_not_probe_legacy() {
    let endpoint = raw_endpoint(142, vec![ALPN_DIRECTORY]).await;
    let addr = endpoint.addr();
    let connections = Arc::new(AtomicUsize::new(0));
    let now = unix_ms_now().expect("clock");
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![signed_manifest(142, now)]),
                connections: Arc::clone(&connections),
            },
        )
        .spawn();
    let client = bind_client(143, vec![addr], client_config()).await;
    client.close().await;
    let error = client
        .directory_view()
        .await
        .expect_err("closed pool must fail directory acquire");
    match error {
        NetError::Transport(message) => {
            assert!(message.contains("connection pool is closed"), "{message}");
        }
        other => panic!("expected closed pool transport error, got {other:?}"),
    }
    assert_eq!(
        connections.load(Ordering::SeqCst),
        0,
        "closed pool must not fall back to unpooled legacy directory connect"
    );
    router.shutdown().await.expect("shutdown router");
}

#[tokio::test]
async fn full_pool_directory_does_not_probe_legacy() {
    // Occupy a one-entry pool with an active inference lease on node A, then
    // make a directory query to a legacy-v1-only raw server B: the directory
    // mux acquire must fail closed without probing B's legacy ALPN.
    let worker_a = mock_worker(144);
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    let node_a = start_service_node(
        144,
        Arc::new(GateService {
            inner: worker_a,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        server_config(),
    )
    .await;
    let now = unix_ms_now().expect("clock");
    let endpoint_b = raw_endpoint(145, vec![ALPN_DIRECTORY]).await;
    let addr_b = endpoint_b.addr();
    let legacy_connections = Arc::new(AtomicUsize::new(0));
    let router_b = Router::builder(endpoint_b)
        .accept(
            ALPN_DIRECTORY,
            RawDirectoryV1Handler {
                message: DirectoryMessage::ManifestResponse(vec![signed_manifest(145, now)]),
                connections: Arc::clone(&legacy_connections),
            },
        )
        .spawn();
    let config = client_config_with_pool(ConnectionPoolConfig {
        idle_timeout: Duration::from_secs(20),
        max_connections: 1,
    });
    let client = Arc::new(bind_client(146, vec![node_a.addr(), addr_b], config).await);
    let client_a = Arc::clone(&client);
    let node_a_id = node_a.node_id();
    let infer_task = tokio::spawn(async move {
        client_a
            .infer(node_a_id, infer_request("hold-pool", 4))
            .await
    });
    tokio::time::timeout(Duration::from_secs(5), entered.acquire())
        .await
        .expect("node A service entered")
        .expect("entered semaphore open")
        .forget();
    wait_metrics(&node_a, "active inference occupies pool", |m| {
        m.inference_active == 1 && m.connections_active == 1
    })
    .await;

    let error = client
        .directory_view()
        .await
        .expect_err("directory acquire must fail closed on full active pool");
    match error {
        NetError::Transport(message) => {
            assert!(
                message.contains("connection pool is full of active connections"),
                "{message}"
            );
        }
        other => panic!("expected pool-full transport error, got {other:?}"),
    }
    assert_eq!(
        legacy_connections.load(Ordering::SeqCst),
        0,
        "pool-full directory failure must not probe legacy directory ALPN"
    );
    assert_eq!(
        node_a.metrics().connections_accepted_total,
        1,
        "directory pool-full must not open extra mux connections either"
    );
    release.add_permits(1);
    let response = infer_task
        .await
        .expect("join infer")
        .expect("infer response");
    assert!(!response.output.is_empty());
    client.close().await;
    wait_metrics(&node_a, "closed", |m| m.connections_active == 0).await;
    router_b.shutdown().await.expect("shutdown legacy B");
    node_a.shutdown().await.expect("shutdown node A");
}
