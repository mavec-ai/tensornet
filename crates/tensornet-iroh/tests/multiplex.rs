//! Integration tests for M4-E-2 multiplexed server connections (raw mux ALPNs).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use iroh::endpoint::{Connection, RecvStream, SendStream, presets};
use iroh::{Endpoint, RelayMode};
use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile, GenerateRequest, RequestId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, EngineError, Generation, MockEngine, mock_model};
use tensornet_iroh::{
    ALPN_DIRECTORY_MUX, ALPN_INFERENCE, ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM_MUX, AbuseConfig,
    EndpointOptions, IrohNode, IrohServerConfig, RateLimitConfig, ServerMetricsSnapshot,
    TokenBucketConfig,
    directory::{DirectoryMessageV2, read_directory_v2_frame, write_directory_v2_frame},
};
use tensornet_net::{
    DeltaSender, DirectoryView, InferRequest, InferResponse, NetError, NodeService, RemoteError,
    RemoteErrorCode, WireBody, WireFrame, read_frame, write_frame,
};
use tensornet_node::Worker;
use tokio::sync::Notify;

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

fn token_bucket(burst: u32, refill_ms: u64) -> TokenBucketConfig {
    TokenBucketConfig {
        burst,
        refill_interval: Duration::from_millis(refill_ms),
    }
}

fn high_rate() -> RateLimitConfig {
    RateLimitConfig {
        ip: token_bucket(64, 60_000),
        key: token_bucket(64, 60_000),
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

fn custom_worker(seed: u8, engine: Arc<dyn Engine>) -> Arc<Worker> {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    Arc::new(Worker::new(identity, engine, device()))
}

/// Engine that returns a deterministic large output to force terminal-frame
/// QUIC flow control blocking in server write-timeout/stop tests.
struct LargeOutputEngine {
    output_bytes: usize,
}

#[async_trait]
impl Engine for LargeOutputEngine {
    fn engine_digest(&self) -> [u8; 32] {
        [0x5a; 32]
    }

    fn models(&self) -> Vec<tensornet_core::ModelProfile> {
        vec![mock_model()]
    }

    async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
        Ok(Generation {
            text: "z".repeat(self.output_bytes),
            prompt_tokens: 1,
            completion_tokens: 1,
        })
    }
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

async fn raw_endpoint(seed: u8) -> Endpoint {
    Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(Vec::new())
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(loopback())
        .expect("valid bind addr")
        .bind()
        .await
        .expect("bind raw endpoint")
}

async fn connect_mux(seed: u8, node: &IrohNode, alpn: &[u8]) -> (Endpoint, Connection) {
    let raw = raw_endpoint(seed).await;
    let connection = raw.connect(node.addr(), alpn).await.expect("connect mux");
    (raw, connection)
}

async fn open_infer_stream(
    connection: &Connection,
    request: &InferRequest,
) -> (SendStream, RecvStream) {
    let (mut send, recv) = connection.open_bi().await.expect("open bi");
    write_frame(
        &mut send,
        &WireFrame::new(WireBody::Request(request.clone())),
    )
    .await
    .expect("write request");
    let _ = send.finish();
    (send, recv)
}

async fn read_terminal(recv: &mut RecvStream) -> WireFrame {
    tokio::time::timeout(Duration::from_secs(10), read_frame(recv))
        .await
        .expect("terminal timeout")
        .expect("read frame")
        .expect("terminal frame")
}

/// Opens one stream, writes a truncated frame (no terminal possible), and
/// waits for the server to end it without a terminal frame.
async fn send_malformed_stream(connection: &Connection) {
    let (mut send, mut recv) = connection.open_bi().await.expect("open malformed stream");
    send.write_all(&[0, 0, 0, 10, 0, 2])
        .await
        .expect("write partial frame");
    let _ = send.finish();
    let result = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("malformed stream read timeout");
    assert!(
        matches!(result, Ok(None) | Err(_)),
        "malformed stream must end without a terminal frame: {result:?}"
    );
}

async fn mux_infer(connection: &Connection, request: InferRequest) -> WireFrame {
    let (_send, mut recv) = open_infer_stream(connection, &request).await;
    let frame = read_terminal(&mut recv).await;
    match &frame.body {
        WireBody::Response(response) => assert_eq!(response.request_id, request.request_id),
        WireBody::Error(remote) => {
            assert_eq!(remote.request_id, Some(request.request_id));
        }
        other => panic!("unexpected frame {other:?}"),
    }
    frame
}

fn expect_response(frame: WireFrame) -> InferResponse {
    match frame.body {
        WireBody::Response(response) => *response,
        other => panic!("expected response, got {other:?}"),
    }
}

async fn mux_stream_infer(connection: &Connection, request: InferRequest) -> InferResponse {
    let (_send, mut recv) = open_infer_stream(connection, &request).await;
    let mut assembled = String::new();
    loop {
        let frame = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv))
            .await
            .expect("stream frame timeout")
            .expect("read frame")
            .expect("frame");
        match frame.body {
            WireBody::StreamChunk(chunk) => {
                assert_eq!(chunk.request_id, request.request_id);
                assembled.push_str(&chunk.delta);
            }
            WireBody::Response(response) => {
                assert_eq!(response.request_id, request.request_id);
                assert_eq!(assembled, response.output);
                return *response;
            }
            WireBody::Error(remote) => panic!("stream failed: {remote:?}"),
            other => panic!("unexpected streaming frame {other:?}"),
        }
    }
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

struct PanicOrBlockService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl NodeService for PanicOrBlockService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        if request
            .messages
            .iter()
            .any(|message| message.content == "panic")
        {
            panic!("synthetic service panic");
        }
        self.entered.notify_one();
        self.release.notified().await;
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        if request
            .messages
            .iter()
            .any(|message| message.content == "panic")
        {
            panic!("synthetic service panic");
        }
        self.entered.notify_one();
        self.release.notified().await;
        self.inner.handle_infer_stream(request, deltas).await
    }
}

struct DeltaBurstService {
    inner: Arc<Worker>,
    entered: Arc<Notify>,
    dropped: Arc<Notify>,
    hold_entered: Arc<Notify>,
    hold_release: Arc<Notify>,
}

fn is_burst(request: &InferRequest) -> bool {
    request
        .messages
        .iter()
        .any(|message| message.content == "burst")
}

#[async_trait]
impl NodeService for DeltaBurstService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.inner.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let prompt_is_hold = request
            .messages
            .iter()
            .any(|message| message.content == "hold");
        if prompt_is_hold {
            self.hold_entered.notify_one();
            self.hold_release.notified().await;
            return self.inner.handle_infer_stream(request, deltas).await;
        }
        if !is_burst(&request) {
            return self.inner.handle_infer_stream(request, deltas).await;
        }
        let _dropped = NotifyOnDrop(Arc::clone(&self.dropped));
        self.entered.notify_one();
        let piece = "x".repeat(64 * 1024);
        for _ in 0..80 {
            if deltas.send(piece.clone()).await.is_err() {
                return Err(NetError::Handler("stream cancelled".to_owned()));
            }
        }
        Err(NetError::Handler("burst finished".to_owned()))
    }
}

#[tokio::test]
async fn mux_inference_reuses_connection_for_sequential_and_concurrent_streams() {
    let node = start_worker_node(40, server_config()).await;
    let (raw, connection) = connect_mux(41, &node, ALPN_INFERENCE_MUX).await;

    let first = expect_response(mux_infer(&connection, infer_request("first", 4)).await);
    let second = expect_response(mux_infer(&connection, infer_request("second", 4)).await);
    assert!(!first.output.is_empty() && !second.output.is_empty());

    // Two concurrently open streams on the same connection.
    let req_a = infer_request("concurrent-a", 4);
    let req_b = infer_request("concurrent-b", 4);
    let (_send_a, mut recv_a) = open_infer_stream(&connection, &req_a).await;
    let (_send_b, mut recv_b) = open_infer_stream(&connection, &req_b).await;
    let frame_a = read_terminal(&mut recv_a).await;
    let frame_b = read_terminal(&mut recv_b).await;
    assert!(!expect_response(frame_a).output.is_empty());
    assert!(!expect_response(frame_b).output.is_empty());

    let snapshot = wait_metrics(&node, "mux sequential+concurrent", |m| {
        m.inference_responses_total == 4 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 4);
    assert_eq!(snapshot.inference_started_total, 4);
    assert_eq!(snapshot.connections_active, 1);

    connection.close(0u32.into(), b"done");
    raw.close().await;
    wait_metrics(&node, "connection closed", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_streaming_reuses_connection_and_idle_timeout_closes() {
    let mut config = server_config();
    config.connection_idle_timeout = Duration::from_millis(800);
    let node = start_worker_node(42, config).await;
    let (raw, connection) = connect_mux(43, &node, ALPN_INFERENCE_STREAM_MUX).await;

    let first = mux_stream_infer(&connection, infer_request("stream-one", 4)).await;
    let second = mux_stream_infer(&connection, infer_request("stream-two", 4)).await;
    assert!(!first.output.is_empty() && !second.output.is_empty());

    let snapshot = wait_metrics(&node, "streaming mux responses", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.connections_idle_closed_total, 0);

    tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("server must close idle mux connection");
    let snapshot = wait_metrics(&node, "idle closed", |m| {
        m.connections_active == 0 && m.connections_idle_closed_total == 1
    })
    .await;
    assert_eq!(snapshot.streams_active, 0);
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_active_stream_prevents_idle_close_and_timer_restarts_after_completion() {
    let worker = mock_worker(44);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.connection_idle_timeout = Duration::from_millis(150);
    let node = start_service_node(
        44,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(45, &node, ALPN_INFERENCE_MUX).await;
    let (_send, mut recv) = open_infer_stream(&connection, &infer_request("blocked", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("service entered");
    tokio::time::sleep(Duration::from_millis(350)).await;
    let snapshot = node.metrics();
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.connections_idle_closed_total, 0);
    assert_eq!(snapshot.streams_active, 1);
    assert_eq!(snapshot.inference_active, 1);

    release.notify_one();
    let frame = read_terminal(&mut recv).await;
    assert!(!expect_response(frame).output.is_empty());
    tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("idle timer restarts after stream completion");
    wait_metrics(&node, "idle closed after completion", |m| {
        m.connections_active == 0 && m.connections_idle_closed_total == 1
    })
    .await;
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_max_concurrent_streams_enforces_backpressure() {
    let worker = mock_worker(46);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.max_concurrent_streams = 1;
    let node = start_service_node(
        46,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(47, &node, ALPN_INFERENCE_MUX).await;
    let (_send1, mut recv1) = open_infer_stream(&connection, &infer_request("first", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("first service entered");

    let second_connection = connection.clone();
    let second_open = tokio::spawn(async move {
        second_connection
            .open_bi()
            .await
            .expect("second open succeeds after release")
    });
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(
        !second_open.is_finished(),
        "second open_bi must block at the server stream cap"
    );
    let snapshot = node.metrics();
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 1);
    assert_eq!(snapshot.streams_active, 1);
    assert_eq!(snapshot.inference_started_total, 1);

    release.notify_one();
    assert!(
        !expect_response(read_terminal(&mut recv1).await)
            .output
            .is_empty()
    );
    let (mut send2, mut recv2) = tokio::time::timeout(Duration::from_secs(5), second_open)
        .await
        .expect("second open unblocks")
        .expect("join");
    let request2 = infer_request("second", 4);
    write_frame(&mut send2, &WireFrame::new(WireBody::Request(request2)))
        .await
        .expect("write second request");
    let _ = send2.finish();
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("second service entered");
    release.notify_one();
    assert!(
        !expect_response(read_terminal(&mut recv2).await)
            .output
            .is_empty()
    );

    let snapshot = wait_metrics(&node, "both streams completed", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.connections_accepted_total, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    wait_metrics(&node, "connection closed", |m| m.connections_active == 0).await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_malformed_stream_is_stream_scoped_and_sibling_survives() {
    let worker = mock_worker(48);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let node = start_service_node(
        48,
        Arc::new(BlockingService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        server_config(),
    )
    .await;
    let (raw, connection) = connect_mux(49, &node, ALPN_INFERENCE_MUX).await;
    let (_send, mut recv) = open_infer_stream(&connection, &infer_request("blocked", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("service entered");

    // A single malformed stream is stream-scoped and does not disturb the
    // blocked sibling or the connection.
    send_malformed_stream(&connection).await;
    wait_metrics(
        &node,
        "malformed sibling did not kill blocked stream",
        |m| {
            m.streams_active == 1
                && m.inference_active == 1
                && m.connections_active == 1
                && m.inference_aborted_by_client_total == 0
        },
    )
    .await;

    release.notify_one();
    assert!(
        !expect_response(read_terminal(&mut recv).await)
            .output
            .is_empty()
    );
    wait_metrics(&node, "blocked sibling completed", |m| {
        m.inference_responses_total == 1 && m.streams_active == 0
    })
    .await;
    // A malformed stream does not consume a malformed-churn strike after a
    // decoded frame resets the counter; the sibling response decoded frame reset it.
    release.notify_one();
    let second = expect_response(mux_infer(&connection, infer_request("after-malformed", 4)).await);
    assert!(!second.output.is_empty());
    let snapshot = wait_metrics(&node, "connection still serves", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0 && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_malformed_churn_limit_closes_connection_and_settles_blocked_sibling() {
    let worker = mock_worker(70);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let node = start_service_node(
        70,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(71, &node, ALPN_INFERENCE_MUX).await;
    let (_send_hang, _recv_hang) = open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("hang entered");
    wait_metrics(&node, "hang active before churn", |m| {
        m.inference_active == 1 && m.streams_active == 1 && m.inference_started_total == 1
    })
    .await;

    // Eight consecutive malformed streams (the hang request decoded and reset
    // the counter to zero) close the connection with protocol error code 1.
    for index in 0..8 {
        send_malformed_stream(&connection).await;
        if index < 7 {
            assert!(
                connection.close_reason().is_none(),
                "connection closed before the 8th consecutive malformed stream"
            );
        }
    }
    let closed = tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("churn limit must close connection");
    match closed {
        iroh::endpoint::ConnectionError::ApplicationClosed(close) => {
            assert_eq!(close.error_code.into_inner(), 1);
            assert_eq!(&close.reason[..], b"protocol error");
        }
        other => panic!("expected protocol-error application close, got {other:?}"),
    }
    // The blocked sibling is abort-settled and its abort budget is consumed.
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("blocked sibling service dropped on churn close");
    let snapshot = wait_metrics(&node, "churn close accounting", |m| {
        m.connections_active == 0
            && m.streams_active == 0
            && m.inference_active == 0
            && m.inference_aborted_by_client_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(
        snapshot.inference_started_total,
        snapshot.inference_responses_total
            + snapshot.inference_aborted_by_client_total
            + snapshot.inference_write_failed_total
    );
    raw.close().await;

    let raw = raw_endpoint(71).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_MUX)
        .await
        .expect("reconnect after churn close");
    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    wait_metrics(&node, "churn budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_malformed_counter_resets_on_decoded_frame() {
    let node = start_worker_node(72, server_config()).await;
    let (raw, connection) = connect_mux(73, &node, ALPN_INFERENCE_MUX).await;

    // Seven consecutive malformed streams keep the connection open.
    for _ in 0..7 {
        send_malformed_stream(&connection).await;
    }
    assert!(connection.close_reason().is_none());

    // A successfully decoded request resets the consecutive counter.
    let response = expect_response(mux_infer(&connection, infer_request("reset", 4)).await);
    assert!(!response.output.is_empty());

    // Seven more malformed streams must not close the connection because the
    // counter restarted at zero after the decoded request.
    for _ in 0..7 {
        send_malformed_stream(&connection).await;
    }
    assert!(
        connection.close_reason().is_none(),
        "counter must reset after a successfully decoded frame"
    );

    // The 8th consecutive malformed stream closes with protocol error code 1.
    send_malformed_stream(&connection).await;
    let closed = tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("8th consecutive malformed stream must close connection");
    match closed {
        iroh::endpoint::ConnectionError::ApplicationClosed(close) => {
            assert_eq!(close.error_code.into_inner(), 1);
            assert_eq!(&close.reason[..], b"protocol error");
        }
        other => panic!("expected protocol-error application close, got {other:?}"),
    }
    wait_metrics(&node, "reset-counter close cleanup", |m| {
        m.connections_active == 0 && m.streams_active == 0 && m.inference_responses_total == 1
    })
    .await;
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_service_panic_closes_connection_code_5_and_settles_accounting() {
    let worker = mock_worker(50);
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(2, 60_000),
    };
    let node = start_service_node(
        50,
        Arc::new(PanicOrBlockService {
            inner: worker,
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(51, &node, ALPN_INFERENCE_MUX).await;
    let (_send_hang, recv_hang) = open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("hang service entered");
    let (_send_panic, mut recv_panic) =
        open_infer_stream(&connection, &infer_request("panic", 4)).await;
    let panic_result = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv_panic))
        .await
        .expect("panic stream ends");
    assert!(
        matches!(panic_result, Ok(None) | Err(_)),
        "panicking stream cannot produce a response: {panic_result:?}"
    );
    let closed = tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("panic must close connection");
    match closed {
        iroh::endpoint::ConnectionError::ApplicationClosed(close) => {
            assert_eq!(close.error_code.into_inner(), 5);
            assert_eq!(&close.reason[..], b"internal error");
        }
        other => panic!("expected application close code 5, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "panic accounting", |m| {
        m.connections_active == 0 && m.streams_active == 0 && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 2);
    assert_eq!(
        snapshot.inference_started_total,
        snapshot.inference_responses_total
            + snapshot.inference_aborted_by_client_total
            + snapshot.inference_write_failed_total
    );
    let _ = recv_hang; // dropped below
    raw.close().await;

    // The two aborted requests consumed the key abort budget: a fresh connection
    // from the same endpoint key is rejected at the abort-budget gate.
    let raw = raw_endpoint(51).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_MUX)
        .await
        .expect("reconnect after panic");
    let error = mux_infer(&connection, infer_request("blocked-by-budget", 4)).await;
    match error.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget error, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_stalled_reader_writer_timeout_resets_stream_and_reclaims_credit() {
    let burst_entered = Arc::new(Notify::new());
    let burst_dropped = Arc::new(Notify::new());
    let hold_entered = Arc::new(Notify::new());
    let hold_release = Arc::new(Notify::new());
    let mut config = server_config();
    config.io_timeout = Duration::from_millis(200);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(2, 60_000),
    };
    let node = start_service_node(
        52,
        Arc::new(DeltaBurstService {
            inner: mock_worker(52),
            entered: Arc::clone(&burst_entered),
            dropped: Arc::clone(&burst_dropped),
            hold_entered: Arc::clone(&hold_entered),
            hold_release: Arc::clone(&hold_release),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(53, &node, ALPN_INFERENCE_STREAM_MUX).await;

    // Active sibling holds one abort-budget token while waiting.
    let (_hold_send, mut hold_recv) =
        open_infer_stream(&connection, &infer_request("hold", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), hold_entered.notified())
        .await
        .expect("hold sibling entered");

    // The burst stream's reader never reads or stops, forcing a writer timeout.
    let (_send_burst, mut recv_burst) =
        open_infer_stream(&connection, &infer_request("burst", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), burst_entered.notified())
        .await
        .expect("burst service entered");
    tokio::time::timeout(Duration::from_secs(10), burst_dropped.notified())
        .await
        .expect("writer timeout must drop burst service promptly");
    let snapshot = wait_metrics(&node, "stalled writer timeout", |m| {
        m.inference_started_total == 2
            && m.inference_write_failed_total == 1
            && m.inference_active == 1
    })
    .await;
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    assert_eq!(snapshot.streams_active, 1, "only hold sibling remains");
    assert_eq!(snapshot.connections_active, 1);

    // The hold sibling owns one budget token and the writer failure consumed
    // the other: a fresh stream is rejected before service starts.
    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "budget probe rejected", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);

    // The abandoned burst stream was RESET (not gracefully finished): draining
    // buffered chunks on the client ends in an error, never a terminal frame.
    let drain_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let remaining = drain_deadline.saturating_duration_since(tokio::time::Instant::now());
        assert!(!remaining.is_zero(), "burst stream was not reset");
        match tokio::time::timeout(remaining, read_frame(&mut recv_burst)).await {
            Ok(Err(_)) => break,
            Ok(Ok(Some(frame))) => match frame.body {
                WireBody::StreamChunk(_) => {}
                other => panic!("reset stream must not deliver a terminal frame: {other:?}"),
            },
            Ok(Ok(None)) => panic!("reset stream must not end with graceful EOF"),
            Err(_) => panic!("timed out waiting for reset stream"),
        }
    }
    drop(recv_burst);

    // Sibling survives the reset, completes, and refunds one budget token; a
    // later stream on the same connection then succeeds (credit reclaimed).
    hold_release.notify_one();
    let mut assembled = String::new();
    loop {
        let frame = read_terminal(&mut hold_recv).await;
        match frame.body {
            WireBody::StreamChunk(chunk) => assembled.push_str(&chunk.delta),
            WireBody::Response(response) => {
                assert_eq!(assembled, response.output);
                assert!(!response.output.is_empty());
                break;
            }
            other => panic!("unexpected hold sibling frame: {other:?}"),
        }
    }
    let snapshot = wait_metrics(&node, "hold sibling completed", |m| {
        m.inference_responses_total == 1 && m.inference_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_write_failed_total, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);

    let after = mux_stream_infer(&connection, infer_request("after-reset", 4)).await;
    assert!(!after.output.is_empty());
    let snapshot = wait_metrics(&node, "stream after reset completed", |m| {
        m.inference_responses_total == 2 && m.inference_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 3);
    assert_eq!(snapshot.inference_write_failed_total, 1);
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_stream_and_non_stream_stop_cancels_service_and_siblings_survive() {
    // Non-stream mux stream cancellation.
    let worker = mock_worker(54);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(2, 60_000),
    };
    let node = start_service_node(
        54,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(55, &node, ALPN_INFERENCE_MUX).await;
    let (_send_hang, mut recv_hang) =
        open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("hang entered");
    let sibling = expect_response(mux_infer(&connection, infer_request("sibling", 4)).await);
    assert!(!sibling.output.is_empty());
    recv_hang.stop(0u32.into()).expect("stop hang recv");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("non-stream stop drops service promptly");
    let snapshot = wait_metrics(&node, "non-stream stream stop", |m| {
        m.inference_active == 0 && m.streams_active == 0 && m.inference_aborted_by_client_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    // Second stopped request consumes the remaining key abort-budget token.
    let (_send_hang2, mut recv_hang2) =
        open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("second hang entered");
    recv_hang2.stop(0u32.into()).expect("stop second hang recv");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("second non-stream stop drops service promptly");
    wait_metrics(&node, "second non-stream stop", |m| {
        m.inference_aborted_by_client_total == 2 && m.inference_active == 0
    })
    .await;
    // Budget exhaustion proves both stopped requests consumed their reservations
    // instead of refunding them; the connection itself stays open and serves
    // structured terminal errors.
    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "non-stream budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 3);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 2);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");

    // Streaming mux stream cancellation.
    let worker = mock_worker(56);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(2, 60_000),
    };
    let node = start_service_node(
        56,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(57, &node, ALPN_INFERENCE_STREAM_MUX).await;
    let (_send_hang, mut recv_hang) =
        open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("stream hang entered");
    let sibling = mux_stream_infer(&connection, infer_request("stream-sibling", 4)).await;
    assert!(!sibling.output.is_empty());
    recv_hang.stop(0u32.into()).expect("stop stream hang recv");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("stream stop drops service promptly");
    let snapshot = wait_metrics(&node, "stream stop cancel", |m| {
        m.inference_active == 0 && m.streams_active == 0 && m.inference_aborted_by_client_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    let (_send_hang2, mut recv_hang2) =
        open_infer_stream(&connection, &infer_request("hang", 4)).await;
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("second stream hang entered");
    recv_hang2
        .stop(0u32.into())
        .expect("stop second stream hang recv");
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("second stream stop drops service promptly");
    wait_metrics(&node, "second stream stop", |m| {
        m.inference_aborted_by_client_total == 2 && m.inference_active == 0
    })
    .await;
    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    let snapshot = wait_metrics(&node, "stream budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 3);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 2);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn legacy_alpn_stays_single_stream_and_closes_after_close_grace() {
    let mut config = server_config();
    config.close_grace = Duration::from_millis(150);
    let node = start_worker_node(58, config).await;
    let (raw, connection) = connect_mux(59, &node, ALPN_INFERENCE).await;
    let response = expect_response(mux_infer(&connection, infer_request("legacy", 4)).await);
    assert!(!response.output.is_empty());
    // Legacy server closes the connection after close_grace even if the client
    // keeps it open.
    tokio::time::timeout(Duration::from_secs(5), connection.closed())
        .await
        .expect("legacy server must close after close_grace");
    let snapshot = wait_metrics(&node, "legacy closed", |m| m.connections_active == 0).await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_idle_closed_total, 0);
    assert_eq!(snapshot.streams_accepted_total, 1);
    assert_eq!(snapshot.inference_responses_total, 1);
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn public_mux_alpn_is_not_accepted_by_mesh_and_vice_versa() {
    // Mesh/public isolation for mux ALPNs is covered in mesh.rs; here assert a
    // public node rejects a mesh mux ALPN at connect time.
    let node = start_worker_node(60, server_config()).await;
    let raw = raw_endpoint(61).await;
    let result = raw
        .connect(node.addr(), tensornet_iroh::ALPN_DIRECTORY_MESH_MUX)
        .await;
    assert!(result.is_err(), "public node must reject mesh mux ALPN");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct ErrorService;

#[async_trait]
impl NodeService for ErrorService {
    async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
        Err(NetError::Handler("synthetic handler failure".to_owned()))
    }

    async fn infer_stream(
        &self,
        _request: InferRequest,
        _deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        Err(NetError::Handler(
            "synthetic stream handler failure".to_owned(),
        ))
    }
}

#[tokio::test]
async fn mux_directory_v2_serves_repeated_sync_requests_on_one_connection() {
    let node = start_worker_node(62, server_config()).await;
    let (raw, connection) = connect_mux(63, &node, ALPN_DIRECTORY_MUX).await;
    for _ in 0..2 {
        let (mut send, mut recv) = connection.open_bi().await.expect("open dir bi");
        let offers = DirectoryView {
            manifests: Vec::new(),
            revocations: Vec::new(),
        };
        write_directory_v2_frame(&mut send, &DirectoryMessageV2::SyncRequest(offers))
            .await
            .expect("write dir request");
        let _ = send.finish();
        let response =
            tokio::time::timeout(Duration::from_secs(10), read_directory_v2_frame(&mut recv))
                .await
                .expect("dir timeout")
                .expect("dir read")
                .expect("dir frame");
        match response {
            DirectoryMessageV2::SyncResponse(view) => assert!(!view.manifests.is_empty()),
            other => panic!("unexpected directory response: {other:?}"),
        }
    }
    let snapshot = wait_metrics(&node, "mux directory metrics", |m| {
        m.directory_started_total == 2 && m.directory_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_wrong_kind_request_returns_invalid_request_and_keeps_connection() {
    let node = start_worker_node(64, server_config()).await;
    let (raw, connection) = connect_mux(65, &node, ALPN_INFERENCE_MUX).await;
    let (mut send, mut recv) = connection.open_bi().await.expect("open wrong-kind bi");
    let bogus = WireFrame::new(WireBody::Error(RemoteError::new(
        None,
        RemoteErrorCode::InvalidRequest,
        "not a request",
    )));
    write_frame(&mut send, &bogus)
        .await
        .expect("write wrong kind");
    let _ = send.finish();
    let response = read_terminal(&mut recv).await;
    match response.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
            assert_eq!(remote.message, "expected an inference request frame");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected invalid request error, got {other:?}"),
    }
    // The connection stays usable for a valid request.
    let valid = expect_response(mux_infer(&connection, infer_request("valid", 4)).await);
    assert!(!valid.output.is_empty());
    let snapshot = wait_metrics(&node, "wrong kind metrics", |m| {
        m.inference_responses_total == 1 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.inference_started_total, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_delivered_service_errors_refund_abort_budget() {
    let mut config = server_config();
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let node = start_service_node(66, Arc::new(ErrorService), config).await;
    let (raw, connection) = connect_mux(67, &node, ALPN_INFERENCE_MUX).await;
    for _ in 0..2 {
        let response = mux_infer(&connection, infer_request("error", 4)).await;
        match response.body {
            WireBody::Error(remote) => {
                assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
                assert_eq!(remote.message, "synthetic handler failure");
            }
            other => panic!("expected handler error frame, got {other:?}"),
        }
    }
    let snapshot = wait_metrics(&node, "delivered error metrics", |m| {
        m.inference_responses_total == 2 && m.inference_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 2);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    assert_eq!(snapshot.connections_accepted_total, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_server_rejects_client_unidirectional_streams() {
    let node = start_worker_node(74, server_config()).await;
    let (raw, connection) = connect_mux(75, &node, ALPN_INFERENCE_MUX).await;
    let open_uni = tokio::time::timeout(Duration::from_millis(300), connection.open_uni()).await;
    assert!(
        open_uni.is_err(),
        "server must advertise max_concurrent_uni_streams=0"
    );
    let response = expect_response(mux_infer(&connection, infer_request("bidi-works", 4)).await);
    assert!(!response.output.is_empty());
    assert_eq!(node.metrics().connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_request_timeout_emits_generation_failed_and_keeps_connection() {
    let worker = mock_worker(76);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_millis(150);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let node = start_service_node(
        76,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(77, &node, ALPN_INFERENCE_MUX).await;
    let request = infer_request("hang", 4);
    let request_id = request.request_id.clone();
    let (_send, mut recv) = open_infer_stream(&connection, &request).await;
    let frame = read_terminal(&mut recv).await;
    match frame.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert_eq!(remote.message, "inference request timed out");
            assert_eq!(remote.request_id, Some(request_id));
        }
        other => panic!("expected timeout error frame, got {other:?}"),
    }
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("timed-out service must be dropped");
    let snapshot = wait_metrics(&node, "mux non-stream timeout", |m| {
        m.inference_timed_out_total == 1
            && m.inference_responses_total == 1
            && m.inference_active == 0
            && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    // Timeout consumes abort budget; the connection still serves structured
    // terminal errors from the same endpoint key.
    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    wait_metrics(&node, "timeout budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_streaming_request_timeout_emits_terminal_and_keeps_connection() {
    let worker = mock_worker(78);
    let entered = Arc::new(Notify::new());
    let dropped = Arc::new(Notify::new());
    let mut config = server_config();
    config.request_timeout = Duration::from_millis(150);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let node = start_service_node(
        78,
        Arc::new(ToggleHangService {
            inner: worker,
            entered: Arc::clone(&entered),
            dropped: Arc::clone(&dropped),
        }),
        config,
    )
    .await;
    let (raw, connection) = connect_mux(79, &node, ALPN_INFERENCE_STREAM_MUX).await;
    let request = infer_request("hang", 4);
    let request_id = request.request_id.clone();
    let (_send, mut recv) = open_infer_stream(&connection, &request).await;
    let frame = read_terminal(&mut recv).await;
    match frame.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::GenerationFailed);
            assert_eq!(remote.message, "inference request timed out");
            assert_eq!(remote.request_id, Some(request_id));
        }
        other => panic!("expected streaming timeout error frame, got {other:?}"),
    }
    tokio::time::timeout(Duration::from_secs(5), dropped.notified())
        .await
        .expect("timed-out stream service must be dropped");
    let snapshot = wait_metrics(&node, "mux streaming timeout", |m| {
        m.inference_timed_out_total == 1
            && m.inference_responses_total == 1
            && m.inference_active == 0
            && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    wait_metrics(&node, "stream timeout budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_terminal_write_timeout_classifies_write_failed_and_keeps_connection() {
    let mut config = server_config();
    config.io_timeout = Duration::from_millis(300);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let service = custom_worker(
        80,
        Arc::new(LargeOutputEngine {
            output_bytes: 1_900_000,
        }),
    );
    let node = IrohNode::start(secret(80), config, service, mock_worker(80))
        .await
        .expect("start large-output node");
    let (raw, connection) = connect_mux(81, &node, ALPN_INFERENCE_MUX).await;
    let (_send, _recv) = open_infer_stream(&connection, &infer_request("huge", 4)).await;
    // Never read the 1.9 MB terminal response: it exceeds the QUIC stream
    // window, so the terminal write times out and resets only that stream.
    let snapshot = wait_metrics(&node, "terminal write timeout", |m| {
        m.inference_write_failed_total == 1 && m.inference_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_aborted_by_client_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    wait_metrics(&node, "terminal timeout budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    drop(_recv);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mux_terminal_write_stopped_classifies_client_abort_and_keeps_connection() {
    let mut config = server_config();
    config.io_timeout = Duration::from_secs(5);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.inference_rate = high_rate();
    config.abuse.abort_budget = RateLimitConfig {
        ip: token_bucket(8, 60_000),
        key: token_bucket(1, 60_000),
    };
    let service = custom_worker(
        82,
        Arc::new(LargeOutputEngine {
            output_bytes: 1_900_000,
        }),
    );
    let node = IrohNode::start(secret(82), config, service, mock_worker(82))
        .await
        .expect("start large-output node");
    let (raw, connection) = connect_mux(83, &node, ALPN_INFERENCE_MUX).await;
    let (_send, mut recv) = open_infer_stream(&connection, &infer_request("huge", 4)).await;
    wait_metrics(&node, "huge terminal write started", |m| {
        m.inference_started_total == 1 && m.inference_active == 1
    })
    .await;
    // Let the service finish and the handler block writing the large terminal
    // frame, then stop receiving: the terminal write observes STOP_SENDING and
    // classifies the request as client-aborted (not write-failed).
    tokio::time::sleep(Duration::from_millis(150)).await;
    recv.stop(0u32.into()).expect("stop huge recv");
    let snapshot = wait_metrics(&node, "terminal write stopped", |m| {
        m.inference_aborted_by_client_total == 1 && m.inference_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 0);
    assert_eq!(snapshot.inference_write_failed_total, 0);
    assert_eq!(snapshot.inference_timed_out_total, 0);
    assert_eq!(snapshot.connections_active, 1);

    let probe = mux_infer(&connection, infer_request("budget-probe", 4)).await;
    match probe.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference abort budget exhausted");
        }
        other => panic!("expected abort-budget rejection, got {other:?}"),
    }
    wait_metrics(&node, "terminal stop budget consumed", |m| {
        m.inference_abort_budget_rejected_total == 1
    })
    .await;
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}
