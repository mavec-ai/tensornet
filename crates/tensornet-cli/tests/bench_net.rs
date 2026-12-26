#![cfg(unix)]
//! End-to-end tests for `tensornet bench-net` against a mock P2P server with
//! default abuse controls (including overload retries and signed receipts).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensornet_iroh::{EndpointAddr, SecretKey, encode_peer_ticket};

struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn shutdown(mut self) {
        if let Some(mut child) = self.child.take() {
            let status = Command::new("kill")
                .arg("-INT")
                .arg(child.id().to_string())
                .status();
            if let Ok(status) = status
                && status.success()
            {
                let deadline = Instant::now() + Duration::from_secs(10);
                loop {
                    if let Ok(Some(_)) = child.try_wait() {
                        return;
                    }
                    if Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn unique_log_path() -> PathBuf {
    let unique = format!(
        "tensornet-cli-bench-net-{}-{}.log",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    );
    std::env::temp_dir().join(unique)
}

fn find_token<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.split_whitespace()
        .find(|word| word.starts_with(prefix))
        .unwrap_or_else(|| panic!("token {prefix:?} missing from output: {text}"))
        .trim_end_matches(|ch: char| {
            !ch.is_ascii_alphanumeric() && ch != ':' && ch != '-' && ch != '_'
        })
}

fn start_mock_serve(bin: &Path, log_path: &Path) -> (ChildGuard, String) {
    let log = fs::File::create(log_path).expect("create serve log");
    let log_err = log.try_clone().expect("clone log handle");
    let child = Command::new(bin)
        .args([
            "serve",
            "--addr",
            "127.0.0.1:0",
            "--p2p",
            "--p2p-offline",
            "--p2p-bind",
            "127.0.0.1:0",
        ])
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        .spawn()
        .expect("spawn serve");
    let guard = ChildGuard::new(child);
    let deadline = Instant::now() + Duration::from_secs(15);
    let contents = loop {
        let current = fs::read_to_string(log_path).unwrap_or_default();
        if current.contains("tensornet-peer-v1:") {
            break current;
        }
        assert!(
            Instant::now() < deadline,
            "serve did not print a peer ticket; log: {current}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let ticket = find_token(&contents, "tensornet-peer-v1:").to_owned();
    (guard, ticket)
}

fn run_bench_net(bin: &Path, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .output()
        .expect("run tensornet bench-net")
}

fn assert_success_json(output: &Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "bench-net failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("bench-net stdout json")
}

#[test]
fn bench_net_default_non_stream_and_stream_round_trip_with_verified_receipts() {
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let log_path = unique_log_path();
    let (server, ticket) = start_mock_serve(bin, &log_path);

    // Default-ish non-stream run: 20 measured requests, concurrency 2, warmup 1
    // against default serve abuse limits (rate/in-flight overloads are retried).
    let output = run_bench_net(
        bin,
        &[
            "bench-net",
            "--offline",
            "--peer",
            &ticket,
            "--prompt",
            "hello tensornet",
            "--requests",
            "20",
            "--concurrency",
            "2",
            "--warmup",
            "1",
            "--json",
        ],
    );
    let value = assert_success_json(&output);
    assert_eq!(value["model"], "mock-tiny");
    assert_eq!(value["mode"], "non-stream");
    assert_eq!(value["max_tokens"], 8);
    assert_eq!(value["requests"], 20);
    assert_eq!(value["warmup"], 1);
    assert_eq!(value["concurrency"], 2);
    assert_eq!(value["completion_tokens_total"], 160);
    assert_eq!(value["stream_deltas_total"], 0);
    assert!(value["wall_ms"].as_f64().is_some_and(|value| value > 0.0));
    assert!(
        value["throughput_rps"]
            .as_f64()
            .is_some_and(|value| value > 0.0)
    );
    let latency = &value["latency_ms"];
    let min = latency["min"].as_f64().expect("latency min");
    let p50 = latency["p50"].as_f64().expect("latency p50");
    let p95 = latency["p95"].as_f64().expect("latency p95");
    let p99 = latency["p99"].as_f64().expect("latency p99");
    let max = latency["max"].as_f64().expect("latency max");
    assert!(0.0 <= min && min <= p50 && p50 <= p95 && p95 <= p99 && p99 <= max);
    assert!(value["retries_total"].is_u64());
    assert!(value["overload_rejections_total"].is_u64());
    assert!(
        value["directory_ms"]
            .as_f64()
            .is_some_and(|value| value >= 0.0)
    );
    let pool = &value["pool"];
    assert!(
        pool["connections_opened_total"].as_u64().unwrap_or(0) >= 2,
        "directory + inference mux connections expected: {pool}"
    );
    assert!(
        pool["connections_reused_total"].as_u64().unwrap_or(0) >= 19,
        "warmup+measured inference calls must reuse one pooled connection: {pool}"
    );
    assert!(pool["connections_open"].as_u64().unwrap_or(0) >= 2);
    assert_eq!(pool["pool_full_errors_total"], 0);

    // Streaming run with concurrency 2.
    let stream_output = run_bench_net(
        bin,
        &[
            "bench-net",
            "--offline",
            "--peer",
            &ticket,
            "--prompt",
            "hello tensornet",
            "--requests",
            "4",
            "--concurrency",
            "2",
            "--warmup",
            "1",
            "--stream",
            "--json",
        ],
    );
    let stream_value = assert_success_json(&stream_output);
    assert_eq!(stream_value["mode"], "stream");
    assert_eq!(stream_value["requests"], 4);
    assert_eq!(stream_value["concurrency"], 2);
    assert_eq!(stream_value["completion_tokens_total"], 32);
    assert!(stream_value["stream_deltas_total"].as_u64().unwrap_or(0) >= 4);
    assert!(
        stream_value["pool"]["connections_reused_total"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );
    assert!(stream_value["latency_ms"]["p99"].as_f64().is_some());

    server.shutdown();
    let _ = fs::remove_file(&log_path);
}

#[test]
fn bench_net_validation_fails_before_binding_or_connecting() {
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let ticket = encode_peer_ticket(&EndpointAddr::new(
        SecretKey::from_bytes(&[9u8; 32]).public(),
    ))
    .expect("encode ticket");

    let output = run_bench_net(
        bin,
        &[
            "bench-net",
            "--offline",
            "--peer",
            &ticket,
            "--requests",
            "0",
            "--json",
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--requests must be 1..=10000"),
        "unexpected stderr: {stderr}"
    );

    let output = run_bench_net(
        bin,
        &[
            "bench-net",
            "--offline",
            "--peer",
            &ticket,
            "--prompt",
            "   ",
            "--json",
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--prompt must not be empty"),
        "unexpected stderr: {stderr}"
    );

    let output = run_bench_net(
        bin,
        &[
            "bench-net",
            "--offline",
            "--peer",
            "not-a-peer-ticket",
            "--json",
        ],
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid peer or ticket"),
        "unexpected stderr: {stderr}"
    );
}
