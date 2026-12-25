//! Env-gated real llama.cpp inference through the iroh QUIC transport.
//!
//! Run with:
//! `TENSORNET_TEST_GGUF=/path/model.gguf TENSORNET_TEST_LLAMA_SERVER=/path/llama-server cargo test -p tensornet-iroh --test real_llama -- --ignored --nocapture`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile};
use tensornet_crypto::Identity;
use tensornet_engine::Engine;
use tensornet_iroh::{
    EndpointOptions, IrohClient, IrohClientConfig, IrohNode, IrohServerConfig, RelayMode, SecretKey,
};
use tensornet_ledger::Ledger;
use tensornet_llama::{LlamaConfig, LlamaServerEngine};
use tensornet_net::{Directory, NodeService, NodeTransport};
use tensornet_node::{ChatRequest, Coordinator, Worker};
use tensornet_trust::AuditSelector;

fn test_model() -> PathBuf {
    PathBuf::from(
        std::env::var("TENSORNET_TEST_GGUF")
            .expect("set TENSORNET_TEST_GGUF to a small GGUF file to run this test"),
    )
}

fn test_server_bin() -> PathBuf {
    std::env::var("TENSORNET_TEST_LLAMA_SERVER")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("llama-server"))
}

fn offline_options() -> EndpointOptions {
    EndpointOptions {
        relay_mode: RelayMode::Disabled,
        bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

#[tokio::test]
#[ignore = "requires a real GGUF model and llama-server; set TENSORNET_TEST_GGUF"]
async fn real_llama_inference_over_iroh_quic() {
    let engine = LlamaServerEngine::start(
        LlamaConfig::new(test_server_bin(), test_model())
            .with_ctx_size(512)
            .with_threads(4)
            .with_model_id("test-model")
            .with_startup_timeout(Duration::from_secs(90))
            .with_request_timeout(Duration::from_secs(90)),
    )
    .await
    .expect("start llama engine");
    let profile = engine.models().into_iter().next().expect("model profile");
    let seed = [77u8; 32];
    let identity = Arc::new(Identity::from_seed(seed));
    let engine: Arc<dyn Engine> = Arc::new(engine);
    let worker = Arc::new(Worker::new(
        Arc::clone(&identity),
        engine,
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 16_384,
            reserve_mb: 2_048,
        },
    ));
    let service: Arc<dyn NodeService> = worker.clone();
    let server_config = IrohServerConfig {
        endpoint: offline_options(),
        io_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(90),
        close_grace: Duration::from_secs(1),
        max_in_flight_requests: 2,
        max_in_flight_per_peer: 1,
    };
    let node = IrohNode::start(
        SecretKey::from_bytes(&seed),
        server_config,
        service,
        worker.clone(),
    )
    .await
    .expect("start iroh node");

    let client_config = IrohClientConfig {
        endpoint: offline_options(),
        connect_timeout: Duration::from_secs(5),
        manifest_timeout: Duration::from_secs(10),
        infer_timeout: Duration::from_secs(120),
        straggler_grace: Duration::from_millis(1_500),
        directory_timeout: Duration::from_secs(6),
    };
    let client = Arc::new(
        IrohClient::bind(
            SecretKey::from_bytes(&[78u8; 32]),
            client_config,
            vec![node.addr()],
        )
        .await
        .expect("bind client"),
    );
    let directory: Arc<dyn Directory> = client.clone();
    let transport: Arc<dyn NodeTransport> = client.clone();
    let coordinator = Coordinator::new(
        Arc::new(Identity::from_seed([79u8; 32])),
        directory,
        transport,
        Ledger::new(),
        AuditSelector::new(0).expect("audit selector"),
        100_000,
    )
    .expect("coordinator");

    let request = ChatRequest {
        model: profile.id.clone(),
        messages: vec![ChatMessage::new(
            "user",
            "Name the capital of France in one word.",
        )],
        context_tokens: 32,
        max_tokens: 12,
    };
    let first = coordinator.chat(request.clone()).await.expect("first chat");
    assert_eq!(first.output.trim(), "The capital of France is Paris.");
    assert_eq!(first.completion_tokens, 8);
    assert_eq!(first.node, identity.node_id());
    assert_eq!(first.receipt.signer, identity.node_id());
    let second = coordinator
        .chat(request.clone())
        .await
        .expect("second chat");
    assert_eq!(first.output, second.output, "greedy output must be stable");
    assert_eq!(
        coordinator
            .balance(identity.node_id())
            .expect("worker balance")
            .earned,
        2 * first.cost
    );

    // Streaming chat over iroh: real llama-server deltas, verified at
    // completion, matching the non-streaming output and settling the same.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
    let collect = tokio::spawn(async move {
        let mut deltas = Vec::new();
        while let Some(delta) = rx.recv().await {
            deltas.push(delta);
        }
        deltas
    });
    let streamed = coordinator
        .chat_stream(request, tx)
        .await
        .expect("streaming chat");
    let deltas = collect.await.expect("collect deltas");
    assert!(
        deltas.len() > 1,
        "expected multiple token deltas over iroh, got {deltas:?}"
    );
    assert_eq!(deltas.concat(), streamed.output);
    assert_eq!(streamed.output, first.output);
    assert_eq!(streamed.completion_tokens, 8);
    assert_eq!(streamed.node, identity.node_id());
    assert_eq!(streamed.receipt.signer, identity.node_id());
    eprintln!("streamed {} deltas over iroh: {deltas:?}", deltas.len());
    assert_eq!(
        coordinator
            .balance(identity.node_id())
            .expect("worker balance")
            .earned,
        3 * first.cost
    );

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client owner");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
    drop(worker);
}
