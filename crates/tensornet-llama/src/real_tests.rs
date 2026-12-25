//! Env-gated tests against a real GGUF model and real llama.cpp binaries.
//!
//! Run with:
//! `TENSORNET_TEST_GGUF=/path/model.gguf cargo test -p tensornet-llama -- --ignored --nocapture`

use std::path::PathBuf;
use std::process::Command as StdCommand;
use std::time::Duration;

use tensornet_core::{ChatMessage, GenerateRequest, RequestId};
use tensornet_engine::{DELTA_CHANNEL_CAPACITY, Engine, EngineError};

use crate::{LlamaConfig, LlamaServerEngine};

const PROMPT: &str = "Name the capital of France in one word.";

fn test_model() -> PathBuf {
    PathBuf::from(
        std::env::var("TENSORNET_TEST_GGUF")
            .expect("set TENSORNET_TEST_GGUF to a small GGUF file to run real tests"),
    )
}

fn test_server_bin() -> PathBuf {
    let value =
        std::env::var("TENSORNET_TEST_LLAMA_SERVER").unwrap_or_else(|_| "llama-server".to_owned());
    let candidate = PathBuf::from(value);
    crate::engine::resolve_executable(&candidate).expect("llama-server binary must be runnable")
}

fn config() -> LlamaConfig {
    LlamaConfig::new(test_server_bin(), test_model())
        .with_ctx_size(512)
        .with_threads(4)
        .with_model_id("test-model")
        .with_startup_timeout(Duration::from_secs(90))
        .with_request_timeout(Duration::from_secs(90))
}

fn request(max_tokens: u32) -> GenerateRequest {
    GenerateRequest {
        request_id: RequestId::new_random(),
        model: "test-model".to_owned(),
        messages: vec![ChatMessage::new("user", PROMPT)],
        max_tokens,
        context_tokens: 64,
    }
}

fn reference_completion(server_bin: &std::path::Path, max_tokens: u32) -> Option<String> {
    let completion_bin = std::env::var("TENSORNET_TEST_LLAMA_COMPLETION")
        .map(PathBuf::from)
        .unwrap_or_else(|_| server_bin.with_file_name("llama-completion"));
    if !completion_bin.is_file() {
        eprintln!(
            "SKIP reference comparison: {} not found (set TENSORNET_TEST_LLAMA_COMPLETION)",
            completion_bin.display()
        );
        return None;
    }
    let output = StdCommand::new(&completion_bin)
        .args([
            "-m",
            test_model().to_str().expect("utf8 model path"),
            "-p",
            PROMPT,
            "-cnv",
            "-st",
            "--jinja",
            "--temp",
            "0",
            "--top-k",
            "1",
            "-s",
            "0",
            "-n",
            &max_tokens.to_string(),
            "--no-display-prompt",
        ])
        .stderr(std::process::Stdio::null())
        .output()
        .expect("run llama-completion");
    assert!(
        output.status.success(),
        "llama-completion failed with {}",
        output.status
    );
    let raw = String::from_utf8_lossy(&output.stdout);
    let cleaned = raw.replace("[end of text]", "");
    Some(cleaned.trim().to_owned())
}

#[tokio::test]
#[ignore = "requires a real GGUF model; set TENSORNET_TEST_GGUF"]
async fn real_llama_greedy_is_deterministic_and_matches_reference() {
    let engine = LlamaServerEngine::start(config())
        .await
        .expect("start engine");
    assert_eq!(engine.manifest().id, "test-model");
    assert!(engine.manifest().layers > 0);
    assert!(engine.manifest().size_bytes > 0);
    assert_eq!(engine.models(), vec![engine.manifest().profile()]);

    // The public scanner produces the same pinned manifest as the engine,
    // and the manifest verifies the file independently.
    let rescan = crate::ModelManifest::from_gguf("test-model", &test_model()).expect("rescan");
    assert_eq!(&rescan, engine.manifest());
    rescan
        .verify_file(&test_model())
        .expect("manifest must verify the model file");

    let first = engine
        .generate(&request(12))
        .await
        .expect("first generation");
    let second = engine
        .generate(&request(12))
        .await
        .expect("second generation");
    assert!(!first.text.trim().is_empty(), "output must not be empty");
    assert_eq!(first, second, "greedy decoding must be deterministic");
    assert_eq!(
        first.completion_tokens, 8,
        "model should stop at sentence end"
    );
    assert!(first.prompt_tokens > 0);

    eprintln!(
        "engine output: {:?} (prompt {} tok, completion {} tok)",
        first.text, first.prompt_tokens, first.completion_tokens
    );

    if let Some(reference) = reference_completion(engine.binary_path(), 12) {
        eprintln!("llama-completion reference: {reference:?}");
        assert_eq!(
            first.text.trim(),
            reference,
            "greedy output must match llama-completion"
        );
    }

    // Inputs must be validated before touching the server.
    let mut empty = request(4);
    empty.messages.clear();
    assert!(matches!(
        engine.generate(&empty).await,
        Err(EngineError::InvalidMessages(_))
    ));
    let mut too_long = request(600);
    too_long.max_tokens = 600;
    assert_eq!(
        engine.generate(&too_long).await,
        Err(EngineError::InvalidMaxTokens { max: 512, got: 600 })
    );

    // Chained prompts use the model's chat template and produce different text.
    let other = engine
        .generate(&GenerateRequest {
            messages: vec![
                ChatMessage::new("system", "Answer with one word."),
                ChatMessage::new("user", "What colour is the sky on a clear day?"),
            ],
            ..request(6)
        })
        .await
        .expect("chat-template generation");
    assert!(!other.text.trim().is_empty());
}

#[tokio::test]
#[ignore = "requires a real GGUF model; set TENSORNET_TEST_GGUF"]
async fn real_llama_streaming_matches_non_streaming_and_reference() {
    let engine = LlamaServerEngine::start(config())
        .await
        .expect("start engine");
    let expected = engine
        .generate(&request(12))
        .await
        .expect("non-stream generation");
    let (tx, mut rx) = tokio::sync::mpsc::channel(DELTA_CHANNEL_CAPACITY);
    let collect = tokio::spawn(async move {
        let mut deltas = Vec::new();
        while let Some(delta) = rx.recv().await {
            deltas.push(delta);
        }
        deltas
    });
    let streamed = engine
        .generate_stream(&request(12), tx)
        .await
        .expect("streaming generation");
    let deltas = collect.await.expect("collect deltas");
    assert!(
        deltas.len() > 1,
        "expected multiple token deltas, got {deltas:?}"
    );
    assert_eq!(deltas.concat(), streamed.text);
    assert_eq!(streamed, expected, "streaming must match non-streaming");
    assert_eq!(streamed.completion_tokens, 8);
    eprintln!("streamed {} deltas: {deltas:?}", deltas.len());
    if let Some(reference) = reference_completion(engine.binary_path(), 12) {
        assert_eq!(
            streamed.text.trim(),
            reference,
            "streamed greedy output must match llama-completion"
        );
    }

    // Dropping the delta receiver mid-stream cancels generation and leaves
    // the supervised server healthy for the next request.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(1);
    let task = tokio::spawn({
        let engine = engine.clone();
        async move { engine.generate_stream(&request(12), tx).await }
    });
    let first = rx.recv().await.expect("first delta");
    assert!(!first.is_empty());
    drop(rx);
    let error = task
        .await
        .expect("join")
        .expect_err("cancelled stream must fail");
    assert!(
        error.to_string().contains("stream consumer closed"),
        "got {error}"
    );
    let after = engine
        .generate(&request(12))
        .await
        .expect("generation after cancellation");
    assert_eq!(after, expected);
}

#[tokio::test]
#[ignore = "requires a real GGUF model; set TENSORNET_TEST_GGUF"]
async fn real_llama_restarts_after_backend_death() {
    let engine = LlamaServerEngine::start(config())
        .await
        .expect("start engine");
    let before = engine.generate(&request(12)).await.expect("first");
    engine.kill_backend().await;
    let after = engine.generate(&request(12)).await.expect("after restart");
    assert_eq!(
        before, after,
        "restarted backend must reproduce the same greedy output"
    );
}

#[tokio::test]
#[ignore = "requires a real GGUF model; set TENSORNET_TEST_GGUF"]
async fn real_llama_benchmark_reports_tokens_per_second() {
    let load_started = std::time::Instant::now();
    let engine = LlamaServerEngine::start(config())
        .await
        .expect("start engine");
    let startup_ms = load_started.elapsed().as_millis();
    let prompt = "Write three short sentences about the ocean.";
    let mut outputs = Vec::new();
    let mut tokens = 0u64;
    let mut total_seconds = 0.0f64;
    for run in 0..3 {
        let req = GenerateRequest {
            request_id: RequestId::new_random(),
            model: "test-model".to_owned(),
            messages: vec![ChatMessage::new("user", prompt)],
            max_tokens: 64,
            context_tokens: 32,
        };
        let started = std::time::Instant::now();
        let generation = engine.generate(&req).await.expect("benchmark generation");
        let elapsed = started.elapsed();
        assert!(generation.completion_tokens > 0);
        let seconds = elapsed.as_secs_f64();
        let tok_per_sec = f64::from(generation.completion_tokens) / seconds;
        eprintln!(
            "benchmark run {}: {} tokens in {:.1} ms = {:.1} tok/s",
            run + 1,
            generation.completion_tokens,
            seconds * 1000.0,
            tok_per_sec
        );
        assert!(
            tok_per_sec > 1.0,
            "implausibly slow generation: {tok_per_sec:.2} tok/s"
        );
        outputs.push(generation.text);
        tokens += u64::from(generation.completion_tokens);
        total_seconds += seconds;
    }
    outputs.windows(2).for_each(|pair| {
        assert_eq!(pair[0], pair[1], "greedy benchmark output must be stable");
    });
    let aggregate = tokens as f64 / total_seconds;
    eprintln!(
        "benchmark: startup {startup_ms} ms, {tokens} tokens in {total_seconds:.2} s = {aggregate:.1} tok/s aggregate"
    );
}

#[tokio::test]
#[ignore = "requires llama-server; set TENSORNET_TEST_GGUF"]
async fn real_llama_reports_startup_failure_with_log_tail() {
    // A structurally valid GGUF header with no tensors parses as a manifest
    // but cannot be loaded by llama-server: startup must fail with its log.
    let short_id = uuid::Uuid::new_v4().simple().to_string();
    let dir = std::path::PathBuf::from("/tmp").join(format!("tnb-{}", &short_id[..8]));
    std::fs::create_dir_all(&dir).expect("dir");
    let model = dir.join("tiny.gguf");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&7u64.to_le_bytes());
    fn push_kv(buf: &mut Vec<u8>, key: &str, value_type: u32, value: &[u8]) {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&value_type.to_le_bytes());
        buf.extend_from_slice(value);
    }
    fn push_text(buf: &mut Vec<u8>, key: &str, value: &str) {
        let mut raw = (value.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(value.as_bytes());
        push_kv(buf, key, 8, &raw);
    }
    push_text(&mut bytes, "general.architecture", "llama");
    push_kv(&mut bytes, "llama.block_count", 4, &1u32.to_le_bytes());
    push_kv(
        &mut bytes,
        "llama.embedding_length",
        4,
        &16u32.to_le_bytes(),
    );
    push_kv(
        &mut bytes,
        "llama.attention.head_count",
        4,
        &1u32.to_le_bytes(),
    );
    push_kv(
        &mut bytes,
        "llama.attention.head_count_kv",
        4,
        &1u32.to_le_bytes(),
    );
    push_kv(
        &mut bytes,
        "llama.rope.dimension_count",
        4,
        &16u32.to_le_bytes(),
    );
    push_text(&mut bytes, "general.name", "Broken");
    std::fs::write(&model, &bytes).expect("write model");

    let config = LlamaConfig::new(test_server_bin(), &model)
        .with_ctx_size(512)
        .with_threads(2)
        .with_model_id("broken-model")
        .with_startup_timeout(Duration::from_secs(20))
        .with_runtime_root(dir.clone());
    let error = LlamaServerEngine::start(config)
        .await
        .err()
        .expect("broken model must fail");
    match &error {
        crate::LlamaError::ServerStartup { status, log_tail } => {
            assert!(!status.is_empty());
            eprintln!("startup failure log tail:\n{log_tail}");
        }
        other => panic!("expected ServerStartup, got {other:?}"),
    }
    let _ = std::fs::remove_dir_all(&dir);
}
