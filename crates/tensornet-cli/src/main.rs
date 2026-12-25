#![forbid(unsafe_code)]
//! TensorNet CLI: local demo and OpenAI-compatible gateway.
//!
//! Without `--model` the demo uses the deterministic mock engine. With
//! `--model /path/model.gguf` the swarm runs a supervised `llama-server`
//! child process (Unix socket only) behind the same Engine trait.

use std::io::{IsTerminal, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use miette::Diagnostic;
use tensornet_core::{ChatMessage, GenerateRequest, NodeId, RequestId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, EngineError, MockEngine};
use tensornet_identity::IdentityStoreError;
use tensornet_iroh::{
    EndpointOptions, IrohClient, IrohClientConfig, IrohError, IrohNode, IrohServerConfig,
    RelayMode, SecretKey, decode_peer_ticket, decode_revocation_token, encode_peer_ticket,
    encode_revocation_token,
};
use tensornet_llama::{LlamaConfig, LlamaError, LlamaServerEngine};
use tensornet_net::{
    REVOCATION_SCHEMA_V1, Revocation, RevocationReason, SignedRevocation, unix_ms_now,
};
use tensornet_node::local::{
    LocalSwarm, build_coordinator_from, build_local_swarm, build_swarm_with_engine,
    build_swarm_with_worker_identity, default_device_profile, detected_device_profile,
};
use tensornet_node::{ChatOutcome, ChatRequest, NodeError, Worker};
use thiserror::Error;

#[derive(Debug, Parser)]
#[command(
    name = "tensornet",
    version,
    about = "Fit-first, verifiable, credit-reciprocal P2P inference swarm"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run an in-process demo: worker, signed receipt, credit settlement
    Demo {
        /// Prompt sent through the coordinator
        #[arg(long, default_value = "hello tensornet")]
        prompt: String,
        /// Maximum output tokens (1..=256)
        #[arg(long, default_value_t = 24)]
        max_tokens: u32,
        /// Print the result as JSON
        #[arg(long)]
        json: bool,
        /// GGUF model served by llama.cpp (omit for the deterministic mock engine)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Path to llama-server (default: $TENSORNET_LLAMA_SERVER or llama-server in PATH)
        #[arg(long, requires = "model")]
        llama_server: Option<PathBuf>,
        /// Worker threads for llama-server
        #[arg(long, requires = "model")]
        threads: Option<u32>,
        /// Persistent worker identity key file (load or create; 0600 in a private directory)
        #[arg(long)]
        identity_key: Option<PathBuf>,
    },
    /// Start an OpenAI-compatible gateway backed by the in-process swarm
    Serve {
        /// Address to bind (host:port)
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// GGUF model served by llama.cpp (omit for the deterministic mock engine)
        #[arg(long)]
        model: Option<PathBuf>,
        /// Path to llama-server (default: $TENSORNET_LLAMA_SERVER or llama-server in PATH)
        #[arg(long, requires = "model")]
        llama_server: Option<PathBuf>,
        /// Worker threads for llama-server
        #[arg(long, requires = "model")]
        threads: Option<u32>,
        /// Persistent worker identity key file (load or create; 0600 in a private directory)
        #[arg(long)]
        identity_key: Option<PathBuf>,
        /// Serve and coordinate over real iroh/QUIC P2P transport (default: local loopback)
        #[arg(long)]
        p2p: bool,
        /// In --p2p mode, use direct-only mode (no relays/DNS; peers need tickets)
        #[arg(long, requires = "p2p")]
        p2p_offline: bool,
        /// In --p2p mode, optional UDP bind address (e.g. 127.0.0.1:0 or 0.0.0.0:0)
        #[arg(long, requires = "p2p")]
        p2p_bind: Option<SocketAddr>,
        /// In --p2p mode, bootstrap peer ticket (tensornet-peer-v1:...); repeatable
        #[arg(long = "peer", requires = "p2p")]
        peers: Vec<String>,
        /// In --p2p mode, signed revocation token (tensornet-revoke-v1:...); repeatable
        #[arg(long = "revocation", requires = "p2p")]
        revocations: Vec<String>,
    },
    /// Sign a self-revocation token for an existing worker identity key
    Revoke {
        /// Existing identity key file (loaded only; never created by revoke)
        #[arg(long)]
        identity_key: PathBuf,
        /// Reason recorded in the signed revocation
        #[arg(long, value_enum, default_value_t = RevokeReasonArg::Retired)]
        reason: RevokeReasonArg,
    },
    /// Benchmark greedy generation speed with a real GGUF model
    Bench {
        /// GGUF model served by llama.cpp
        #[arg(long)]
        model: PathBuf,
        /// Prompt used for every run
        #[arg(long, default_value = "Name the capital of France in one word.")]
        prompt: String,
        /// Maximum output tokens per run (1..=256)
        #[arg(long, default_value_t = 32)]
        max_tokens: u32,
        /// Number of measured runs (1..=20)
        #[arg(long, default_value_t = 3)]
        runs: u32,
        /// Print the result as JSON
        #[arg(long)]
        json: bool,
        /// Path to llama-server (default: $TENSORNET_LLAMA_SERVER or llama-server in PATH)
        #[arg(long)]
        llama_server: Option<PathBuf>,
        /// Worker threads for llama-server
        #[arg(long)]
        threads: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RevokeReasonArg {
    Retired,
    Compromised,
    Superseded,
}

impl RevokeReasonArg {
    fn revocation_reason(self) -> RevocationReason {
        match self {
            Self::Retired => RevocationReason::Retired,
            Self::Compromised => RevocationReason::Compromised,
            Self::Superseded => RevocationReason::Superseded,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineKind {
    Mock,
    Llama,
}

impl EngineKind {
    fn tag(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::Llama => "llama",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Mock => "mock engine",
            Self::Llama => "llama.cpp engine",
        }
    }
}

#[derive(Debug, Error, Diagnostic)]
#[error("{message}")]
struct CliError {
    message: String,
    #[help]
    help: String,
}

impl CliError {
    fn from_node(error: NodeError) -> Self {
        let help = match &error {
            NodeError::InsufficientCredits { .. } => {
                "Reduce --max-tokens, or earn credits by contributing idle capacity in a later milestone."
            }
            NodeError::NoPlacement(_) => {
                "No online node is large enough for this request; try a smaller model or fewer tokens."
            }
            NodeError::NoHealthyNode { .. } | NodeError::Transport(_) => {
                "The worker failed to answer; check the `serve`/model log output and try again."
            }
            NodeError::Trust(_) | NodeError::ReceiptMismatch(_) => {
                "The worker's answer failed verification and was not settled."
            }
            NodeError::InvalidRequest(_) => {
                "Check --max-tokens (1..=256) and make sure the prompt is not empty."
            }
            _ => "Run `tensornet demo` to check the local loopback path.",
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn from_llama(error: LlamaError) -> Self {
        let help = match &error {
            LlamaError::BinaryNotFound(_) => {
                "Install llama.cpp (for example: brew install llama.cpp) or pass --llama-server /path/to/llama-server."
            }
            LlamaError::Io(_) => {
                "Check that --model points to an existing, readable GGUF file and that the temp runtime directory is writable."
            }
            LlamaError::Gguf(_) | LlamaError::Manifest(_) => {
                "Use a valid GGUF v2/v3 model file that llama.cpp supports, and pass --model /path/to/model.gguf."
            }
            LlamaError::DigestMismatch(_) => {
                "The model file changed while loading; re-run the command with a stable file."
            }
            LlamaError::ServerStartup { .. } => {
                "Check that llama-server can load the model directly: llama-server -m <model> --no-webui."
            }
            LlamaError::Config(_) => {
                "Check --threads (1..=256) and pass a model that fits in memory."
            }
            LlamaError::Timeout(_) => {
                "Model loading or generation took too long; close heavy processes or use a smaller model."
            }
            _ => "Run `tensornet demo` to check the local loopback path.",
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn from_engine(error: EngineError) -> Self {
        Self {
            message: error.to_string(),
            help: "Try a shorter prompt, fewer --max-tokens, or a smaller GGUF model.".to_owned(),
        }
    }

    fn from_identity(error: IdentityStoreError) -> Self {
        let help = match &error {
            IdentityStoreError::InsecurePermissions { .. }
            | IdentityStoreError::InsecureDirectory { .. }
            | IdentityStoreError::WrongOwner { .. } => {
                "Use a private directory owned by you (chmod 700 <dir>) and a 0600 key file (chmod 600 <path>)."
            }
            IdentityStoreError::InvalidFormat(_) => {
                "The identity key file is malformed; restore it from backup or remove it to create a new identity."
            }
            IdentityStoreError::AlreadyExists(_) => {
                "Pass --identity-key pointing at an existing key file or a new path."
            }
            IdentityStoreError::NotRegularFile(_) => {
                "Pass --identity-key with a regular file path (not a symlink or directory)."
            }
            IdentityStoreError::MissingFileName(_) => {
                "Pass --identity-key with a key file path that includes a file name."
            }
            _ => "Check that the --identity-key path and its parent directory are writable by you.",
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn from_iroh(error: IrohError) -> Self {
        let help = match &error {
            IrohError::Config(_) => "Check the P2P settings, identity key, and --p2p-bind address.",
            IrohError::Bind(_) => {
                "Check --p2p-bind (for example 127.0.0.1:0 or 0.0.0.0:0) and UDP firewall settings."
            }
            IrohError::Connect(_) | IrohError::Io(_) => {
                "Check peer tickets and network connectivity, or use --p2p-offline for direct connections."
            }
            IrohError::Timeout(_) => {
                "Check relay/DNS/network access; for local or LAN tests use --p2p-offline with --peer <ticket>."
            }
            IrohError::Protocol(_) => {
                "The peer violated the protocol; update both nodes or check the peer ticket."
            }
            IrohError::InvalidPeer(_) => {
                "Pass --peer with a valid tensornet-peer-v1:... ticket printed by the other node."
            }
            IrohError::Manifest(_) | IrohError::Remote(_) => {
                "The worker manifest or remote node failed; check node logs and keys."
            }
            IrohError::Revocation(_) => {
                "Pass --revocation with valid tensornet-revoke-v1:... tokens from `tensornet revoke` (signed, tamper-free, not future-dated, at most 64 distinct revocations); a token for this node's own identity cannot be seeded."
            }
            IrohError::Mesh(_) => {
                "Check mesh tokens from `tensornet mesh invite`/`tensornet mesh revoke`, the mesh key, and the invited identity key."
            }
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn io(message: String, help: &str) -> Self {
        Self {
            message,
            help: help.to_owned(),
        }
    }
}

#[derive(Debug)]
struct ServeArgs {
    addr: String,
    model: Option<PathBuf>,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
    identity_key: Option<PathBuf>,
    p2p: bool,
    p2p_offline: bool,
    p2p_bind: Option<SocketAddr>,
    peers: Vec<String>,
    revocations: Vec<String>,
}

#[tokio::main]
async fn main() -> miette::Result<()> {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Demo {
            prompt,
            max_tokens,
            json,
            model,
            llama_server,
            threads,
            identity_key,
        } => {
            run_demo(
                &prompt,
                max_tokens,
                json,
                model,
                llama_server,
                threads,
                identity_key,
            )
            .await
        }
        Command::Serve {
            addr,
            model,
            llama_server,
            threads,
            identity_key,
            p2p,
            p2p_offline,
            p2p_bind,
            peers,
            revocations,
        } => {
            run_serve(ServeArgs {
                addr,
                model,
                llama_server,
                threads,
                identity_key,
                p2p,
                p2p_offline,
                p2p_bind,
                peers,
                revocations,
            })
            .await
        }
        Command::Revoke {
            identity_key,
            reason,
        } => run_revoke(&identity_key, reason),
        Command::Bench {
            model,
            prompt,
            max_tokens,
            runs,
            json,
            llama_server,
            threads,
        } => {
            run_bench(
                &model,
                &prompt,
                max_tokens,
                runs,
                json,
                llama_server,
                threads,
            )
            .await
        }
    };
    result.map_err(miette::Report::new)
}

async fn start_llama_engine(
    model_path: PathBuf,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
) -> Result<LlamaServerEngine, CliError> {
    let server = llama_server
        .or_else(|| std::env::var_os("TENSORNET_LLAMA_SERVER").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("llama-server"));
    let mut config = LlamaConfig::new(server, model_path);
    if let Some(threads) = threads {
        config = config.with_threads(threads);
    }
    LlamaServerEngine::start(config)
        .await
        .map_err(CliError::from_llama)
}

async fn build_swarm(
    model: Option<PathBuf>,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
    identity_key: Option<PathBuf>,
    audit_bps: u16,
) -> Result<(LocalSwarm, EngineKind), CliError> {
    let worker_identity = match &identity_key {
        Some(path) => Some(Arc::new(
            tensornet_identity::load_or_create(path).map_err(CliError::from_identity)?,
        )),
        None => None,
    };
    let Some(model_path) = model else {
        let swarm = match worker_identity {
            Some(identity) => {
                let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
                build_swarm_with_worker_identity(
                    engine,
                    identity,
                    default_device_profile(),
                    100_000,
                    audit_bps,
                )
                .await
            }
            None => build_local_swarm(100_000, audit_bps).await,
        }
        .map_err(CliError::from_node)?;
        return Ok((swarm, EngineKind::Mock));
    };
    let engine = start_llama_engine(model_path, llama_server, threads).await?;
    let engine: Arc<dyn Engine> = Arc::new(engine);
    let device = detected_device_profile();
    let swarm = match worker_identity {
        Some(identity) => {
            build_swarm_with_worker_identity(engine, identity, device, 100_000, audit_bps).await
        }
        None => build_swarm_with_engine(engine, device, 100_000, audit_bps).await,
    }
    .map_err(CliError::from_node)?;
    Ok((swarm, EngineKind::Llama))
}

struct BenchRun {
    elapsed: std::time::Duration,
    elapsed_ms: u64,
    prompt_tokens: u32,
    completion_tokens: u32,
    output: String,
    tokens_per_second: f64,
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn round_tenths(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

async fn run_bench(
    model_path: &std::path::Path,
    prompt: &str,
    max_tokens: u32,
    runs: u32,
    as_json: bool,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
) -> Result<(), CliError> {
    let max_allowed = tensornet_gateway::GATEWAY_MAX_TOKENS;
    if !(1..=max_allowed).contains(&max_tokens) {
        return Err(CliError::io(
            format!("--max-tokens must be 1..={max_allowed}, got {max_tokens}"),
            "Pass --max-tokens 32 (the default) or any value up to 256.",
        ));
    }
    if !(1..=20).contains(&runs) {
        return Err(CliError::io(
            format!("--runs must be 1..=20, got {runs}"),
            "Pass --runs 3 (the default) or a value up to 20.",
        ));
    }
    if prompt.trim().is_empty() {
        return Err(CliError::io(
            "--prompt must not be empty".to_owned(),
            "Pass a non-empty prompt, or omit --prompt to use the default.",
        ));
    }
    let load_started = Instant::now();
    let engine = start_llama_engine(model_path.to_path_buf(), llama_server, threads).await?;
    let startup_ms = u64::try_from(load_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let profile = engine.models().into_iter().next().ok_or_else(|| CliError {
        message: "engine offers no models".to_owned(),
        help: "Pass a supported GGUF model with --model.".to_owned(),
    })?;
    let context_tokens = estimate_context_tokens(prompt);
    let mut results = Vec::with_capacity(runs as usize);
    for _ in 0..runs {
        let request = GenerateRequest {
            request_id: RequestId::new_random(),
            model: profile.id.clone(),
            messages: vec![ChatMessage::new("user", prompt)],
            max_tokens,
            context_tokens,
        };
        let started = Instant::now();
        let generation = engine
            .generate(&request)
            .await
            .map_err(CliError::from_engine)?;
        let elapsed = started.elapsed();
        let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        let seconds = elapsed.as_secs_f64();
        let tokens_per_second = if seconds > 0.0 {
            f64::from(generation.completion_tokens) / seconds
        } else {
            0.0
        };
        results.push(BenchRun {
            elapsed,
            elapsed_ms,
            prompt_tokens: generation.prompt_tokens,
            completion_tokens: generation.completion_tokens,
            output: generation.text,
            tokens_per_second,
        });
    }
    let deterministic = results
        .windows(2)
        .all(|pair| pair[0].output == pair[1].output);
    let mut per_run: Vec<f64> = results.iter().map(|run| run.tokens_per_second).collect();
    let median_tps = median(&mut per_run);
    let total_tokens: u64 = results
        .iter()
        .map(|run| u64::from(run.completion_tokens))
        .sum();
    let total_seconds: f64 = results.iter().map(|run| run.elapsed.as_secs_f64()).sum();
    let aggregate_tps = if total_seconds > 0.0 {
        total_tokens as f64 / total_seconds
    } else {
        0.0
    };

    if as_json {
        let run_payloads: Vec<serde_json::Value> = results
            .iter()
            .enumerate()
            .map(|(index, run)| {
                serde_json::json!({
                    "run": index + 1,
                    "elapsed_ms": run.elapsed_ms,
                    "prompt_tokens": run.prompt_tokens,
                    "completion_tokens": run.completion_tokens,
                    "tokens_per_second": round_tenths(run.tokens_per_second),
                    "output": run.output,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "engine": "llama",
            "model": {
                "id": profile.id,
                "layers": profile.layers,
                "weights_mb": profile.weights_mb,
                "digest": hex::encode(profile.digest),
            },
            "prompt": prompt,
            "max_tokens": max_tokens,
            "startup_ms": startup_ms,
            "runs": run_payloads,
            "median_tokens_per_second": round_tenths(median_tps),
            "aggregate_tokens_per_second": round_tenths(aggregate_tps),
            "deterministic": deterministic,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned())
        );
        return Ok(());
    }

    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", paint(color, "1", "TensorNet benchmark"));
    let _ = writeln!(
        out,
        "  {:<8} {} · {} · {} layers · {} MiB",
        paint(color, "2", "engine"),
        EngineKind::Llama.label(),
        profile.id,
        profile.layers,
        profile.weights_mb
    );
    let _ = writeln!(
        out,
        "  {:<8} {startup_ms} ms (model scan + llama-server load)",
        paint(color, "2", "startup")
    );
    let _ = writeln!(out, "  {:<8} {prompt}", paint(color, "2", "prompt"));
    for (index, run) in results.iter().enumerate() {
        let _ = writeln!(
            out,
            "  {:<8} {} tok in · {} tok out · {} ms · {:.1} tok/s",
            paint(color, "2", &format!("run {}", index + 1)),
            run.prompt_tokens,
            run.completion_tokens,
            run.elapsed_ms,
            run.tokens_per_second
        );
    }
    let determinism = if runs == 1 {
        "single run (determinism not compared)".to_owned()
    } else if deterministic {
        format!("greedy output identical across {runs} runs")
    } else {
        format!("WARNING: greedy output differs across the {runs} runs")
    };
    let _ = writeln!(
        out,
        "  {:<8} median {:.1} tok/s · aggregate {:.1} tok/s · {determinism}",
        paint(color, "2", "summary"),
        median_tps,
        aggregate_tps
    );
    let _ = writeln!(
        out,
        "  {:<8} {}",
        paint(color, "2", "reply"),
        results.first().map(|run| run.output.as_str()).unwrap_or("")
    );
    Ok(())
}

async fn run_demo(
    prompt: &str,
    max_tokens: u32,
    as_json: bool,
    model: Option<PathBuf>,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
    identity_key: Option<PathBuf>,
) -> Result<(), CliError> {
    let max_allowed = tensornet_gateway::GATEWAY_MAX_TOKENS;
    if !(1..=max_allowed).contains(&max_tokens) {
        return Err(CliError::io(
            format!("--max-tokens must be 1..={max_allowed}, got {max_tokens}"),
            "Pass --max-tokens 24 (the default) or any value up to 256.",
        ));
    }
    let (swarm, engine) = build_swarm(model, llama_server, threads, identity_key, 1_000).await?;
    let context_tokens = estimate_context_tokens(prompt);
    let started = Instant::now();
    let outcome = swarm
        .coordinator
        .chat(ChatRequest {
            model: swarm.model.id.clone(),
            messages: vec![ChatMessage::new("user", prompt)],
            context_tokens,
            max_tokens,
        })
        .await
        .map_err(CliError::from_node)?;
    let elapsed = started.elapsed();
    let client_balance = swarm
        .coordinator
        .balance(swarm.client_id)
        .map_err(CliError::from_node)?;
    let worker_balance = swarm
        .coordinator
        .balance(swarm.worker_id)
        .map_err(CliError::from_node)?;
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    let seconds = elapsed.as_secs_f64();
    let tokens_per_second = if seconds > 0.0 {
        f64::from(outcome.completion_tokens) / seconds
    } else {
        0.0
    };

    if as_json {
        let payload = serde_json::json!({
            "engine": engine.tag(),
            "transport": "loopback",
            "model": {
                "id": swarm.model.id,
                "layers": swarm.model.layers,
                "weights_mb": swarm.model.weights_mb,
                "digest": hex::encode(swarm.model.digest),
            },
            "client_id": swarm.client_id.to_string(),
            "worker_id": swarm.worker_id.to_string(),
            "request_id": outcome.request_id.to_string(),
            "prompt": prompt,
            "output": outcome.output,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "cost": outcome.cost,
            "audit_selected": outcome.audit_selected,
            "receipt_verified": true,
            "elapsed_ms": elapsed_ms,
            "tokens_per_second": (tokens_per_second * 10.0).round() / 10.0,
            "balances": {
                "client_available": client_balance.available(),
                "worker_earned": worker_balance.earned,
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned())
        );
        return Ok(());
    }

    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", paint(color, "1", "TensorNet local demo"));
    let _ = writeln!(
        out,
        "  {}",
        paint(
            color,
            "2",
            &format!(
                "{} · in-process loopback · public tier (no privacy)",
                engine.label()
            )
        )
    );
    let _ = writeln!(out);
    let mut line = |text: String| {
        let _ = writeln!(out, "{text}");
    };
    line(format!(
        "  {:<8} {}",
        paint(color, "2", "client"),
        short_id(&swarm.client_id.to_string())
    ));
    line(format!(
        "  {:<8} {}   {} · {} layers · {} MiB · blake3 {}…",
        paint(color, "2", "worker"),
        short_id(&swarm.worker_id.to_string()),
        swarm.model.id,
        swarm.model.layers,
        swarm.model.weights_mb,
        short_digest(&swarm.model.digest)
    ));
    line(format!("  {:<8} {}", paint(color, "2", "prompt"), prompt));
    line(format!(
        "  {:<8} {}",
        paint(color, "2", "reply"),
        outcome.output
    ));
    line(format!(
        "  {:<8} {} in · {} out",
        paint(color, "2", "tokens"),
        outcome.prompt_tokens,
        outcome.completion_tokens
    ));
    line(format!(
        "  {:<8} {} credits",
        paint(color, "2", "cost"),
        commas(outcome.cost)
    ));
    line(format!(
        "  {:<8} client {} available · worker {} earned",
        paint(color, "2", "balance"),
        commas(client_balance.available()),
        commas(worker_balance.earned)
    ));
    if engine == EngineKind::Llama {
        line(format!(
            "  {:<8} {:.1} tok/s · {} ms wall",
            paint(color, "2", "speed"),
            tokens_per_second,
            elapsed_ms
        ));
    }
    line(format!(
        "  {:<8} {}",
        paint(color, "2", "receipt"),
        receipt_line(&outcome)
    ));
    Ok(())
}

fn receipt_line(outcome: &ChatOutcome) -> String {
    let receipt = &outcome.receipt.body;
    let audit = if outcome.audit_selected {
        "selected for audit"
    } else {
        "not selected for audit"
    };
    format!(
        "verified · 1 receipt · layers {}..{} · {audit} · signer {}",
        receipt.layer_lo,
        receipt.layer_hi,
        short_id(&outcome.node.to_string())
    )
}

async fn run_serve(args: ServeArgs) -> Result<(), CliError> {
    let parsed: SocketAddr = args.addr.parse().map_err(|_| {
        CliError::io(
            format!("invalid bind address: {}", args.addr),
            "Use host:port, for example --addr 127.0.0.1:8080.",
        )
    })?;
    if args.p2p {
        return run_serve_p2p(args, parsed).await;
    }
    let (swarm, engine) = build_swarm(
        args.model,
        args.llama_server,
        args.threads,
        args.identity_key,
        250,
    )
    .await?;
    let listener = tokio::net::TcpListener::bind(parsed)
        .await
        .map_err(|error| {
            CliError::io(
                format!("cannot bind {parsed}: {error}"),
                "Pick another port with --addr 127.0.0.1:8081.",
            )
        })?;
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "{}  {}",
        paint(color, "1", "TensorNet gateway"),
        paint(color, "36", &format!("http://{parsed}/v1"))
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · public tier · {}",
        paint(color, "2", "model"),
        swarm.model.id,
        engine.label()
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · {} layers · blake3 {}…",
        paint(color, "2", "worker"),
        short_id(&swarm.worker_id.to_string()),
        swarm.model.layers,
        short_digest(&swarm.model.digest)
    );
    let _ = writeln!(
        out,
        "  {:<7} OpenAI-compatible; point any client at the base URL:",
        paint(color, "2", "usage")
    );
    let _ = writeln!(out, "          export OPENAI_BASE_URL=http://{parsed}/v1");
    let _ = writeln!(out, "  {:<7} Ctrl-C", paint(color, "2", "stop"));
    let _ = out.flush();
    let coordinator = swarm.coordinator.clone();
    let result = tokio::select! {
        served = tensornet_gateway::serve(listener, coordinator) => served.map_err(|error| {
            CliError::io(
                format!("gateway stopped unexpectedly: {error}"),
                "Check the terminal output above and restart `tensornet serve`.",
            )
        }),
        signal = tokio::signal::ctrl_c() => match signal {
            Ok(()) => {
                let _ = writeln!(out, "  {:<7} shutting down", paint(color, "2", "stop"));
                let _ = out.flush();
                Ok(())
            }
            Err(error) => Err(CliError::io(
                format!("cannot listen for Ctrl-C: {error}"),
                "Stop the process with SIGTERM instead.",
            )),
        },
    };
    // Drops the engine, which stops llama-server and removes its runtime dir.
    drop(swarm);
    result
}

/// Builds server and client endpoint options. `--p2p-bind` applies only to
/// the server endpoint so the client does not collide on the same fixed UDP
/// port in the same process.
fn p2p_endpoint_options(
    offline: bool,
    bind: Option<SocketAddr>,
) -> (EndpointOptions, EndpointOptions) {
    let base = if offline {
        EndpointOptions {
            relay_mode: RelayMode::Disabled,
            use_n0_discovery: false,
            ..EndpointOptions::offline_direct()
        }
    } else {
        EndpointOptions::default()
    };
    let server = EndpointOptions {
        bind_addr: bind,
        ..base
    };
    // In offline mode with an explicit bind, keep the client on the same
    // interface with an ephemeral port so a loopback server bind confines both
    // sockets (no wildcard IPv4/IPv6 sockets). Online mode needs wildcard
    // sockets to reach relays.
    let client_bind = if offline {
        bind.map(|addr| SocketAddr::new(addr.ip(), 0))
    } else {
        None
    };
    let client = EndpointOptions {
        bind_addr: client_bind,
        ..server.clone()
    };
    (server, client)
}

fn run_revoke(identity_key: &Path, reason: RevokeReasonArg) -> Result<(), CliError> {
    let node_key = tensornet_identity::load_node_key(identity_key).map_err(|error| {
        if let IdentityStoreError::Io { source, .. } = &error
            && source.kind() == std::io::ErrorKind::NotFound
        {
            return CliError {
                message: error.to_string(),
                help: "Pass --identity-key pointing at an existing key file; create one with `tensornet demo --identity-key <path>` or `serve --identity-key <path>`."
                    .to_owned(),
            };
        }
        CliError::from_identity(error)
    })?;
    let now = unix_ms_now().map_err(|err| {
        CliError::io(
            format!("system clock error: {err}"),
            "Check the system clock.",
        )
    })?;
    let revocation = Revocation {
        schema: REVOCATION_SCHEMA_V1,
        node_id: node_key.identity.node_id(),
        issued_unix_ms: now,
        reason: reason.revocation_reason(),
    };
    let signed = SignedRevocation::sign(&node_key.identity, revocation).map_err(|err| {
        CliError::io(
            format!("cannot sign revocation: {err}"),
            "Check the system clock and OS random source.",
        )
    })?;
    let token = encode_revocation_token(&signed).map_err(|err| {
        CliError::io(
            format!("cannot encode revocation token: {err}"),
            "Regenerate the token with `tensornet revoke`.",
        )
    })?;
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "  {:<16} {token}",
        paint(color, "2", "revocation token")
    );
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "node"),
        node_key.identity.node_id()
    );
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "reason"),
        reason.revocation_reason()
    );
    let _ = writeln!(
        out,
        "  {:<16} pass it to `tensornet serve --p2p --revocation <token>`",
        paint(color, "2", "publish")
    );
    let _ = out.flush();
    Ok(())
}

fn canonicalize_revocations(revocations: Vec<SignedRevocation>) -> Vec<SignedRevocation> {
    let mut by_node: std::collections::BTreeMap<NodeId, SignedRevocation> =
        std::collections::BTreeMap::new();
    for revocation in revocations {
        let node_id = revocation.revocation.node_id;
        match by_node.get(&node_id) {
            Some(existing) => {
                let existing_key = (
                    existing.revocation.issued_unix_ms,
                    existing.signature.as_slice(),
                );
                let incoming_key = (
                    revocation.revocation.issued_unix_ms,
                    revocation.signature.as_slice(),
                );
                if incoming_key < existing_key {
                    by_node.insert(node_id, revocation);
                }
            }
            None => {
                by_node.insert(node_id, revocation);
            }
        }
    }
    by_node.into_values().collect()
}

fn check_self_revocation(
    identity: NodeId,
    revocations: &[SignedRevocation],
) -> Result<(), CliError> {
    if revocations
        .iter()
        .any(|revocation| revocation.revocation.node_id == identity)
    {
        return Err(CliError {
            message: format!("revocation token revokes this node's own identity ({identity})"),
            help: "Use a different --identity-key for this node, or publish this revocation from another node without starting the revoked identity.".to_owned(),
        });
    }
    Ok(())
}

async fn run_serve_p2p(args: ServeArgs, parsed: SocketAddr) -> Result<(), CliError> {
    // Parse every peer ticket and revocation token before binding anything.
    let mut peer_addrs = Vec::with_capacity(args.peers.len());
    for ticket in &args.peers {
        peer_addrs.push(decode_peer_ticket(ticket).map_err(CliError::from_iroh)?);
    }
    let mut revocations = Vec::with_capacity(args.revocations.len());
    for token in &args.revocations {
        let revocation = decode_revocation_token(token).map_err(CliError::from_iroh)?;
        let now = unix_ms_now().map_err(|err| {
            CliError::io(
                format!("system clock error: {err}"),
                "Check the system clock.",
            )
        })?;
        revocation
            .verify_at(now)
            .map_err(|err| CliError::from_iroh(IrohError::Revocation(err.to_string())))?;
        revocations.push(revocation);
    }
    let revocations = canonicalize_revocations(revocations);
    if revocations.len() > tensornet_net::MAX_DIRECTORY_REVOCATIONS {
        return Err(CliError::from_iroh(IrohError::Revocation(format!(
            "too many distinct revocations ({}, max {})",
            revocations.len(),
            tensornet_net::MAX_DIRECTORY_REVOCATIONS
        ))));
    }
    let revocation_count = revocations.len();

    let node_key = match &args.identity_key {
        Some(path) => {
            tensornet_identity::load_or_create_node_key(path).map_err(CliError::from_identity)?
        }
        None => tensornet_identity::generate_node_key().map_err(CliError::from_identity)?,
    };
    let tensornet_identity::NodeKey {
        identity,
        transport_secret,
    } = node_key;
    let worker_identity = Arc::new(identity);
    check_self_revocation(worker_identity.node_id(), &revocations)?;

    let listener = tokio::net::TcpListener::bind(parsed)
        .await
        .map_err(|error| {
            CliError::io(
                format!("cannot bind {parsed}: {error}"),
                "Pick another port with --addr 127.0.0.1:8081.",
            )
        })?;

    let engine_is_llama = args.model.is_some();
    let engine: Arc<dyn Engine> = match args.model {
        Some(path) => Arc::new(start_llama_engine(path, args.llama_server, args.threads).await?),
        None => Arc::new(MockEngine::new()),
    };
    let device = if engine_is_llama {
        detected_device_profile()
    } else {
        default_device_profile()
    };
    let engine_kind = if engine_is_llama {
        EngineKind::Llama
    } else {
        EngineKind::Mock
    };
    let worker = Arc::new(Worker::new(Arc::clone(&worker_identity), engine, device));
    let worker_manifest = worker
        .signed_manifest()
        .map_err(|err| CliError::from_node(NodeError::Transport(err)))?;
    let model_id = worker_manifest
        .manifest
        .models
        .first()
        .map(|model| model.id.clone())
        .ok_or_else(|| {
            CliError::from_iroh(IrohError::Manifest("worker offers no models".to_owned()))
        })?;

    let (server_endpoint, client_endpoint) = p2p_endpoint_options(args.p2p_offline, args.p2p_bind);
    let server_config = IrohServerConfig {
        endpoint: server_endpoint,
        ..IrohServerConfig::default()
    };
    let secret_key = SecretKey::from_bytes(transport_secret.as_bytes());
    let iroh_node = IrohNode::start_with_revocations(
        secret_key,
        server_config,
        worker.clone(),
        worker.clone(),
        revocations.clone(),
    )
    .await
    .map_err(CliError::from_iroh)?;

    let setup_result: Result<
        (Arc<IrohClient>, Arc<tensornet_node::Coordinator>, String),
        CliError,
    > = async {
        let mut bootstraps = vec![iroh_node.addr()];
        bootstraps.extend(peer_addrs);
        let client_config = IrohClientConfig {
            endpoint: client_endpoint,
            ..IrohClientConfig::default()
        };
        let client = Arc::new(
            IrohClient::bind(SecretKey::generate(), client_config, bootstraps)
                .await
                .map_err(CliError::from_iroh)?,
        );
        let tail: Result<(Arc<tensornet_node::Coordinator>, String), CliError> = async {
            for revocation in &revocations {
                client
                    .add_revocation(revocation.clone())
                    .map_err(CliError::from_iroh)?;
            }
            let client_identity = Arc::new(Identity::generate().map_err(|err| {
                CliError::io(
                    format!("cannot generate client identity: {err}"),
                    "Check the OS random source.",
                )
            })?);
            let coordinator = Arc::new(
                build_coordinator_from(Arc::clone(&client), client_identity, 100_000, 250)
                    .map_err(CliError::from_node)?,
            );
            let ticket = encode_peer_ticket(&iroh_node.addr()).map_err(CliError::from_iroh)?;
            Ok((coordinator, ticket))
        }
        .await;
        match tail {
            Ok((coordinator, ticket)) => Ok((client, coordinator, ticket)),
            Err(error) => {
                client.close().await;
                Err(error)
            }
        }
    }
    .await;
    let (client, coordinator, ticket) = match setup_result {
        Ok(setup) => setup,
        Err(error) => {
            let _ = iroh_node.shutdown().await;
            drop(worker);
            return Err(error);
        }
    };
    let peer_count = args.peers.len();
    let transport_label = if args.p2p_offline {
        "iroh P2P (offline direct)"
    } else {
        "iroh P2P (online)"
    };

    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "{}  {}",
        paint(color, "1", "TensorNet gateway"),
        paint(color, "36", &format!("http://{parsed}/v1"))
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · public tier · {} · {transport_label}",
        paint(color, "2", "model"),
        model_id,
        engine_kind.label()
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · endpoint {}",
        paint(color, "2", "worker"),
        short_id(&iroh_node.node_id().to_string()),
        short_id(&iroh_node.endpoint_id().to_string())
    );
    let _ = writeln!(out, "  {:<7} {ticket}", paint(color, "2", "ticket"));
    let _ = writeln!(
        out,
        "  {:<7} {peer_count} bootstrap peer(s)",
        paint(color, "2", "peers")
    );
    if revocation_count > 0 {
        let _ = writeln!(
            out,
            "  {:<9} {revocation_count} signed revocation(s)",
            paint(color, "2", "revocations")
        );
    }
    let _ = writeln!(
        out,
        "  {:<7} OpenAI-compatible; point any client at the base URL:",
        paint(color, "2", "usage")
    );
    let _ = writeln!(out, "          export OPENAI_BASE_URL=http://{parsed}/v1");
    let _ = writeln!(out, "  {:<7} Ctrl-C", paint(color, "2", "stop"));
    let _ = out.flush();

    let result = tokio::select! {
        served = tensornet_gateway::serve(listener, Arc::clone(&coordinator)) => served.map_err(|error| {
            CliError::io(
                format!("gateway stopped unexpectedly: {error}"),
                "Check the terminal output above and restart `tensornet serve`.",
            )
        }),
        signal = tokio::signal::ctrl_c() => match signal {
            Ok(()) => {
                let _ = writeln!(out, "  {:<7} shutting down", paint(color, "2", "stop"));
                let _ = out.flush();
                Ok(())
            }
            Err(error) => Err(CliError::io(
                format!("cannot listen for Ctrl-C: {error}"),
                "Stop the process with SIGTERM instead.",
            )),
        },
    };

    drop(coordinator);
    drop(out);
    client.close().await;
    let shutdown_result = iroh_node.shutdown().await.map_err(CliError::from_iroh);
    drop(worker);
    result?;
    shutdown_result
}

fn estimate_context_tokens(prompt: &str) -> u32 {
    let chars = prompt.chars().count();
    let tokens = u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX);
    tokens.max(1)
}

fn short_id(id: &str) -> String {
    if id.len() <= 12 {
        return id.to_owned();
    }
    format!("{}…{}", &id[..4], &id[id.len() - 3..])
}

fn short_digest(digest: &[u8; 32]) -> String {
    hex::encode(&digest[..4])
}

fn commas(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn colors_enabled() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn paint(enabled: bool, code: &str, text: &str) -> String {
    if enabled {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting_helpers() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(288), "288");
        assert_eq!(commas(99_712), "99,712");
        assert_eq!(commas(1_234_567), "1,234,567");
        assert_eq!(short_id("abcdef0123456789"), "abcd…789");
        assert_eq!(short_id("short"), "short");
        assert_eq!(short_digest(&[0xab; 32]), "abababab");
        assert_eq!(estimate_context_tokens(""), 1);
        assert_eq!(estimate_context_tokens("hello tensornet"), 4);
    }

    #[test]
    fn cli_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn median_handles_odd_even_and_empty_inputs() {
        assert_eq!(median(&mut []), 0.0);
        assert_eq!(median(&mut [5.0]), 5.0);
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(round_tenths(137.94), 137.9);
        assert_eq!(round_tenths(137.96), 138.0);
    }

    #[test]
    fn identity_errors_map_to_actionable_help() {
        let cases = [
            (
                IdentityStoreError::InsecurePermissions {
                    path: PathBuf::from("/tmp/key"),
                    mode: 0o644,
                },
                "chmod 600",
            ),
            (
                IdentityStoreError::InsecureDirectory {
                    path: PathBuf::from("/tmp"),
                    reason: "shared".to_owned(),
                },
                "chmod 700",
            ),
            (
                IdentityStoreError::WrongOwner {
                    path: PathBuf::from("/tmp/key"),
                    uid: 1,
                    expected: 2,
                },
                "private directory",
            ),
            (
                IdentityStoreError::InvalidFormat("bad".to_owned()),
                "malformed",
            ),
            (
                IdentityStoreError::AlreadyExists(PathBuf::from("/tmp/key")),
                "--identity-key",
            ),
            (
                IdentityStoreError::NotRegularFile(PathBuf::from("/tmp/key")),
                "regular file",
            ),
            (
                IdentityStoreError::MissingFileName(PathBuf::from("/")),
                "includes a file name",
            ),
        ];
        for (error, expected) in cases {
            let mapped = CliError::from_identity(error);
            assert!(
                mapped.help.contains(expected),
                "expected help to contain {expected:?}, got {:?}",
                mapped.help
            );
        }
    }

    #[test]
    fn iroh_errors_map_to_actionable_help() {
        let cases = [
            (IrohError::Config("bad".to_owned()), "P2P settings"),
            (IrohError::Bind("bad".to_owned()), "--p2p-bind"),
            (IrohError::Connect("bad".to_owned()), "peer tickets"),
            (IrohError::Timeout("bad".to_owned()), "--p2p-offline"),
            (IrohError::Protocol("bad".to_owned()), "protocol"),
            (IrohError::InvalidPeer("bad".to_owned()), "--peer"),
            (IrohError::Manifest("bad".to_owned()), "manifest"),
            (IrohError::Revocation("bad".to_owned()), "--revocation"),
        ];
        for (error, expected) in cases {
            let mapped = CliError::from_iroh(error);
            assert!(
                mapped.help.contains(expected),
                "expected help to contain {expected:?}, got {:?}",
                mapped.help
            );
        }
    }

    #[test]
    fn p2p_bind_applies_only_to_server_endpoint() {
        let bind: SocketAddr = "127.0.0.1:45678".parse().expect("socket addr");
        let (server, client) = p2p_endpoint_options(true, Some(bind));
        assert_eq!(server.bind_addr, Some(bind));
        assert_eq!(
            client.bind_addr,
            Some("127.0.0.1:0".parse().expect("loopback ephemeral")),
            "offline client stays on loopback with an ephemeral port"
        );
        assert!(matches!(server.relay_mode, RelayMode::Disabled));
        assert!(!client.use_n0_discovery);

        let (server, client) = p2p_endpoint_options(false, Some(bind));
        assert_eq!(server.bind_addr, Some(bind));
        assert_eq!(client.bind_addr, None);
        assert!(client.use_n0_discovery);
    }

    #[test]
    fn engine_labels_are_stable() {
        assert_eq!(EngineKind::Mock.tag(), "mock");
        assert_eq!(EngineKind::Llama.tag(), "llama");
        assert_eq!(EngineKind::Mock.label(), "mock engine");
        assert_eq!(EngineKind::Llama.label(), "llama.cpp engine");
    }

    #[test]
    fn revoke_reason_mapping() {
        assert_eq!(
            RevokeReasonArg::Retired.revocation_reason(),
            RevocationReason::Retired
        );
        assert_eq!(
            RevokeReasonArg::Compromised.revocation_reason(),
            RevocationReason::Compromised
        );
        assert_eq!(
            RevokeReasonArg::Superseded.revocation_reason(),
            RevocationReason::Superseded
        );
    }

    #[test]
    fn revocation_canonicalization_and_self_check() {
        let now = unix_ms_now().expect("clock");
        let first = Identity::from_seed([201u8; 32]);
        let second = Identity::from_seed([202u8; 32]);
        let token_for = |identity: &Identity, issued: u64| {
            SignedRevocation::sign(
                identity,
                Revocation {
                    schema: REVOCATION_SCHEMA_V1,
                    node_id: identity.node_id(),
                    issued_unix_ms: issued,
                    reason: RevocationReason::Retired,
                },
            )
            .expect("sign revocation")
        };
        let first_old = token_for(&first, now.saturating_sub(10).max(1));
        let first_new = token_for(&first, now);
        let second_token = token_for(&second, now);
        let canonical = canonicalize_revocations(vec![
            first_new.clone(),
            second_token.clone(),
            first_old.clone(),
            first_new.clone(),
        ]);
        assert_eq!(canonical.len(), 2, "duplicates collapse per node id");
        assert!(canonical.contains(&first_old), "smallest issued wins");
        assert!(canonical.contains(&second_token));

        let error = check_self_revocation(first.node_id(), &canonical)
            .expect_err("own identity token must be rejected");
        assert!(error.message.contains("own identity"));
        assert!(error.help.contains("--identity-key"));
        check_self_revocation(NodeId::new([203u8; 32]), &canonical)
            .expect("other identity is fine");
    }

    #[test]
    fn revoke_and_revocation_flags_parse() {
        let parsed = Cli::try_parse_from([
            "tensornet",
            "revoke",
            "--identity-key",
            "/tmp/worker.key",
            "--reason",
            "compromised",
        ])
        .expect("parse revoke");
        match parsed.command {
            Command::Revoke {
                identity_key,
                reason,
            } => {
                assert_eq!(identity_key, PathBuf::from("/tmp/worker.key"));
                assert_eq!(reason, RevokeReasonArg::Compromised);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let error = Cli::try_parse_from([
            "tensornet",
            "serve",
            "--revocation",
            "tensornet-revoke-v1:00",
        ])
        .expect_err("--revocation requires --p2p");
        assert!(error.to_string().contains("--p2p"), "{error}");

        let parsed = Cli::try_parse_from([
            "tensornet",
            "serve",
            "--p2p",
            "--revocation",
            "tensornet-revoke-v1:00",
        ])
        .expect("parse serve with revocation");
        match parsed.command {
            Command::Serve {
                p2p, revocations, ..
            } => {
                assert!(p2p);
                assert_eq!(revocations, vec!["tensornet-revoke-v1:00".to_owned()]);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
