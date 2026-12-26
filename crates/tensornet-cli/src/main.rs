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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand, ValueEnum};
use miette::Diagnostic;
use tensornet_audit::{AuditStore, AuditStoreConfig, AuditStoreError};
use tensornet_core::{ChatMessage, GenerateRequest, ModelProfile, NodeId, RequestId};
use tensornet_crypto::{Identity, digest as crypto_digest, messages_digest};
use tensornet_engine::{Engine, EngineError, MockEngine};
use tensornet_identity::IdentityStoreError;
use tensornet_iroh::{
    ConnectionPoolStats, DEFAULT_INFER_TIMEOUT, EndpointAddr, EndpointOptions, IrohClient,
    IrohClientConfig, IrohError, IrohNode, IrohServerConfig, MeshClientConfig, MeshServerConfig,
    RelayMode, SecretKey, decode_mesh_invite_token, decode_mesh_revocation_token,
    decode_peer_ticket, decode_revocation_token, encode_mesh_invite_token,
    encode_mesh_revocation_token, encode_peer_ticket, encode_revocation_token,
};
use tensornet_ledger::{Ledger, LedgerError};
use tensornet_llama::{LlamaConfig, LlamaError, LlamaServerEngine};
use tensornet_net::{
    Directory, InferRequest, InferResponse, MAX_MESH_INVITE_TTL_MS, MAX_MESH_REVOCATIONS,
    MESH_SCHEMA_V1, MeshDelegation, MeshId, MeshInvite, MeshRevocation, MeshRevocationSubject,
    NetError, NodeTransport, REVOCATION_SCHEMA_V1, RemoteErrorCode, Revocation, RevocationReason,
    SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest, SignedRevocation, unix_ms_now,
};
use tensornet_node::local::{
    LocalSwarm, LocalSwarmConfig, build_coordinator_from_with_ledger, build_local_swarm,
    build_swarm_with_config, build_swarm_with_engine, build_swarm_with_worker_identity,
    default_device_profile, detected_device_profile,
};
use tensornet_node::{AuditReplayStatus, ChatOutcome, ChatRequest, NodeError, Worker};
use tensornet_store::{Store, StoreError};
use thiserror::Error;
use tokio::task::JoinSet;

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
        /// Persistent local state directory (0700, single writer: keys, ledger, audit records, P2P caches)
        #[arg(long)]
        state_dir: Option<PathBuf>,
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
        /// Persistent local state directory (0700, single writer: keys, ledger, audit records, P2P caches)
        #[arg(long)]
        state_dir: Option<PathBuf>,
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
        /// In --p2p mode, signed mesh invitation token (tensornet-mesh-invite-v1:...)
        #[arg(long, requires = "p2p")]
        mesh_invite: Option<String>,
        /// In --p2p mesh mode, signed mesh-authority revocation token (tensornet-mesh-revoke-v1:...); repeatable, requires --mesh-invite
        #[arg(long = "mesh-revocation", requires = "mesh_invite")]
        mesh_revocations: Vec<String>,
    },
    /// Print the full node id for an identity key (load or create)
    Id {
        /// Identity key file (loaded or created with 0600 in a private directory)
        #[arg(long)]
        identity_key: PathBuf,
    },
    /// Private mesh authority and invitation tools
    Mesh {
        #[command(subcommand)]
        command: MeshCommand,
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
    /// Benchmark peer network inference latency, throughput and signed receipts
    BenchNet(BenchNetArgs),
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

#[derive(Debug, Clone, clap::Args)]
struct BenchNetArgs {
    /// Peer ticket of the node to benchmark (tensornet-peer-v1:...)
    #[arg(long)]
    peer: String,
    /// Prompt sent for every request
    #[arg(long, default_value = "Name the capital of France in one word.")]
    prompt: String,
    /// Model id (default: first model in the peer's verified manifest)
    #[arg(long)]
    model: Option<String>,
    /// Maximum output tokens per request (1..=256)
    #[arg(long, default_value_t = 8)]
    max_tokens: u32,
    /// Number of measured requests (1..=10000)
    #[arg(long, default_value_t = 20)]
    requests: u32,
    /// Concurrent in-flight requests (1..=256, <= requests)
    #[arg(long, default_value_t = 1)]
    concurrency: u32,
    /// Warmup requests before measuring (0..=100)
    #[arg(long, default_value_t = 1)]
    warmup: u32,
    /// Use streaming inference instead of one-shot inference
    #[arg(long)]
    stream: bool,
    /// Direct-only offline mode (no relays/DNS; peer ticket must carry direct addresses)
    #[arg(long)]
    offline: bool,
    /// Optional UDP client bind address (e.g. 127.0.0.1:0)
    #[arg(long)]
    bind: Option<SocketAddr>,
    /// Print the result as JSON
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum MeshCommand {
    /// Create or load a mesh authority key and print its mesh id
    Init {
        /// Mesh authority key file (loaded or created; 0600 in a private directory)
        #[arg(long)]
        mesh_key: PathBuf,
    },
    /// Issue an identity-bound expiring mesh invitation token
    Invite {
        /// Existing mesh authority key file (loaded only; never created)
        #[arg(long)]
        mesh_key: PathBuf,
        /// Invited node id (64 hex characters from `tensornet id`)
        #[arg(long)]
        invitee: String,
        /// Invitation lifetime in hours (1..=720, default 24)
        #[arg(long, default_value_t = 24)]
        ttl_hours: u64,
    },
    /// Sign a mesh-authority revocation token for a member or invite nonce
    Revoke {
        /// Existing mesh authority key file (loaded only; never created)
        #[arg(long)]
        mesh_key: PathBuf,
        /// Member node id to revoke (64 hex characters)
        #[arg(long, conflicts_with = "invite_id")]
        member: Option<String>,
        /// Invite nonce/id to revoke (32 hex characters)
        #[arg(long)]
        invite_id: Option<String>,
        /// Reason recorded in the signed revocation
        #[arg(long, value_enum, default_value_t = RevokeReasonArg::Retired)]
        reason: RevokeReasonArg,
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
            NodeError::Audit(_) => {
                "The worker's answer failed audit replay verification and was not settled."
            }
            NodeError::AuditStore(_) => {
                "Check --state-dir permissions, disk space, and state integrity; audit evidence is persisted before settlement and corrupt state is never reset automatically."
            }
            NodeError::Ledger(LedgerError::Persistence(_) | LedgerError::Corrupt(_)) => {
                "Check --state-dir permissions, disk space, and state integrity; corrupt ledger state is never reset automatically."
            }
            NodeError::Ledger(_) => {
                "Check available credits, stake, request size, and that the client and worker identities differ; no ledger error settles."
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
            IrohError::State(_) => {
                "Check --state-dir permissions, disk space, and that the stored state belongs to this node and mesh; corrupt state is never reset automatically."
            }
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn from_store(error: StoreError) -> Self {
        let help = match &error {
            StoreError::Locked(_) => {
                "Another tensornet process is using this --state-dir; stop it or choose another directory."
            }
            StoreError::AlreadyClaimed(_) => {
                "A state snapshot is already open by another in-process cache; share the cache handle instead of opening a second writer."
            }
            StoreError::InsecureDirectory { .. }
            | StoreError::InsecurePermissions { .. }
            | StoreError::WrongOwner { .. } => {
                "Use a private state directory owned by you (chmod 700 <dir>) and regular state files with no group/other permission bits."
            }
            StoreError::NotRegularFile(_) => {
                "Pass --state-dir containing regular files (not symlinks, sockets, or directories named like state files)."
            }
            StoreError::Corrupt { .. }
            | StoreError::UnsupportedVersion { .. }
            | StoreError::Sequence { .. }
            | StoreError::TooLarge { .. } => {
                "The state directory is corrupt, incompatible, or exceeds size limits; restore it from backup or use a fresh --state-dir (state is never reset automatically)."
            }
            StoreError::Io { .. }
            | StoreError::AlreadyExists(_)
            | StoreError::WalNotReplayed(_)
            | StoreError::Poisoned(_)
            | StoreError::InvalidName(_)
            | StoreError::UnsupportedPlatform(_) => {
                "Check that --state-dir is writable with free disk space and supported on this platform; do not delete state files unless intentionally resetting."
            }
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn from_audit_store(error: AuditStoreError) -> Self {
        Self {
            message: error.to_string(),
            help: "Check --state-dir permissions, disk space, and state integrity; corrupt audit state is never reset automatically. Use a fresh --state-dir only when intentionally resetting local state."
                .to_owned(),
        }
    }

    fn from_ledger(error: LedgerError) -> Self {
        Self::from_node(NodeError::Ledger(error))
    }

    fn io(message: String, help: &str) -> Self {
        Self {
            message: message.to_owned(),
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
    state_dir: Option<PathBuf>,
    p2p: bool,
    p2p_offline: bool,
    p2p_bind: Option<SocketAddr>,
    peers: Vec<String>,
    revocations: Vec<String>,
    mesh_invite: Option<String>,
    mesh_revocations: Vec<String>,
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
            state_dir,
        } => {
            run_demo(
                &prompt,
                max_tokens,
                json,
                model,
                llama_server,
                threads,
                identity_key,
                state_dir,
            )
            .await
        }
        Command::Serve {
            addr,
            model,
            llama_server,
            threads,
            identity_key,
            state_dir,
            p2p,
            p2p_offline,
            p2p_bind,
            peers,
            revocations,
            mesh_invite,
            mesh_revocations,
        } => {
            run_serve(ServeArgs {
                addr,
                model,
                llama_server,
                threads,
                identity_key,
                state_dir,
                p2p,
                p2p_offline,
                p2p_bind,
                peers,
                revocations,
                mesh_invite,
                mesh_revocations,
            })
            .await
        }
        Command::Id { identity_key } => run_id(&identity_key),
        Command::Mesh { command } => match command {
            MeshCommand::Init { mesh_key } => run_mesh_init(&mesh_key),
            MeshCommand::Invite {
                mesh_key,
                invitee,
                ttl_hours,
            } => run_mesh_invite(&mesh_key, &invitee, ttl_hours),
            MeshCommand::Revoke {
                mesh_key,
                member,
                invite_id,
                reason,
            } => run_mesh_revoke(&mesh_key, member.as_deref(), invite_id.as_deref(), reason),
        },
        Command::Revoke {
            identity_key,
            reason,
        } => run_revoke(&identity_key, reason),
        Command::BenchNet(args) => run_bench_net(args).await,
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

struct SwarmState {
    _store: Arc<Store>,
    worker_identity: Arc<Identity>,
    client_identity: Arc<Identity>,
    ledger: Ledger,
    audit_store: AuditStore,
}

fn open_local_state(state_dir: &Path, identity_key: Option<&Path>) -> Result<SwarmState, CliError> {
    let store = Arc::new(Store::open(state_dir).map_err(CliError::from_store)?);
    let worker_key = identity_key
        .map(Path::to_path_buf)
        .unwrap_or_else(|| state_dir.join("worker.key"));
    let worker_identity =
        Arc::new(tensornet_identity::load_or_create(&worker_key).map_err(CliError::from_identity)?);
    let client_identity = Arc::new(
        tensornet_identity::load_or_create(&state_dir.join("client.key"))
            .map_err(CliError::from_identity)?,
    );
    let ledger = Ledger::open(Arc::clone(&store)).map_err(CliError::from_ledger)?;
    let audit_store = AuditStore::open(Arc::clone(&store), AuditStoreConfig::default())
        .map_err(CliError::from_audit_store)?;
    Ok(SwarmState {
        _store: store,
        worker_identity,
        client_identity,
        ledger,
        audit_store,
    })
}

async fn build_swarm(
    model: Option<PathBuf>,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
    identity_key: Option<PathBuf>,
    audit_bps: u16,
    state_dir: Option<&Path>,
) -> Result<(LocalSwarm, EngineKind), CliError> {
    let state = match state_dir {
        Some(dir) => Some(open_local_state(dir, identity_key.as_deref())?),
        None => None,
    };
    let worker_identity = if state.is_none() {
        match &identity_key {
            Some(path) => Some(Arc::new(
                tensornet_identity::load_or_create(path).map_err(CliError::from_identity)?,
            )),
            None => None,
        }
    } else {
        None
    };
    let Some(model_path) = model else {
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let swarm = match state {
            Some(state) => {
                let SwarmState {
                    _store,
                    worker_identity,
                    client_identity,
                    ledger,
                    audit_store,
                } = state;
                build_swarm_with_config(LocalSwarmConfig {
                    engine,
                    worker_identity,
                    client_identity,
                    device: default_device_profile(),
                    ledger,
                    starter_credit: 100_000,
                    audit_bps,
                    audit_store: Some(audit_store),
                })
                .await
            }
            None => match worker_identity {
                Some(identity) => {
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
            },
        }
        .map_err(CliError::from_node)?;
        return Ok((swarm, EngineKind::Mock));
    };
    let engine = start_llama_engine(model_path, llama_server, threads).await?;
    let engine: Arc<dyn Engine> = Arc::new(engine);
    let device = detected_device_profile();
    let swarm = match state {
        Some(state) => {
            let SwarmState {
                _store,
                worker_identity,
                client_identity,
                ledger,
                audit_store,
            } = state;
            build_swarm_with_config(LocalSwarmConfig {
                engine,
                worker_identity,
                client_identity,
                device,
                ledger,
                starter_credit: 100_000,
                audit_bps,
                audit_store: Some(audit_store),
            })
            .await
        }
        None => match worker_identity {
            Some(identity) => {
                build_swarm_with_worker_identity(engine, identity, device, 100_000, audit_bps).await
            }
            None => build_swarm_with_engine(engine, device, 100_000, audit_bps).await,
        },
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

fn round_three(value: f64) -> f64 {
    (value * 1_000.0).round() / 1_000.0
}

fn percentile_nearest_rank(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((percentile / 100.0) * sorted.len() as f64).ceil();
    let index = (rank.max(1.0) as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}

struct BenchNetParams {
    peer_addr: EndpointAddr,
    peer_node: NodeId,
    prompt: String,
    model: Option<String>,
    max_tokens: u32,
    requests: u32,
    concurrency: u32,
    warmup: u32,
    stream: bool,
    offline: bool,
    bind: Option<SocketAddr>,
    json: bool,
}

fn validate_bench_net_args(args: BenchNetArgs) -> Result<BenchNetParams, CliError> {
    let BenchNetArgs {
        peer,
        prompt,
        model,
        max_tokens,
        requests,
        concurrency,
        warmup,
        stream,
        offline,
        bind,
        json,
    } = args;
    let peer_addr = decode_peer_ticket(&peer).map_err(CliError::from_iroh)?;
    let peer_node = NodeId::new(*peer_addr.id.as_bytes());
    if prompt.trim().is_empty() {
        return Err(CliError::io(
            "--prompt must not be empty".to_owned(),
            "Pass a non-empty prompt for each benchmark request.",
        ));
    }
    let max_allowed = tensornet_gateway::GATEWAY_MAX_TOKENS;
    if !(1..=max_allowed).contains(&max_tokens) {
        return Err(CliError::io(
            format!("--max-tokens must be 1..={max_allowed}, got {max_tokens}"),
            "Pass --max-tokens between 1 and 256.",
        ));
    }
    if !(1..=10_000).contains(&requests) {
        return Err(CliError::io(
            format!("--requests must be 1..=10000, got {requests}"),
            "Pass --requests between 1 and 10000.",
        ));
    }
    if !(1..=256).contains(&concurrency) {
        return Err(CliError::io(
            format!("--concurrency must be 1..=256, got {concurrency}"),
            "Pass --concurrency between 1 and 256.",
        ));
    }
    if concurrency > requests {
        return Err(CliError::io(
            format!("--concurrency must be <= --requests ({requests}), got {concurrency}"),
            "Lower --concurrency or raise --requests.",
        ));
    }
    if warmup > 100 {
        return Err(CliError::io(
            format!("--warmup must be 0..=100, got {warmup}"),
            "Pass --warmup between 0 and 100.",
        ));
    }
    let total = requests.saturating_add(warmup);
    if total > 10_100 {
        return Err(CliError::io(
            format!("--requests + --warmup must be <= 10100, got {total}"),
            "Lower --requests or --warmup.",
        ));
    }
    let model = match model {
        Some(model) => {
            if model.trim().is_empty() {
                return Err(CliError::io(
                    "--model must not be blank".to_owned(),
                    "Omit --model to use the peer's first model or pass a valid model id.",
                ));
            }
            if model.trim() != model {
                return Err(CliError::io(
                    "--model must not have leading or trailing whitespace".to_owned(),
                    "Pass the exact model id advertised by the peer.",
                ));
            }
            tensornet_core::validate_model_id(&model).map_err(|err| {
                CliError::io(
                    format!("--model is not a valid model id: {err}"),
                    "Pass a valid model id or omit --model.",
                )
            })?;
            Some(model)
        }
        None => None,
    };
    Ok(BenchNetParams {
        peer_addr,
        peer_node,
        prompt,
        model,
        max_tokens,
        requests,
        concurrency,
        warmup,
        stream,
        offline,
        bind,
        json,
    })
}

#[derive(Debug)]
struct BenchSample {
    latency_ms: f64,
    deltas: u64,
    accepted_tokens: u32,
}

enum BenchAttemptError {
    Net(NetError),
    Verify(String),
}

#[derive(Default)]
struct BenchRetryCounters {
    overload_rejections_total: AtomicU64,
    retries_total: AtomicU64,
}

struct BenchNetReport {
    peer: NodeId,
    model: String,
    mode: &'static str,
    prompt: String,
    max_tokens: u32,
    requests: u32,
    warmup: u32,
    concurrency: u32,
    wall_ms: f64,
    throughput_rps: f64,
    latency_min_ms: f64,
    latency_p50_ms: f64,
    latency_p95_ms: f64,
    latency_p99_ms: f64,
    latency_max_ms: f64,
    retries_total: u64,
    overload_rejections_total: u64,
    completion_tokens_total: u64,
    output_tokens_per_second: f64,
    stream_deltas_total: u64,
    directory_ms: f64,
    pool: ConnectionPoolStats,
}

impl BenchNetReport {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "peer": self.peer.to_string(),
            "model": self.model,
            "mode": self.mode,
            "prompt": self.prompt,
            "max_tokens": self.max_tokens,
            "requests": self.requests,
            "warmup": self.warmup,
            "concurrency": self.concurrency,
            "wall_ms": self.wall_ms,
            "throughput_rps": self.throughput_rps,
            "latency_ms": {
                "min": self.latency_min_ms,
                "p50": self.latency_p50_ms,
                "p95": self.latency_p95_ms,
                "p99": self.latency_p99_ms,
                "max": self.latency_max_ms,
            },
            "retries_total": self.retries_total,
            "overload_rejections_total": self.overload_rejections_total,
            "completion_tokens_total": self.completion_tokens_total,
            "output_tokens_per_second": self.output_tokens_per_second,
            "stream_deltas_total": self.stream_deltas_total,
            "directory_ms": self.directory_ms,
            "pool": self.pool,
        })
    }
}

fn bench_net_request(prompt: &str, model_id: &str, max_tokens: u32) -> InferRequest {
    InferRequest {
        request_id: RequestId::new_random(),
        model: model_id.to_owned(),
        messages: vec![ChatMessage::new("user", prompt)],
        max_tokens,
        context_tokens: estimate_context_tokens(prompt),
    }
}

fn verify_bench_response(
    request: &InferRequest,
    response: &InferResponse,
    manifest: &SignedNodeManifest,
    peer: NodeId,
    model: &ModelProfile,
    max_tokens: u32,
) -> Result<u32, String> {
    if response.request_id != request.request_id {
        return Err(format!(
            "response request id {} does not match request {}",
            response.request_id, request.request_id
        ));
    }
    let receipt = &response.receipt;
    tensornet_trust::verify_chain(
        &request.request_id,
        std::slice::from_ref(receipt),
        Some(model.layers),
    )
    .map_err(|err| format!("receipt chain failed: {err}"))?;
    if receipt.signer != peer {
        return Err(format!(
            "receipt signer {} does not match peer {peer}",
            receipt.signer
        ));
    }
    let now = unix_ms_now().map_err(|err| format!("clock error: {err}"))?;
    manifest
        .verify_at(now)
        .map_err(|err| format!("peer manifest invalid at verification time: {err}"))?;
    if receipt.body.model_digest != model.digest {
        return Err("receipt model digest does not match the manifest model".to_owned());
    }
    if receipt.body.engine_digest != manifest.manifest.engine_digest {
        return Err("receipt engine digest does not match the manifest".to_owned());
    }
    let input_digest =
        messages_digest(&request.messages).map_err(|err| format!("input digest failed: {err}"))?;
    if receipt.body.input_digest != input_digest {
        return Err("receipt input digest mismatch".to_owned());
    }
    let output_digest = crypto_digest(response.output.as_bytes());
    if receipt.body.output_digest != output_digest {
        return Err("receipt output digest mismatch".to_owned());
    }
    if response.completion_tokens != receipt.body.accepted_tokens {
        return Err(format!(
            "response completion_tokens {} does not match signed accepted_tokens {}",
            response.completion_tokens, receipt.body.accepted_tokens
        ));
    }
    if receipt.body.accepted_tokens > max_tokens {
        return Err(format!(
            "signed accepted_tokens {} exceeds max_tokens {max_tokens}",
            receipt.body.accepted_tokens
        ));
    }
    Ok(receipt.body.accepted_tokens)
}

fn is_retryable_overload(error: &NetError) -> bool {
    matches!(
        error,
        NetError::Remote(remote)
            if remote.code == RemoteErrorCode::Overloaded
                && (remote.message == "inference rate limit exceeded"
                    || remote.message == "too many in-flight requests")
    )
}

fn bench_net_failure(context: &str, error: NetError) -> CliError {
    let help = match &error {
        NetError::Remote(remote) if remote.code == RemoteErrorCode::Overloaded => {
            "The peer applied backpressure or abuse limits; lower --concurrency/--requests or tune the server AbuseConfig."
        }
        _ => {
            "Check the peer ticket, network reachability (or use --offline with direct addresses), and peer logs."
        }
    };
    CliError::io(format!("{context}: {error}"), help)
}

async fn bench_attempt(
    client: &IrohClient,
    peer: NodeId,
    manifest: &SignedNodeManifest,
    model: &ModelProfile,
    request: InferRequest,
    stream: bool,
) -> Result<BenchSample, BenchAttemptError> {
    let started = Instant::now();
    let (response, deltas) = if stream {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
        let drain = tokio::spawn(async move {
            let mut count = 0u64;
            while rx.recv().await.is_some() {
                count += 1;
            }
            count
        });
        let result = client.infer_stream(peer, request.clone(), tx).await;
        let deltas = drain.await.unwrap_or(0);
        match result {
            Ok(response) => (response, deltas),
            Err(error) => return Err(BenchAttemptError::Net(error)),
        }
    } else {
        match client.infer(peer, request.clone()).await {
            Ok(response) => (response, 0),
            Err(error) => return Err(BenchAttemptError::Net(error)),
        }
    };
    let latency_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let accepted_tokens = verify_bench_response(
        &request,
        &response,
        manifest,
        peer,
        model,
        request.max_tokens,
    )
    .map_err(BenchAttemptError::Verify)?;
    Ok(BenchSample {
        latency_ms,
        deltas,
        accepted_tokens,
    })
}

fn bench_retry_deadline_error() -> CliError {
    CliError::io(
        format!(
            "benchmark request exceeded the {DEFAULT_INFER_TIMEOUT:?} retry deadline under backpressure"
        ),
        "Lower --concurrency/--requests or tune the server abuse limits.",
    )
}

async fn bench_with_retry(
    client: &IrohClient,
    params: &BenchNetParams,
    manifest: &SignedNodeManifest,
    model: &ModelProfile,
    counters: &BenchRetryCounters,
) -> Result<BenchSample, CliError> {
    let deadline = tokio::time::Instant::now() + DEFAULT_INFER_TIMEOUT;
    let mut backoff = Duration::from_millis(50);
    let mut attempts = 0u32;
    loop {
        attempts += 1;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Err(bench_retry_deadline_error());
        }
        let request = bench_net_request(&params.prompt, &model.id, params.max_tokens);
        let attempt = tokio::time::timeout(
            remaining,
            bench_attempt(
                client,
                params.peer_node,
                manifest,
                model,
                request,
                params.stream,
            ),
        )
        .await;
        let result = match attempt {
            Ok(result) => result,
            Err(_) => return Err(bench_retry_deadline_error()),
        };
        match result {
            Ok(sample) => {
                if attempts > 1 {
                    counters.retries_total.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(sample);
            }
            Err(BenchAttemptError::Net(error)) if is_retryable_overload(&error) => {
                counters
                    .overload_rejections_total
                    .fetch_add(1, Ordering::Relaxed);
                let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
                if remaining.is_zero() {
                    return Err(bench_retry_deadline_error());
                }
                tokio::time::sleep(backoff.min(remaining)).await;
                if tokio::time::Instant::now() >= deadline {
                    return Err(bench_retry_deadline_error());
                }
                backoff = backoff.saturating_mul(2).min(Duration::from_millis(500));
            }
            Err(BenchAttemptError::Net(error)) => {
                return Err(bench_net_failure("inference request failed", error));
            }
            Err(BenchAttemptError::Verify(message)) => {
                return Err(CliError::io(
                    format!("response verification failed: {message}"),
                    "The peer returned an unverifiable receipt; do not trust or settle this response.",
                ));
            }
        }
    }
}

async fn run_bench_net_measured(
    client: Arc<IrohClient>,
    params: Arc<BenchNetParams>,
) -> Result<BenchNetReport, CliError> {
    let directory_started = Instant::now();
    let view = client
        .directory_view()
        .await
        .map_err(|error| bench_net_failure("directory query failed", error))?;
    let directory_ms = round_three(directory_started.elapsed().as_secs_f64() * 1_000.0);
    let now = unix_ms_now().map_err(|err| {
        CliError::io(
            format!("system clock error: {err}"),
            "Check the system clock.",
        )
    })?;
    let manifest = view
        .manifests
        .into_iter()
        .find(|manifest| manifest.manifest.node_id == params.peer_node)
        .ok_or_else(|| {
            CliError::io(
                format!(
                    "peer {} manifest not found in the verified directory view",
                    params.peer_node
                ),
                "Confirm --peer is the ticket printed by the target node and its manifest is valid.",
            )
        })?;
    manifest.verify_at(now).map_err(|err| {
        CliError::io(
            format!("peer manifest failed verification: {err}"),
            "Check the peer clock/manifest and retry.",
        )
    })?;
    let model = match params.model.as_ref() {
        Some(model_id) => manifest
            .manifest
            .models
            .iter()
            .find(|model| &model.id == model_id)
            .cloned()
            .ok_or_else(|| {
                let offered: Vec<&str> = manifest
                    .manifest
                    .models
                    .iter()
                    .map(|model| model.id.as_str())
                    .collect();
                CliError::io(
                    format!(
                        "model {model_id} is not offered by peer {} (available: {})",
                        params.peer_node,
                        offered.join(", ")
                    ),
                    "Pass --model with one of the peer's offered model ids.",
                )
            })?,
        None => manifest.manifest.models.first().cloned().ok_or_else(|| {
            CliError::io(
                format!("peer {} manifest offers no models", params.peer_node),
                "The peer must advertise at least one model.",
            )
        })?,
    };
    let manifest = Arc::new(manifest);
    let model = Arc::new(model);

    // Warmup uses its own retry counters; reported retry/overload totals cover
    // only the measured phase whose wall clock starts before workers spawn.
    let warmup_counters = BenchRetryCounters::default();
    for _ in 0..params.warmup {
        let _ = bench_with_retry(
            client.as_ref(),
            params.as_ref(),
            manifest.as_ref(),
            model.as_ref(),
            &warmup_counters,
        )
        .await?;
    }

    let counters = Arc::new(BenchRetryCounters::default());
    let wall_started = Instant::now();
    let next_index = Arc::new(AtomicU32::new(0));
    let failed = Arc::new(AtomicBool::new(false));
    let mut workers = JoinSet::new();
    for _ in 0..params.concurrency {
        let client = Arc::clone(&client);
        let params = Arc::clone(&params);
        let manifest = Arc::clone(&manifest);
        let model = Arc::clone(&model);
        let counters = Arc::clone(&counters);
        let next_index = Arc::clone(&next_index);
        let failed = Arc::clone(&failed);
        workers.spawn(async move {
            let mut samples = Vec::new();
            loop {
                if failed.load(Ordering::SeqCst) {
                    break;
                }
                let index = next_index.fetch_add(1, Ordering::SeqCst);
                if index >= params.requests {
                    break;
                }
                match bench_with_retry(
                    client.as_ref(),
                    params.as_ref(),
                    manifest.as_ref(),
                    model.as_ref(),
                    counters.as_ref(),
                )
                .await
                {
                    Ok(sample) => samples.push(sample),
                    Err(error) => {
                        failed.store(true, Ordering::SeqCst);
                        return Err(error);
                    }
                }
            }
            Ok(samples)
        });
    }

    let mut samples = Vec::new();
    let mut failure: Option<CliError> = None;
    while let Some(joined) = workers.join_next().await {
        match joined {
            Ok(Ok(mut worker_samples)) => samples.append(&mut worker_samples),
            Ok(Err(error)) => {
                if failure.is_none() {
                    failure = Some(error);
                }
                workers.abort_all();
            }
            Err(join_error) => {
                if join_error.is_panic() {
                    workers.abort_all();
                    if failure.is_none() {
                        failure = Some(CliError::io(
                            "benchmark worker task panicked".to_owned(),
                            "Retry the benchmark; report this bug if it repeats.",
                        ));
                    }
                }
            }
        }
    }
    let wall_secs = wall_started.elapsed().as_secs_f64();
    if let Some(error) = failure {
        return Err(error);
    }
    if samples.len() != params.requests as usize {
        return Err(CliError::io(
            format!(
                "benchmark completed {} of {} requests",
                samples.len(),
                params.requests
            ),
            "Retry the benchmark; the run was interrupted.",
        ));
    }
    let wall_ms = wall_secs * 1_000.0;
    let mut latencies: Vec<f64> = samples.iter().map(|sample| sample.latency_ms).collect();
    latencies.sort_by(f64::total_cmp);
    let wall_safe = if wall_secs > 0.0 {
        wall_secs
    } else {
        f64::EPSILON
    };
    let completion_tokens_total: u64 = samples
        .iter()
        .map(|sample| u64::from(sample.accepted_tokens))
        .sum();
    let stream_deltas_total: u64 = samples.iter().map(|sample| sample.deltas).sum();
    Ok(BenchNetReport {
        peer: params.peer_node,
        model: model.id.clone(),
        mode: if params.stream {
            "stream"
        } else {
            "non-stream"
        },
        prompt: params.prompt.clone(),
        max_tokens: params.max_tokens,
        requests: params.requests,
        warmup: params.warmup,
        concurrency: params.concurrency,
        wall_ms: round_three(wall_ms),
        throughput_rps: round_three(params.requests as f64 / wall_safe),
        latency_min_ms: round_three(latencies[0]),
        latency_p50_ms: round_three(percentile_nearest_rank(&latencies, 50.0)),
        latency_p95_ms: round_three(percentile_nearest_rank(&latencies, 95.0)),
        latency_p99_ms: round_three(percentile_nearest_rank(&latencies, 99.0)),
        latency_max_ms: round_three(latencies[latencies.len() - 1]),
        retries_total: counters.retries_total.load(Ordering::Relaxed),
        overload_rejections_total: counters.overload_rejections_total.load(Ordering::Relaxed),
        completion_tokens_total,
        output_tokens_per_second: round_three(completion_tokens_total as f64 / wall_safe),
        stream_deltas_total,
        directory_ms,
        pool: client.pool_stats(),
    })
}

fn human_prompt_preview(prompt: &str) -> String {
    let single_line: String = prompt
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    if single_line.chars().count() <= 80 {
        single_line
    } else {
        let mut preview: String = single_line.chars().take(77).collect();
        preview.push_str("...");
        preview
    }
}

fn format_bench_net_human(report: &BenchNetReport, color: bool) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "{}", paint(color, "1", "TensorNet network benchmark"));
    let _ = writeln!(out, "  {:<12} {}", paint(color, "2", "peer"), report.peer);
    let _ = writeln!(out, "  {:<12} {}", paint(color, "2", "model"), report.model);
    let _ = writeln!(out, "  {:<12} {}", paint(color, "2", "mode"), report.mode);
    let _ = writeln!(
        out,
        "  {:<12} {}",
        paint(color, "2", "prompt"),
        human_prompt_preview(&report.prompt)
    );
    let _ = writeln!(
        out,
        "  {:<12} {}",
        paint(color, "2", "max-tokens"),
        report.max_tokens
    );
    let _ = writeln!(
        out,
        "  {:<12} {} request(s), concurrency {}, warmup {}",
        paint(color, "2", "load"),
        report.requests,
        report.concurrency,
        report.warmup
    );
    let _ = writeln!(
        out,
        "  {:<12} {:.3} ms · {:.3} req/s",
        paint(color, "2", "wall"),
        report.wall_ms,
        report.throughput_rps
    );
    let _ = writeln!(
        out,
        "  {:<12} min {:.3} · p50 {:.3} · p95 {:.3} · p99 {:.3} · max {:.3} ms",
        paint(color, "2", "latency"),
        report.latency_min_ms,
        report.latency_p50_ms,
        report.latency_p95_ms,
        report.latency_p99_ms,
        report.latency_max_ms
    );
    let _ = writeln!(
        out,
        "  {:<12} {} signed token(s) · {:.3} tok/s · {} stream delta(s)",
        paint(color, "2", "tokens"),
        report.completion_tokens_total,
        report.output_tokens_per_second,
        report.stream_deltas_total
    );
    let _ = writeln!(
        out,
        "  {:<12} {} retried request(s), {} overload rejection(s)",
        paint(color, "2", "retries"),
        report.retries_total,
        report.overload_rejections_total
    );
    let _ = writeln!(
        out,
        "  {:<12} {:.3} ms",
        paint(color, "2", "directory"),
        report.directory_ms
    );
    let _ = writeln!(
        out,
        "  {:<12} opened {}, reused {}, open {}, replaced {}, evicted {}, pool-full {}",
        paint(color, "2", "pool"),
        report.pool.connections_opened_total,
        report.pool.connections_reused_total,
        report.pool.connections_open,
        report.pool.connections_replaced_total,
        report.pool.connections_evicted_total,
        report.pool.pool_full_errors_total
    );
    out
}

fn print_bench_net_report(report: &BenchNetReport) {
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = write!(out, "{}", format_bench_net_human(report, color));
}

async fn run_bench_net(args: BenchNetArgs) -> Result<(), CliError> {
    let params = Arc::new(validate_bench_net_args(args)?);
    let endpoint_options = if params.offline {
        EndpointOptions {
            bind_addr: params.bind,
            ..EndpointOptions::offline_direct()
        }
    } else {
        EndpointOptions {
            bind_addr: params.bind,
            ..EndpointOptions::default()
        }
    };
    let client_config = IrohClientConfig {
        endpoint: endpoint_options,
        ..IrohClientConfig::default()
    };
    let client = Arc::new(
        IrohClient::bind(
            SecretKey::generate(),
            client_config,
            vec![params.peer_addr.clone()],
        )
        .await
        .map_err(CliError::from_iroh)?,
    );
    let report = run_bench_net_measured(Arc::clone(&client), Arc::clone(&params)).await;
    client.close().await;
    let report = report?;
    if params.json {
        let payload = report.to_json();
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned())
        );
    } else {
        print_bench_net_report(&report);
    }
    Ok(())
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

#[allow(clippy::too_many_arguments)]
async fn run_demo(
    prompt: &str,
    max_tokens: u32,
    as_json: bool,
    model: Option<PathBuf>,
    llama_server: Option<PathBuf>,
    threads: Option<u32>,
    identity_key: Option<PathBuf>,
    state_dir: Option<PathBuf>,
) -> Result<(), CliError> {
    let max_allowed = tensornet_gateway::GATEWAY_MAX_TOKENS;
    if !(1..=max_allowed).contains(&max_tokens) {
        return Err(CliError::io(
            format!("--max-tokens must be 1..={max_allowed}, got {max_tokens}"),
            "Pass --max-tokens 24 (the default) or any value up to 256.",
        ));
    }
    let (swarm, engine) = build_swarm(
        model,
        llama_server,
        threads,
        identity_key,
        1_000,
        state_dir.as_deref(),
    )
    .await?;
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
        let audit_id = outcome
            .audit_record
            .as_ref()
            .and_then(|record| record.audit_id().ok())
            .map(hex::encode);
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
            "audit_replay": outcome.audit_replay.as_str(),
            "audit_id": audit_id,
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

fn audit_status_label(audit_replay: AuditReplayStatus, audit_selected: bool) -> &'static str {
    match (audit_selected, audit_replay) {
        (true, AuditReplayStatus::Verified) => "selected for audit · replay verified",
        (true, AuditReplayStatus::Unavailable) => "selected for audit · replay unavailable",
        (true, AuditReplayStatus::NotSelected) => "selected for audit",
        (false, AuditReplayStatus::Verified) => "replay verified",
        (false, AuditReplayStatus::Unavailable | AuditReplayStatus::NotSelected) => {
            "not selected for audit"
        }
    }
}

fn receipt_line(outcome: &ChatOutcome) -> String {
    let receipt = &outcome.receipt.body;
    let audit = audit_status_label(outcome.audit_replay, outcome.audit_selected);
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
        args.state_dir.as_deref(),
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

fn canonicalize_mesh_revocations(
    revocations: Vec<SignedMeshRevocation>,
) -> Vec<SignedMeshRevocation> {
    let mut by_subject: std::collections::BTreeMap<MeshRevocationSubject, SignedMeshRevocation> =
        std::collections::BTreeMap::new();
    for revocation in revocations {
        let subject = revocation.revocation.subject;
        match by_subject.get(&subject) {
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
                    by_subject.insert(subject, revocation);
                }
            }
            None => {
                by_subject.insert(subject, revocation);
            }
        }
    }
    by_subject.into_values().collect()
}

fn parse_node_id_hex(value: &str) -> Result<NodeId, CliError> {
    let trimmed = value.trim();
    let bytes = hex::decode(trimmed).map_err(|err| {
        CliError::io(
            format!("invalid node id {value:?}: {err}"),
            "Pass a 64-character hex node id printed by `tensornet id --identity-key <path>`.",
        )
    })?;
    NodeId::from_slice(&bytes).ok_or_else(|| {
        CliError::io(
            format!("invalid node id {value:?}: expected 32 bytes (64 hex characters)"),
            "Pass a 64-character hex node id printed by `tensornet id --identity-key <path>`.",
        )
    })
}

fn parse_invite_id_hex(value: &str) -> Result<[u8; 16], CliError> {
    let trimmed = value.trim();
    let bytes = hex::decode(trimmed).map_err(|err| {
        CliError::io(
            format!("invalid invite id {value:?}: {err}"),
            "Pass the non-zero 32-character hex invite id printed by `tensornet mesh invite`.",
        )
    })?;
    let nonce: [u8; 16] = bytes.try_into().map_err(|_| {
        CliError::io(
            format!("invalid invite id {value:?}: expected 16 bytes (32 hex characters)"),
            "Pass the non-zero 32-character hex invite id printed by `tensornet mesh invite`.",
        )
    })?;
    if nonce == [0u8; 16] {
        return Err(CliError::io(
            "invalid invite id: all-zero invite ids are not valid".to_owned(),
            "Pass the non-zero 32-character hex invite id printed by `tensornet mesh invite`.",
        ));
    }
    Ok(nonce)
}

fn load_authority_key(path: &Path) -> Result<tensornet_identity::NodeKey, CliError> {
    tensornet_identity::load_node_key(path).map_err(|error| {
        if let IdentityStoreError::Io { source, .. } = &error
            && source.kind() == std::io::ErrorKind::NotFound
        {
            return CliError {
                message: error.to_string(),
                help: "Pass --mesh-key pointing at an existing authority key; create one with `tensornet mesh init --mesh-key <path>`."
                    .to_owned(),
            };
        }
        CliError::from_identity(error)
    })
}

fn load_existing_worker_key(
    path: &Path,
    from_state_dir: bool,
) -> Result<tensornet_identity::NodeKey, CliError> {
    tensornet_identity::load_node_key(path).map_err(|error| {
        if let IdentityStoreError::Io { source, .. } = &error
            && source.kind() == std::io::ErrorKind::NotFound
        {
            let help = if from_state_dir {
                format!(
                    "Mesh mode requires an existing worker key at {}. Create it with `tensornet id --identity-key {}` (or pass `--identity-key <path>`), then obtain an invite for that node id.",
                    path.display(),
                    path.display()
                )
            } else {
                "Mesh mode requires an existing --identity-key for the invited node. Create it with `tensornet id --identity-key <path>`, then obtain an invite for that node id."
                    .to_owned()
            };
            return CliError {
                message: error.to_string(),
                help,
            };
        }
        CliError::from_identity(error)
    })
}

fn run_id(identity_key: &Path) -> Result<(), CliError> {
    let node_key = tensornet_identity::load_or_create_node_key(identity_key)
        .map_err(CliError::from_identity)?;
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "node"),
        node_key.identity.node_id()
    );
    let _ = out.flush();
    Ok(())
}

fn run_mesh_init(mesh_key: &Path) -> Result<(), CliError> {
    let authority =
        tensornet_identity::load_or_create_node_key(mesh_key).map_err(CliError::from_identity)?;
    let mesh_id = MeshId::from_authority(&authority.identity);
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "  {:<16} {mesh_id}", paint(color, "2", "mesh id"));
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "mesh key"),
        mesh_key.display()
    );
    let _ = writeln!(
        out,
        "  {:<16} keep this key private; issue invites with `tensornet mesh invite --mesh-key <path> --invitee <node-id>`",
        paint(color, "2", "usage")
    );
    let _ = out.flush();
    Ok(())
}

fn random_invite_nonce() -> Result<[u8; 16], CliError> {
    for _ in 0..8 {
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|err| {
            CliError::io(
                format!("OS random source unavailable: {err}"),
                "Check the OS random source and retry.",
            )
        })?;
        if nonce != [0u8; 16] {
            return Ok(nonce);
        }
    }
    Err(CliError::io(
        "OS random source returned only zero nonces".to_owned(),
        "Check the OS random source and retry.",
    ))
}

fn run_mesh_invite(mesh_key: &Path, invitee: &str, ttl_hours: u64) -> Result<(), CliError> {
    let max_hours = MAX_MESH_INVITE_TTL_MS / 3_600_000;
    if !(1..=max_hours).contains(&ttl_hours) {
        return Err(CliError::io(
            format!("invalid --ttl-hours {ttl_hours}: expected 1..={max_hours}"),
            "Pass --ttl-hours between 1 and 720 (30 days).",
        ));
    }
    let authority = load_authority_key(mesh_key)?;
    let invitee = parse_node_id_hex(invitee)?;
    let now = unix_ms_now().map_err(|err| {
        CliError::io(
            format!("system clock error: {err}"),
            "Check the system clock.",
        )
    })?;
    let ttl_ms = ttl_hours.checked_mul(3_600_000).ok_or_else(|| {
        CliError::io(
            "--ttl-hours overflowed".to_owned(),
            "Pass --ttl-hours between 1 and 720 (30 days).",
        )
    })?;
    let expires = now.checked_add(ttl_ms).ok_or_else(|| {
        CliError::io(
            "invite expiration overflowed".to_owned(),
            "Check the system clock.",
        )
    })?;
    let nonce = random_invite_nonce()?;
    let mesh_id = MeshId::from_authority(&authority.identity);
    let invite = MeshInvite {
        schema: MESH_SCHEMA_V1,
        mesh_id,
        invitee,
        issued_unix_ms: now,
        expires_unix_ms: expires,
        nonce,
    };
    let signed = SignedMeshInvite::sign(&authority.identity, invite).map_err(|err| {
        CliError::io(
            format!("cannot sign mesh invite: {err}"),
            "Check the mesh authority key and system clock.",
        )
    })?;
    let token = encode_mesh_invite_token(&signed).map_err(CliError::from_iroh)?;
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "  {:<16} {token}", paint(color, "2", "invite token"));
    let _ = writeln!(out, "  {:<16} {mesh_id}", paint(color, "2", "mesh"));
    let _ = writeln!(out, "  {:<16} {invitee}", paint(color, "2", "invitee"));
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "invite id"),
        hex::encode(nonce)
    );
    let _ = writeln!(
        out,
        "  {:<16} {expires} ({ttl_hours}h)",
        paint(color, "2", "expires")
    );
    let _ = writeln!(
        out,
        "  {:<16} older invites remain valid until expiry or `tensornet mesh revoke --mesh-key <path> --invite-id <invite-id>`",
        paint(color, "2", "rotation")
    );
    let _ = writeln!(
        out,
        "  {:<16} pass it to `tensornet serve --p2p --identity-key <invitee-key> --mesh-invite <token>`",
        paint(color, "2", "publish")
    );
    let _ = out.flush();
    Ok(())
}

fn run_mesh_revoke(
    mesh_key: &Path,
    member: Option<&str>,
    invite_id: Option<&str>,
    reason: RevokeReasonArg,
) -> Result<(), CliError> {
    let subject = match (member, invite_id) {
        (Some(member), None) => MeshRevocationSubject::Member(parse_node_id_hex(member)?),
        (None, Some(invite_id)) => MeshRevocationSubject::Invite(parse_invite_id_hex(invite_id)?),
        (Some(_), Some(_)) => {
            return Err(CliError::io(
                "pass exactly one of --member or --invite-id, not both".to_owned(),
                "Use --member <node-id> to revoke a member or --invite-id <32-hex> to revoke an invite.",
            ));
        }
        (None, None) => {
            return Err(CliError::io(
                "missing revocation target: pass --member or --invite-id".to_owned(),
                "Use --member <node-id> to revoke a member or --invite-id <32-hex> to revoke an invite.",
            ));
        }
    };
    let authority = load_authority_key(mesh_key)?;
    let now = unix_ms_now().map_err(|err| {
        CliError::io(
            format!("system clock error: {err}"),
            "Check the system clock.",
        )
    })?;
    let mesh_id = MeshId::from_authority(&authority.identity);
    let revocation = MeshRevocation {
        schema: MESH_SCHEMA_V1,
        mesh_id,
        subject,
        issued_unix_ms: now,
        reason: reason.revocation_reason(),
    };
    let signed = SignedMeshRevocation::sign(&authority.identity, revocation).map_err(|err| {
        CliError::io(
            format!("cannot sign mesh revocation: {err}"),
            "Check the mesh authority key and system clock.",
        )
    })?;
    let token = encode_mesh_revocation_token(&signed).map_err(CliError::from_iroh)?;
    let subject_label = match subject {
        MeshRevocationSubject::Member(node) => node.to_string(),
        MeshRevocationSubject::Invite(nonce) => hex::encode(nonce),
    };
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "  {:<16} {token}",
        paint(color, "2", "revocation token")
    );
    let _ = writeln!(out, "  {:<16} {mesh_id}", paint(color, "2", "mesh"));
    let _ = writeln!(
        out,
        "  {:<16} {subject_label}",
        paint(color, "2", "subject")
    );
    let _ = writeln!(
        out,
        "  {:<16} {}",
        paint(color, "2", "reason"),
        reason.revocation_reason()
    );
    let _ = writeln!(
        out,
        "  {:<16} pass it to `tensornet serve --p2p --mesh-invite <token> --mesh-revocation <token>`",
        paint(color, "2", "publish")
    );
    let _ = out.flush();
    Ok(())
}

struct MeshServePreflight {
    worker_key: tensornet_identity::NodeKey,
    invite: SignedMeshInvite,
    revocations: Vec<SignedMeshRevocation>,
    mesh_id: MeshId,
}

fn preflight_mesh_serve(args: &ServeArgs, now: u64) -> Result<MeshServePreflight, CliError> {
    if !args.revocations.is_empty() {
        return Err(CliError::io(
            "--revocation (public self-revocation) cannot be combined with --mesh-invite"
                .to_owned(),
            "Use --mesh-revocation with mesh-authority revocation tokens, or drop --mesh-invite for a public node.",
        ));
    }
    let effective_identity_key = args
        .identity_key
        .clone()
        .or_else(|| args.state_dir.as_ref().map(|dir| dir.join("worker.key")));
    let Some(identity_key) = effective_identity_key.as_ref() else {
        return Err(CliError::io(
            "--mesh-invite requires an existing --identity-key (or --state-dir worker.key)"
                .to_owned(),
            "Pass --identity-key pointing at the invited worker key (create one with `tensornet id --identity-key <path>`), then issue the invite for that node id.",
        ));
    };
    let Some(invite_token) = args.mesh_invite.as_ref() else {
        return Err(CliError::io(
            "--mesh-revocation requires --mesh-invite".to_owned(),
            "Pass --mesh-invite with the invite token for this node.",
        ));
    };
    let invite = decode_mesh_invite_token(invite_token).map_err(CliError::from_iroh)?;
    invite.verify_at(now).map_err(|err| {
        CliError::from_iroh(IrohError::Mesh(format!("invalid mesh invite: {err}")))
    })?;
    let mesh_id = invite.mesh_id();
    let mut revocations = Vec::with_capacity(args.mesh_revocations.len());
    for (index, token) in args.mesh_revocations.iter().enumerate() {
        let revocation = decode_mesh_revocation_token(token).map_err(|err| {
            CliError::from_iroh(IrohError::Mesh(format!(
                "mesh revocation token #{}: {err}",
                index + 1
            )))
        })?;
        if revocation.mesh_id() != mesh_id {
            return Err(CliError::from_iroh(IrohError::Mesh(format!(
                "mesh revocation token #{} belongs to a different mesh",
                index + 1
            ))));
        }
        revocation.verify_at(now).map_err(|err| {
            CliError::from_iroh(IrohError::Mesh(format!(
                "mesh revocation token #{}: {err}",
                index + 1
            )))
        })?;
        revocations.push(revocation);
    }
    let revocations = canonicalize_mesh_revocations(revocations);
    if revocations.len() > MAX_MESH_REVOCATIONS {
        return Err(CliError::from_iroh(IrohError::Mesh(format!(
            "too many distinct mesh revocations ({} max {MAX_MESH_REVOCATIONS})",
            revocations.len()
        ))));
    }
    if revocations.iter().any(|revocation| {
        revocation.revocation.subject == MeshRevocationSubject::Member(invite.invitee())
    }) {
        return Err(CliError {
            message: format!(
                "mesh member node {} has been revoked by the mesh authority",
                invite.invitee()
            ),
            help: "The mesh authority permanently revoked this member identity; create a new worker identity with `tensornet id --identity-key <new-path>` and obtain a mesh invite for the new node id."
                .to_owned(),
        });
    }
    if revocations.iter().any(|revocation| {
        revocation.revocation.subject == MeshRevocationSubject::Invite(invite.nonce())
    }) {
        return Err(CliError {
            message: format!(
                "mesh invite {} has been revoked by the mesh authority",
                hex::encode(invite.nonce())
            ),
            help: "Obtain a new mesh invite from the mesh authority; the revoked invite cannot be started."
                .to_owned(),
        });
    }
    let from_state_dir = args.identity_key.is_none() && args.state_dir.is_some();
    let worker_key = load_existing_worker_key(identity_key, from_state_dir)?;
    if worker_key.identity.node_id() != invite.invitee() {
        return Err(CliError {
            message: format!(
                "mesh invite invitee {} does not match identity node id {}",
                invite.invitee(),
                worker_key.identity.node_id()
            ),
            help: "Issue the invite for the node id printed by `tensornet id --identity-key <path>`, or pass the matching --identity-key."
                .to_owned(),
        });
    }
    Ok(MeshServePreflight {
        worker_key,
        invite,
        revocations,
        mesh_id,
    })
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
    // Parse every peer ticket and token before binding or starting engines.
    let mut peer_addrs = Vec::with_capacity(args.peers.len());
    for ticket in &args.peers {
        peer_addrs.push(decode_peer_ticket(ticket).map_err(CliError::from_iroh)?);
    }
    let now = unix_ms_now().map_err(|err| {
        CliError::io(
            format!("system clock error: {err}"),
            "Check the system clock.",
        )
    })?;
    let state_store = match args.state_dir.as_deref() {
        Some(dir) => Some(Arc::new(Store::open(dir).map_err(CliError::from_store)?)),
        None => None,
    };
    let effective_identity_key = args
        .identity_key
        .clone()
        .or_else(|| args.state_dir.as_ref().map(|dir| dir.join("worker.key")));
    let mesh_mode = args.mesh_invite.is_some();
    let (node_key, invite, mesh_revocations, mesh_id, public_revocations, revocation_count) =
        if mesh_mode {
            let preflight = preflight_mesh_serve(&args, now)?;
            let count = preflight.revocations.len();
            (
                preflight.worker_key,
                Some(preflight.invite),
                preflight.revocations,
                Some(preflight.mesh_id),
                Vec::new(),
                count,
            )
        } else {
            let mut public_revocations = Vec::with_capacity(args.revocations.len());
            for token in &args.revocations {
                let revocation = decode_revocation_token(token).map_err(CliError::from_iroh)?;
                revocation
                    .verify_at(now)
                    .map_err(|err| CliError::from_iroh(IrohError::Revocation(err.to_string())))?;
                public_revocations.push(revocation);
            }
            let public_revocations = canonicalize_revocations(public_revocations);
            if public_revocations.len() > tensornet_net::MAX_DIRECTORY_REVOCATIONS {
                return Err(CliError::from_iroh(IrohError::Revocation(format!(
                    "too many distinct revocations ({}, max {})",
                    public_revocations.len(),
                    tensornet_net::MAX_DIRECTORY_REVOCATIONS
                ))));
            }
            let count = public_revocations.len();
            let node_key = match &effective_identity_key {
                Some(path) => tensornet_identity::load_or_create_node_key(path)
                    .map_err(CliError::from_identity)?,
                None => tensornet_identity::generate_node_key().map_err(CliError::from_identity)?,
            };
            check_self_revocation(node_key.identity.node_id(), &public_revocations)?;
            (node_key, None, Vec::new(), None, public_revocations, count)
        };
    let tensornet_identity::NodeKey {
        identity,
        transport_secret,
    } = node_key;
    let worker_identity = Arc::new(identity);
    let client_key = match (state_store.as_ref(), args.state_dir.as_deref()) {
        (Some(_), Some(dir)) => Some(
            tensornet_identity::load_or_create_node_key(&dir.join("client.key"))
                .map_err(CliError::from_identity)?,
        ),
        _ => None,
    };
    let ledger = match state_store.as_ref() {
        Some(store) => Ledger::open(Arc::clone(store)).map_err(CliError::from_ledger)?,
        None => Ledger::new(),
    };
    let audit_store = match state_store.as_ref() {
        Some(store) => Some(
            AuditStore::open(Arc::clone(store), AuditStoreConfig::default())
                .map_err(CliError::from_audit_store)?,
        ),
        None => None,
    };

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
    let iroh_node = if let Some(invite) = invite.clone() {
        let mesh_config = MeshServerConfig {
            invite,
            initial_revocations: mesh_revocations.clone(),
        };
        match state_store.as_ref() {
            Some(store) => {
                IrohNode::start_mesh_with_state(
                    secret_key,
                    server_config,
                    worker.clone(),
                    worker.clone(),
                    mesh_config,
                    Arc::clone(store),
                )
                .await
            }
            None => {
                IrohNode::start_mesh(
                    secret_key,
                    server_config,
                    worker.clone(),
                    worker.clone(),
                    mesh_config,
                )
                .await
            }
        }
        .map_err(CliError::from_iroh)?
    } else {
        match state_store.as_ref() {
            Some(store) => {
                IrohNode::start_with_revocations_and_state(
                    secret_key,
                    server_config,
                    worker.clone(),
                    worker.clone(),
                    public_revocations.clone(),
                    Arc::clone(store),
                )
                .await
            }
            None => {
                IrohNode::start_with_revocations(
                    secret_key,
                    server_config,
                    worker.clone(),
                    worker.clone(),
                    public_revocations.clone(),
                )
                .await
            }
        }
        .map_err(CliError::from_iroh)?
    };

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
        let (client_secret, client_identity) = match &client_key {
            Some(key) => (
                SecretKey::from_bytes(key.transport_secret.as_bytes()),
                Arc::new(key.identity.clone()),
            ),
            None => {
                let identity = Arc::new(Identity::generate().map_err(|err| {
                    CliError::io(
                        format!("cannot generate client identity: {err}"),
                        "Check the OS random source.",
                    )
                })?);
                (SecretKey::generate(), identity)
            }
        };
        let client = if let Some(invite) = invite.as_ref() {
            let client_node_id = NodeId::new(*client_secret.public().as_bytes());
            let delegation =
                MeshDelegation::sign(worker_identity.as_ref(), invite.clone(), client_node_id)
                    .map_err(|err| {
                        CliError::from_iroh(IrohError::Mesh(format!(
                            "cannot sign mesh delegation: {err}"
                        )))
                    })?;
            let cache = iroh_node.mesh_cache_handle().ok_or_else(|| {
                CliError::from_iroh(IrohError::Mesh(
                    "mesh node did not expose a mesh cache handle".to_owned(),
                ))
            })?;
            let mesh_config = MeshClientConfig {
                delegation,
                initial_revocations: mesh_revocations.clone(),
            };
            let bound = match state_store.as_ref() {
                Some(store) => {
                    IrohClient::bind_mesh_with_cache_and_state(
                        client_secret,
                        client_config,
                        bootstraps,
                        mesh_config,
                        cache,
                        Arc::clone(store),
                    )
                    .await
                }
                None => {
                    IrohClient::bind_mesh_with_cache(
                        client_secret,
                        client_config,
                        bootstraps,
                        mesh_config,
                        cache,
                    )
                    .await
                }
            }
            .map_err(CliError::from_iroh)?;
            Arc::new(bound)
        } else {
            let bound = match state_store.as_ref() {
                Some(store) => {
                    IrohClient::bind_with_cache_and_state(
                        client_secret,
                        client_config,
                        bootstraps,
                        iroh_node.directory_cache_handle(),
                        Arc::clone(store),
                    )
                    .await
                }
                None => IrohClient::bind(client_secret, client_config, bootstraps).await,
            }
            .map_err(CliError::from_iroh)?;
            Arc::new(bound)
        };
        let tail: Result<(Arc<tensornet_node::Coordinator>, String), CliError> = async {
            if invite.is_none() {
                for revocation in &public_revocations {
                    client
                        .add_revocation(revocation.clone())
                        .map_err(CliError::from_iroh)?;
                }
            }
            let coordinator = build_coordinator_from_with_ledger(
                Arc::clone(&client),
                client_identity,
                ledger,
                100_000,
                250,
            )
            .map_err(CliError::from_node)?;
            let coordinator = match audit_store {
                Some(store) => coordinator.with_audit_store(store),
                None => coordinator,
            };
            let ticket = encode_peer_ticket(&iroh_node.addr()).map_err(CliError::from_iroh)?;
            Ok((Arc::new(coordinator), ticket))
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
    let tier_label = if mesh_id.is_some() {
        "private mesh"
    } else {
        "public tier"
    };
    let _ = writeln!(
        out,
        "{}  {}",
        paint(color, "1", "TensorNet gateway"),
        paint(color, "36", &format!("http://{parsed}/v1"))
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · {tier_label} · {} · {transport_label}",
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
    if let Some(mesh_id) = mesh_id {
        let _ = writeln!(out, "  {:<7} {mesh_id}", paint(color, "2", "mesh"));
    }
    if let Some(state_dir) = args.state_dir.as_ref() {
        let _ = writeln!(
            out,
            "  {:<7} {}",
            paint(color, "2", "state"),
            state_dir.display()
        );
    }
    let _ = writeln!(out, "  {:<7} {ticket}", paint(color, "2", "ticket"));
    let _ = writeln!(
        out,
        "  {:<7} {peer_count} bootstrap peer(s)",
        paint(color, "2", "peers")
    );
    if revocation_count > 0 {
        if mesh_id.is_some() {
            let _ = writeln!(
                out,
                "  {:<16} {revocation_count} mesh revocation(s)",
                paint(color, "2", "mesh revocations")
            );
        } else {
            let _ = writeln!(
                out,
                "  {:<9} {revocation_count} signed revocation(s)",
                paint(color, "2", "revocations")
            );
        }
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
    use tensornet_node::AuditError;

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
    fn audit_status_labels() {
        assert_eq!(
            audit_status_label(AuditReplayStatus::Verified, true),
            "selected for audit · replay verified"
        );
        assert_eq!(
            audit_status_label(AuditReplayStatus::Unavailable, true),
            "selected for audit · replay unavailable"
        );
        assert_eq!(
            audit_status_label(AuditReplayStatus::NotSelected, true),
            "selected for audit"
        );
        assert_eq!(
            audit_status_label(AuditReplayStatus::Verified, false),
            "replay verified"
        );
        assert_eq!(
            audit_status_label(AuditReplayStatus::Unavailable, false),
            "not selected for audit"
        );
        assert_eq!(
            audit_status_label(AuditReplayStatus::NotSelected, false),
            "not selected for audit"
        );
    }

    #[test]
    fn audit_errors_map_to_actionable_help() {
        for error in [
            NodeError::Audit(AuditError::ReplayMismatch("bad".to_owned())),
            NodeError::Audit(AuditError::Unsupported {
                model: "custom".to_owned(),
            }),
        ] {
            let mapped = CliError::from_node(error);
            assert!(
                mapped.help.contains("audit replay verification"),
                "got help {:?}",
                mapped.help
            );
            assert!(
                mapped.help.contains("not settled"),
                "got help {:?}",
                mapped.help
            );
        }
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
            (IrohError::Mesh("bad".to_owned()), "mesh"),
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
    fn state_dir_flag_parses_for_demo_and_serve() {
        let parsed = Cli::try_parse_from([
            "tensornet",
            "demo",
            "--state-dir",
            "/tmp/tensornet-state",
            "--json",
        ])
        .expect("parse demo state dir");
        match parsed.command {
            Command::Demo { state_dir, .. } => {
                assert_eq!(state_dir, Some(PathBuf::from("/tmp/tensornet-state")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let parsed =
            Cli::try_parse_from(["tensornet", "serve", "--state-dir", "/tmp/tensornet-state"])
                .expect("parse serve state dir");
        match parsed.command {
            Command::Serve { state_dir, .. } => {
                assert_eq!(state_dir, Some(PathBuf::from("/tmp/tensornet-state")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn state_and_ledger_errors_map_to_actionable_help() {
        let locked = CliError::from_store(StoreError::Locked(PathBuf::from("/tmp/state/LOCK")));
        assert!(
            locked.help.contains("Another tensornet process"),
            "{}",
            locked.help
        );
        let claimed =
            CliError::from_store(StoreError::AlreadyClaimed("directory.snapshot".to_owned()));
        assert!(
            claimed.help.contains("shared cache") || claimed.help.contains("share the cache"),
            "{}",
            claimed.help
        );
        let insecure = CliError::from_store(StoreError::InsecureDirectory {
            path: PathBuf::from("/tmp/state"),
            reason: "mode 755".to_owned(),
        });
        assert!(insecure.help.contains("chmod 700"), "{}", insecure.help);
        let corrupt = CliError::from_store(StoreError::Corrupt {
            path: PathBuf::from("/tmp/state/ledger.snapshot"),
            offset: 0,
            reason: "checksum".to_owned(),
        });
        assert!(corrupt.help.contains("corrupt"), "{}", corrupt.help);
        assert!(corrupt.help.contains("never reset"), "{}", corrupt.help);
        let io = CliError::from_store(StoreError::Io {
            path: PathBuf::from("/tmp/state/LOCK"),
            source: std::io::Error::other("disk full"),
        });
        assert!(io.help.contains("writable"), "{}", io.help);
        let audit = CliError::from_audit_store(AuditStoreError::Config("bad".to_owned()));
        assert!(audit.help.contains("--state-dir"), "{}", audit.help);
        let audit_node = CliError::from_node(NodeError::AuditStore("store failed".to_owned()));
        assert!(
            audit_node.help.contains("--state-dir"),
            "{}",
            audit_node.help
        );
        let ledger = CliError::from_node(NodeError::Ledger(LedgerError::Persistence(
            "disk full".to_owned(),
        )));
        assert!(ledger.help.contains("--state-dir"), "{}", ledger.help);
        let ledger_corrupt = CliError::from_node(NodeError::Ledger(LedgerError::Corrupt(
            "bad journal".to_owned(),
        )));
        assert!(
            ledger_corrupt.help.contains("never reset"),
            "{}",
            ledger_corrupt.help
        );
        let ledger_credits =
            CliError::from_node(NodeError::Ledger(LedgerError::InsufficientCredits {
                available: 1,
                needed: 2,
            }));
        assert!(
            !ledger_credits.help.contains("--state-dir"),
            "{}",
            ledger_credits.help
        );
        assert!(
            ledger_credits.help.contains("credits"),
            "{}",
            ledger_credits.help
        );
        let state = CliError::from_iroh(IrohError::State("mismatch".to_owned()));
        assert!(state.help.contains("--state-dir"), "{}", state.help);
    }

    #[cfg(unix)]
    #[test]
    fn mesh_missing_worker_key_help_mentions_state_dir() {
        let missing = std::env::temp_dir().join(format!(
            "tensornet-cli-missing-worker-{}-{}.key",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        let error = match load_existing_worker_key(&missing, true) {
            Err(error) => error,
            Ok(_) => panic!("missing worker key must fail"),
        };
        let expected = missing.display().to_string();
        assert!(error.help.contains(&expected), "{}", error.help);
        assert!(error.help.contains("tensornet id"), "{}", error.help);
        let error = match load_existing_worker_key(&missing, false) {
            Err(error) => error,
            Ok(_) => panic!("missing worker key must fail"),
        };
        assert!(error.help.contains("--identity-key"), "{}", error.help);
        assert!(!error.help.contains(&expected), "{}", error.help);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn state_dir_swarm_attaches_persistent_audit_store() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "tensornet-cli-audit-state-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).expect("temp dir");
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700))
            .expect("chmod temp dir");
        let state = base.join("state");
        let (swarm, _) = build_swarm(None, None, None, None, 10_000, Some(&state))
            .await
            .expect("build stateful swarm");
        let outcome = swarm
            .coordinator
            .chat(ChatRequest {
                model: swarm.model.id.clone(),
                messages: vec![ChatMessage::new("user", "hi")],
                context_tokens: estimate_context_tokens("hi"),
                max_tokens: 4,
            })
            .await
            .expect("chat");
        assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
        let record = outcome.audit_record.expect("audit record");
        let audit_id = record.audit_id().expect("audit id");
        drop(swarm);

        let store = Arc::new(Store::open(&state).expect("reopen store"));
        let audit =
            AuditStore::open(store, AuditStoreConfig::default()).expect("reopen audit store");
        assert_eq!(audit.len(), 1);
        assert_eq!(audit.ids(), vec![audit_id]);
        drop(audit);
        let _ = std::fs::remove_dir_all(&base);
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

    #[test]
    fn mesh_commands_and_flags_parse() {
        let node_hex = "11".repeat(32);
        let invite_hex = "22".repeat(16);
        let parsed = Cli::try_parse_from([
            "tensornet",
            "mesh",
            "invite",
            "--mesh-key",
            "/tmp/mesh.key",
            "--invitee",
            &node_hex,
            "--ttl-hours",
            "48",
        ])
        .expect("parse mesh invite");
        match parsed.command {
            Command::Mesh {
                command:
                    MeshCommand::Invite {
                        mesh_key,
                        invitee,
                        ttl_hours,
                    },
            } => {
                assert_eq!(mesh_key, PathBuf::from("/tmp/mesh.key"));
                assert_eq!(invitee, node_hex);
                assert_eq!(ttl_hours, 48);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let parsed = Cli::try_parse_from([
            "tensornet",
            "mesh",
            "revoke",
            "--mesh-key",
            "/tmp/mesh.key",
            "--invite-id",
            &invite_hex,
            "--reason",
            "compromised",
        ])
        .expect("parse mesh revoke invite");
        match parsed.command {
            Command::Mesh {
                command:
                    MeshCommand::Revoke {
                        invite_id,
                        member,
                        reason,
                        ..
                    },
            } => {
                assert!(member.is_none());
                assert_eq!(invite_id.as_deref(), Some(invite_hex.as_str()));
                assert_eq!(reason, RevokeReasonArg::Compromised);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let error = Cli::try_parse_from([
            "tensornet",
            "mesh",
            "revoke",
            "--mesh-key",
            "/tmp/mesh.key",
            "--member",
            &node_hex,
            "--invite-id",
            &invite_hex,
        ])
        .expect_err("conflicting targets");
        assert!(error.to_string().contains("cannot be used with"), "{error}");

        let parsed = Cli::try_parse_from(["tensornet", "id", "--identity-key", "/tmp/worker.key"])
            .expect("parse id");
        assert!(matches!(parsed.command, Command::Id { .. }));

        let error = Cli::try_parse_from([
            "tensornet",
            "serve",
            "--mesh-invite",
            "tensornet-mesh-invite-v1:00",
        ])
        .expect_err("--mesh-invite requires --p2p");
        assert!(error.to_string().contains("--p2p"), "{error}");

        let error = Cli::try_parse_from([
            "tensornet",
            "serve",
            "--p2p",
            "--mesh-revocation",
            "tensornet-mesh-revoke-v1:00",
        ])
        .expect_err("--mesh-revocation requires --mesh-invite");
        assert!(error.to_string().contains("--mesh-invite"), "{error}");

        let parsed = Cli::try_parse_from([
            "tensornet",
            "serve",
            "--p2p",
            "--mesh-invite",
            "tensornet-mesh-invite-v1:00",
            "--mesh-revocation",
            "tensornet-mesh-revoke-v1:00",
        ])
        .expect("parse mesh serve");
        match parsed.command {
            Command::Serve {
                mesh_invite,
                mesh_revocations,
                ..
            } => {
                assert_eq!(mesh_invite.as_deref(), Some("tensornet-mesh-invite-v1:00"));
                assert_eq!(
                    mesh_revocations,
                    vec!["tensornet-mesh-revoke-v1:00".to_owned()]
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn node_and_invite_id_parsing_enforces_lengths_and_hex() {
        let node_hex = "ab".repeat(32);
        let node = parse_node_id_hex(&node_hex).expect("parse node");
        assert_eq!(node.as_bytes(), &[0xab; 32]);
        assert_eq!(
            parse_node_id_hex(&format!("  {node_hex}\n"))
                .expect("trimmed")
                .as_bytes(),
            &[0xab; 32]
        );
        for bad in ["", "abc", "zz", &"11".repeat(31), &"11".repeat(33)] {
            let error = parse_node_id_hex(bad).expect_err("invalid node id");
            assert!(error.help.contains("64-character"), "{:?}", error.help);
        }

        let invite_hex = "cd".repeat(16);
        assert_eq!(
            parse_invite_id_hex(&invite_hex).expect("parse invite"),
            [0xcd; 16]
        );
        for bad in [
            "",
            "abc",
            "zz",
            &"11".repeat(15),
            &"11".repeat(17),
            &"00".repeat(16),
        ] {
            let error = parse_invite_id_hex(bad).expect_err("invalid invite id");
            assert!(error.help.contains("32-character"), "{:?}", error.help);
        }
    }

    #[test]
    fn mesh_revocation_canonicalization_keeps_smallest_per_subject() {
        let now = unix_ms_now().expect("clock");
        let authority = Identity::from_seed([210u8; 32]);
        let mesh_id = MeshId::from_authority(&authority);
        let first_node = NodeId::new([1u8; 32]);
        let second_node = NodeId::new([2u8; 32]);
        let revocation = |subject: MeshRevocationSubject, issued: u64| {
            SignedMeshRevocation::sign(
                &authority,
                MeshRevocation {
                    schema: MESH_SCHEMA_V1,
                    mesh_id,
                    subject,
                    issued_unix_ms: issued,
                    reason: RevocationReason::Retired,
                },
            )
            .expect("sign mesh revocation")
        };
        let first_old = revocation(MeshRevocationSubject::Member(first_node), now);
        let first_new = revocation(MeshRevocationSubject::Member(first_node), now + 10);
        let second = revocation(MeshRevocationSubject::Invite([7u8; 16]), now);
        let canonical = canonicalize_mesh_revocations(vec![
            first_new.clone(),
            second.clone(),
            first_old.clone(),
            first_new,
            second.clone(),
        ]);
        assert_eq!(canonical.len(), 2);
        assert_eq!(canonical, vec![first_old, second]);
        assert!(canonical[0].revocation.subject < canonical[1].revocation.subject);
        let _ = second_node;
    }

    #[test]
    fn mesh_preflight_rejects_missing_key_and_public_revocation_mix() {
        let base = ServeArgs {
            addr: "127.0.0.1:0".to_owned(),
            model: None,
            llama_server: None,
            threads: None,
            identity_key: None,
            state_dir: None,
            p2p: true,
            p2p_offline: true,
            p2p_bind: None,
            peers: Vec::new(),
            revocations: Vec::new(),
            mesh_invite: Some("tensornet-mesh-invite-v1:00".to_owned()),
            mesh_revocations: Vec::new(),
        };
        let error = match preflight_mesh_serve(&base, 1_800_000_000_000) {
            Ok(_) => panic!("missing identity key must fail preflight"),
            Err(error) => error,
        };
        assert!(
            error.message.contains("--identity-key"),
            "{}",
            error.message
        );
        assert!(error.help.contains("tensornet id"), "{}", error.help);

        let mixed = ServeArgs {
            identity_key: Some(PathBuf::from("/tmp/worker.key")),
            revocations: vec!["tensornet-revoke-v1:00".to_owned()],
            ..base
        };
        let error = match preflight_mesh_serve(&mixed, 1_800_000_000_000) {
            Ok(_) => panic!("public revocation mix must fail preflight"),
            Err(error) => error,
        };
        assert!(error.message.contains("--revocation"), "{}", error.message);
        assert!(error.help.contains("--mesh-revocation"), "{}", error.help);
    }
    fn bench_net_ticket() -> String {
        let addr = EndpointAddr::new(SecretKey::from_bytes(&[9u8; 32]).public());
        encode_peer_ticket(&addr).expect("encode peer ticket")
    }

    fn bench_net_args() -> BenchNetArgs {
        BenchNetArgs {
            peer: bench_net_ticket(),
            prompt: "hello tensornet".to_owned(),
            model: None,
            max_tokens: 8,
            requests: 20,
            concurrency: 1,
            warmup: 1,
            stream: false,
            offline: true,
            bind: None,
            json: false,
        }
    }

    #[test]
    fn bench_net_validation_accepts_bounds_and_rejects_invalid_args() {
        let params = validate_bench_net_args(bench_net_args()).expect("valid defaults");
        assert_eq!(params.peer_node, Identity::from_seed([9u8; 32]).node_id());
        assert_eq!(params.max_tokens, 8);
        assert_eq!(params.requests, 20);
        assert_eq!(params.concurrency, 1);
        assert_eq!(params.warmup, 1);

        let boundary = validate_bench_net_args(BenchNetArgs {
            requests: 10_000,
            concurrency: 256,
            warmup: 100,
            ..bench_net_args()
        })
        .expect("maximum requests/warmup/concurrency boundary is valid");
        assert_eq!(boundary.requests + boundary.warmup, 10_100);

        let invalid_ticket = validate_bench_net_args(BenchNetArgs {
            peer: "not-a-ticket".to_owned(),
            ..bench_net_args()
        })
        .err()
        .expect("invalid ticket must fail");
        assert!(
            invalid_ticket.message.contains("invalid peer or ticket"),
            "{}",
            invalid_ticket.message
        );

        fn assert_invalid(mutate: impl FnOnce(&mut BenchNetArgs), expected: &str) {
            let mut args = bench_net_args();
            mutate(&mut args);
            let error = validate_bench_net_args(args).err().expect("invalid args");
            assert!(
                error.message.contains(expected),
                "expected {expected:?} in {:?}",
                error.message
            );
        }
        assert_invalid(
            |args| args.prompt = "   ".to_owned(),
            "--prompt must not be empty",
        );
        assert_invalid(|args| args.max_tokens = 0, "--max-tokens must be 1..=256");
        assert_invalid(|args| args.max_tokens = 257, "--max-tokens must be 1..=256");
        assert_invalid(|args| args.requests = 0, "--requests must be 1..=10000");
        assert_invalid(
            |args| args.requests = 10_001,
            "--requests must be 1..=10000",
        );
        assert_invalid(|args| args.concurrency = 0, "--concurrency must be 1..=256");
        assert_invalid(
            |args| {
                args.requests = 20;
                args.concurrency = 257;
            },
            "--concurrency must be 1..=256",
        );
        assert_invalid(
            |args| {
                args.requests = 2;
                args.concurrency = 3;
            },
            "--concurrency must be <= --requests",
        );
        assert_invalid(
            |args| {
                args.requests = 2;
                args.concurrency = 1;
                args.warmup = 101;
            },
            "--warmup must be 0..=100",
        );
        assert_invalid(
            |args| args.model = Some("   ".to_owned()),
            "--model must not be blank",
        );
        assert_invalid(
            |args| args.model = Some(" model ".to_owned()),
            "--model must not have leading or trailing whitespace",
        );
        assert_invalid(
            |args| args.model = Some("bad id".to_owned()),
            "--model is not a valid model id",
        );
    }

    #[test]
    fn bench_net_percentile_and_rounding_helpers() {
        assert_eq!(percentile_nearest_rank(&[], 50.0), 0.0);
        assert_eq!(percentile_nearest_rank(&[7.0], 99.0), 7.0);
        let sorted = [1.0, 2.0, 3.0, 4.0, 100.0];
        assert_eq!(percentile_nearest_rank(&sorted, 50.0), 3.0);
        assert_eq!(percentile_nearest_rank(&sorted, 95.0), 100.0);
        assert_eq!(percentile_nearest_rank(&sorted, 99.0), 100.0);
        assert_eq!(percentile_nearest_rank(&sorted, 10.0), 1.0);
        assert_eq!(round_three(1.23456), 1.235);
        assert_eq!(round_three(0.0004), 0.0);
    }

    fn sample_bench_net_report() -> BenchNetReport {
        BenchNetReport {
            peer: NodeId::new([3u8; 32]),
            model: "mock-tiny".to_owned(),
            mode: "stream",
            prompt: "hello tensornet".to_owned(),
            max_tokens: 8,
            requests: 4,
            warmup: 1,
            concurrency: 2,
            wall_ms: 12.5,
            throughput_rps: 320.0,
            latency_min_ms: 1.0,
            latency_p50_ms: 3.0,
            latency_p95_ms: 5.0,
            latency_p99_ms: 5.0,
            latency_max_ms: 6.0,
            retries_total: 1,
            overload_rejections_total: 2,
            completion_tokens_total: 32,
            output_tokens_per_second: 2_560.0,
            stream_deltas_total: 32,
            directory_ms: 0.75,
            pool: ConnectionPoolStats::default(),
        }
    }

    #[test]
    fn bench_net_report_json_and_human_output_have_documented_fields() {
        let report = sample_bench_net_report();
        let value = report.to_json();
        assert_eq!(value["peer"], report.peer.to_string());
        assert_eq!(value["model"], "mock-tiny");
        assert_eq!(value["mode"], "stream");
        assert_eq!(value["prompt"], "hello tensornet");
        assert_eq!(value["max_tokens"], 8);
        assert_eq!(value["requests"], 4);
        assert_eq!(value["warmup"], 1);
        assert_eq!(value["concurrency"], 2);
        assert_eq!(value["latency_ms"]["min"], 1.0);
        assert_eq!(value["latency_ms"]["p50"], 3.0);
        assert_eq!(value["latency_ms"]["p95"], 5.0);
        assert_eq!(value["latency_ms"]["p99"], 5.0);
        assert_eq!(value["latency_ms"]["max"], 6.0);
        assert_eq!(value["retries_total"], 1);
        assert_eq!(value["overload_rejections_total"], 2);
        assert_eq!(value["completion_tokens_total"], 32);
        assert_eq!(value["stream_deltas_total"], 32);
        assert_eq!(value["directory_ms"], 0.75);
        assert_eq!(value["pool"]["connections_open"], 0);
        assert_eq!(value["pool"]["pool_full_errors_total"], 0);

        let human = format_bench_net_human(&report, false);
        for expected in [
            "TensorNet network benchmark",
            "peer",
            "model",
            "mock-tiny",
            "mode",
            "stream",
            "prompt",
            "hello tensornet",
            "max-tokens",
            "latency",
            "p50 3.000",
            "p99 5.000",
            "32 signed token(s)",
            "retries",
            "directory",
            "pool",
        ] {
            assert!(human.contains(expected), "missing {expected:?} in {human}");
        }
        assert_eq!(human_prompt_preview("a\nb\tc"), "a b c");
        let long = "x".repeat(200);
        let preview = human_prompt_preview(&long);
        assert_eq!(preview.chars().count(), 80);
        assert!(preview.ends_with("..."));
    }

    async fn bench_fixture() -> (
        Identity,
        InferRequest,
        InferResponse,
        SignedNodeManifest,
        ModelProfile,
        NodeId,
    ) {
        let identity = Identity::from_seed([5u8; 32]);
        let node_id = identity.node_id();
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Worker::new(Arc::new(identity.clone()), engine, default_device_profile());
        let manifest = worker.signed_manifest().expect("signed manifest");
        let model = manifest.manifest.models[0].clone();
        let request = bench_net_request("hello tensornet", &model.id, 8);
        let response = worker
            .handle_infer(request.clone())
            .await
            .expect("mock inference");
        (identity, request, response, manifest, model, node_id)
    }

    #[tokio::test]
    async fn bench_net_receipt_verification_rejects_each_mismatch() {
        let (identity, request, response, manifest, model, node_id) = bench_fixture().await;
        assert_eq!(
            verify_bench_response(&request, &response, &manifest, node_id, &model, 8)
                .expect("valid response verifies"),
            8
        );

        let mut bad_request = request.clone();
        bad_request.request_id = RequestId::new_random();
        let error = verify_bench_response(&bad_request, &response, &manifest, node_id, &model, 8)
            .expect_err("request id mismatch");
        assert!(error.contains("request id"), "{error}");

        let mut tampered = response.clone();
        tampered.receipt.signature[0] ^= 0xff;
        let error = verify_bench_response(&request, &tampered, &manifest, node_id, &model, 8)
            .expect_err("tampered receipt");
        assert!(error.contains("receipt chain failed"), "{error}");

        // A valid receipt signed by a different node must fail the signer == peer check.
        let other_identity = Identity::from_seed([6u8; 32]);
        let other_engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let other_worker = Worker::new(
            Arc::new(other_identity),
            other_engine,
            default_device_profile(),
        );
        let other_response = other_worker
            .handle_infer(request.clone())
            .await
            .expect("other worker inference");
        let error = verify_bench_response(&request, &other_response, &manifest, node_id, &model, 8)
            .expect_err("wrong signer");
        assert!(error.contains("receipt signer"), "{error}");

        let mut different_messages = request.clone();
        different_messages.messages = vec![ChatMessage::new("user", "different prompt")];
        let error = verify_bench_response(
            &different_messages,
            &response,
            &manifest,
            node_id,
            &model,
            8,
        )
        .expect_err("input digest mismatch");
        assert!(error.contains("input digest mismatch"), "{error}");

        let mut changed_output = response.clone();
        changed_output.output.push_str(" tampered");
        let error = verify_bench_response(&request, &changed_output, &manifest, node_id, &model, 8)
            .expect_err("output digest mismatch");
        assert!(error.contains("output digest mismatch"), "{error}");

        let mut wrong_tokens = response.clone();
        wrong_tokens.completion_tokens += 1;
        let error = verify_bench_response(&request, &wrong_tokens, &manifest, node_id, &model, 8)
            .expect_err("token count mismatch");
        assert!(error.contains("completion_tokens"), "{error}");

        let error = verify_bench_response(&request, &response, &manifest, node_id, &model, 1)
            .expect_err("accepted exceeds max_tokens");
        assert!(error.contains("exceeds max_tokens"), "{error}");

        let mut different_model = model.clone();
        different_model.digest[0] ^= 0xff;
        let error =
            verify_bench_response(&request, &response, &manifest, node_id, &different_model, 8)
                .expect_err("model digest mismatch");
        assert!(error.contains("model digest"), "{error}");

        let mut different_manifest_payload = manifest.manifest.clone();
        different_manifest_payload.engine_digest = [9u8; 32];
        let different_manifest = SignedNodeManifest::sign(&identity, different_manifest_payload)
            .expect("re-sign manifest");
        let error =
            verify_bench_response(&request, &response, &different_manifest, node_id, &model, 8)
                .expect_err("engine digest mismatch");
        assert!(error.contains("engine digest"), "{error}");
    }

    #[test]
    fn bench_net_retry_filter_only_accepts_two_exact_overload_messages() {
        use tensornet_net::RemoteError;
        assert!(is_retryable_overload(&NetError::Remote(RemoteError::new(
            None,
            RemoteErrorCode::Overloaded,
            "inference rate limit exceeded",
        ))));
        assert!(is_retryable_overload(&NetError::Remote(RemoteError::new(
            None,
            RemoteErrorCode::Overloaded,
            "too many in-flight requests",
        ))));
        for error in [
            NetError::Remote(RemoteError::new(
                None,
                RemoteErrorCode::Overloaded,
                "inference abort budget exhausted",
            )),
            NetError::Remote(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                "inference rate limit exceeded",
            )),
            NetError::Remote(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "too many in-flight requests",
            )),
            NetError::Transport("inference rate limit exceeded".to_owned()),
            NetError::Handler("too many in-flight requests".to_owned()),
        ] {
            assert!(!is_retryable_overload(&error), "must not retry {error:?}");
        }
    }
}
