//! In-process loopback demo swarm used by the CLI and gateway tests.

use std::sync::{Arc, Weak};
use std::time::Duration;

use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, NodeId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine};
use tensornet_ledger::Ledger;
use tensornet_net::{DEFAULT_MANIFEST_TTL_MS, Directory, LocalNetwork, NodeTransport};
use tensornet_trust::AuditSelector;

use crate::{AuditStore, Coordinator, NodeError, Worker};

/// A ready-to-use local swarm: one worker, one coordinator, shared in-memory
/// ledger and loopback network. Demo/test only. Identities are generated fresh
/// unless the caller supplies them through [`build_swarm_with_identities`]
/// (for example a worker identity loaded from a key file).
pub struct LocalSwarm {
    pub coordinator: Arc<Coordinator>,
    pub worker: Arc<Worker>,
    pub worker_id: NodeId,
    pub client_id: NodeId,
    pub model: ModelProfile,
}

/// Inputs for [`build_swarm_with_config`].
pub struct LocalSwarmConfig {
    pub engine: Arc<dyn Engine>,
    pub worker_identity: Arc<Identity>,
    pub client_identity: Arc<Identity>,
    pub device: DeviceProfile,
    pub ledger: Ledger,
    pub starter_credit: u64,
    pub audit_bps: u16,
    pub audit_store: Option<AuditStore>,
}

/// Fixed device profile used by the mock demo swarm.
#[must_use]
pub fn default_device_profile() -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::AppleSilicon,
        memory_mb: 8_192,
        reserve_mb: 2_048,
    }
}

/// Detects total system memory (macOS `sysctl`, Linux `/proc/meminfo`) and
/// reserves 25% for the OS. Falls back to 8 GiB / 2 GiB when detection fails.
#[must_use]
pub fn detected_device_profile() -> DeviceProfile {
    let total_mb = detect_total_memory_mb().unwrap_or(8_192).max(2_048);
    let reserve_mb = (total_mb / 4).max(512);
    let kind = if cfg!(target_os = "macos") {
        DeviceKind::AppleSilicon
    } else {
        DeviceKind::Cpu
    };
    DeviceProfile {
        kind,
        memory_mb: total_mb,
        reserve_mb,
    }
}

fn detect_total_memory_mb() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        let bytes: u64 = text.trim().parse().ok()?;
        Some(bytes / (1024 * 1024))
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024);
            }
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Builds a local demo swarm with the deterministic [`MockEngine`].
///
/// # Errors
///
/// Returns an error if identity generation, registration, or setup fails.
pub async fn build_local_swarm(
    starter_credit: u64,
    audit_bps: u16,
) -> Result<LocalSwarm, NodeError> {
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    build_swarm_with_engine(engine, default_device_profile(), starter_credit, audit_bps).await
}

/// Builds a local swarm around any [`Engine`] (mock or llama.cpp).
///
/// # Errors
///
/// Returns an error if identity generation, registration, or setup fails, or
/// when the engine offers no models.
pub async fn build_swarm_with_engine(
    engine: Arc<dyn Engine>,
    device: DeviceProfile,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<LocalSwarm, NodeError> {
    let worker_identity =
        Arc::new(Identity::generate().map_err(|err| NodeError::Crypto(err.to_string()))?);
    let client_identity =
        Arc::new(Identity::generate().map_err(|err| NodeError::Crypto(err.to_string()))?);
    build_swarm_with_identities(
        engine,
        worker_identity,
        client_identity,
        device,
        starter_credit,
        audit_bps,
    )
    .await
}

/// Builds a local swarm around any [`Engine`] with a caller-supplied worker
/// identity and a fresh ephemeral client identity.
///
/// This is the ergonomic entry point for a persistent node identity loaded
/// from a key file.
///
/// # Errors
///
/// Returns the same errors as [`build_swarm_with_identities`].
pub async fn build_swarm_with_worker_identity(
    engine: Arc<dyn Engine>,
    worker_identity: Arc<Identity>,
    device: DeviceProfile,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<LocalSwarm, NodeError> {
    let client_identity =
        Arc::new(Identity::generate().map_err(|err| NodeError::Crypto(err.to_string()))?);
    build_swarm_with_identities(
        engine,
        worker_identity,
        client_identity,
        device,
        starter_credit,
        audit_bps,
    )
    .await
}

/// Interval at which a local swarm re-signs and refreshes its signed node
/// manifest: half the default 24-hour TTL, leaving 12 hours of validity margin.
pub const MANIFEST_REFRESH_INTERVAL: Duration = Duration::from_millis(DEFAULT_MANIFEST_TTL_MS / 2);

/// Spawns a background manifest renewer that holds only weak references.
///
/// It exits once either the network or the worker is gone (or when the tokio
/// runtime shuts down). Refresh failures are retried on the next tick.
fn spawn_manifest_refresher(
    network: Weak<LocalNetwork>,
    worker: Weak<Worker>,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let start = tokio::time::Instant::now() + interval;
        let mut ticker = tokio::time::interval_at(start, interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticker.tick().await;
            let (Some(network), Some(worker)) = (network.upgrade(), worker.upgrade()) else {
                break;
            };
            if let Ok(manifest) = worker.signed_manifest() {
                let _ = network.refresh_manifest(manifest).await;
            }
        }
    })
}

/// Builds a coordinator over an arbitrary [`Directory`] and [`NodeTransport`]
/// (for example the iroh P2P transport) with a fresh in-memory ledger and audit
/// selector.
///
/// # Errors
///
/// Returns an error if the audit selector configuration is invalid or
/// coordinator setup fails.
pub fn build_coordinator(
    client_identity: Arc<Identity>,
    directory: Arc<dyn Directory>,
    transport: Arc<dyn NodeTransport>,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<Coordinator, NodeError> {
    build_coordinator_with_ledger(
        client_identity,
        directory,
        transport,
        Ledger::new(),
        starter_credit,
        audit_bps,
    )
}

/// Builds a coordinator over an arbitrary [`Directory`] and [`NodeTransport`]
/// with a caller-supplied ledger (for example a durable [`Ledger::open`]).
///
/// # Errors
///
/// Returns an error if the audit selector configuration is invalid or
/// coordinator setup fails.
pub fn build_coordinator_with_ledger(
    client_identity: Arc<Identity>,
    directory: Arc<dyn Directory>,
    transport: Arc<dyn NodeTransport>,
    ledger: Ledger,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<Coordinator, NodeError> {
    Coordinator::new(
        client_identity,
        directory,
        transport,
        ledger,
        AuditSelector::new(audit_bps)?,
        starter_credit,
    )
}

/// Builds a coordinator from one type implementing both [`Directory`] and
/// [`NodeTransport`] (for example `IrohClient` or a shared loopback network).
///
/// # Errors
///
/// Returns the same errors as [`build_coordinator`].
pub fn build_coordinator_from<T>(
    client: Arc<T>,
    client_identity: Arc<Identity>,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<Coordinator, NodeError>
where
    T: Directory + NodeTransport + 'static,
{
    build_coordinator_from_with_ledger(
        client,
        client_identity,
        Ledger::new(),
        starter_credit,
        audit_bps,
    )
}

/// Builds a coordinator from one type implementing both [`Directory`] and
/// [`NodeTransport`] with a caller-supplied ledger.
///
/// # Errors
///
/// Returns the same errors as [`build_coordinator_with_ledger`].
pub fn build_coordinator_from_with_ledger<T>(
    client: Arc<T>,
    client_identity: Arc<Identity>,
    ledger: Ledger,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<Coordinator, NodeError>
where
    T: Directory + NodeTransport + 'static,
{
    let directory: Arc<dyn Directory> = client.clone();
    let transport: Arc<dyn NodeTransport> = client;
    build_coordinator_with_ledger(
        client_identity,
        directory,
        transport,
        ledger,
        starter_credit,
        audit_bps,
    )
}

/// Builds a local swarm around any [`Engine`] with caller-supplied identities.
///
/// Use this to keep a stable worker `NodeId` across restarts by passing an
/// identity loaded from `tensornet-identity` (the client identity can stay
/// ephemeral). The worker registers a freshly signed node manifest and a
/// background task renews it at half the manifest TTL while the swarm lives.
///
/// # Errors
///
/// Returns an error if the engine offers no models, signing/registration
/// fails, or audit selection/coordinator setup fails.
pub async fn build_swarm_with_identities(
    engine: Arc<dyn Engine>,
    worker_identity: Arc<Identity>,
    client_identity: Arc<Identity>,
    device: DeviceProfile,
    starter_credit: u64,
    audit_bps: u16,
) -> Result<LocalSwarm, NodeError> {
    build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity,
        client_identity,
        device,
        ledger: Ledger::new(),
        starter_credit,
        audit_bps,
        audit_store: None,
    })
    .await
}

/// Builds a local swarm from explicit identities, ledger, and optional audit
/// store. Used by the CLI `--state-dir` path and embedders that need durable
/// local state.
///
/// # Errors
///
/// Returns an error if the engine offers no models, signing/registration
/// fails, or audit selection/coordinator setup fails.
pub async fn build_swarm_with_config(config: LocalSwarmConfig) -> Result<LocalSwarm, NodeError> {
    let LocalSwarmConfig {
        engine,
        worker_identity,
        client_identity,
        device,
        ledger,
        starter_credit,
        audit_bps,
        audit_store,
    } = config;
    if engine.models().is_empty() {
        return Err(NodeError::NoModelsOffered);
    }
    let worker_id = worker_identity.node_id();
    let client_id = client_identity.node_id();
    let worker = Arc::new(Worker::new(Arc::clone(&worker_identity), engine, device));
    let manifest = worker.signed_manifest().map_err(NodeError::Transport)?;
    let model = manifest
        .manifest
        .models
        .first()
        .cloned()
        .ok_or(NodeError::NoModelsOffered)?;
    let network = Arc::new(LocalNetwork::new());
    let worker_weak = Arc::downgrade(&worker);
    let service: Arc<dyn tensornet_net::NodeService> = worker.clone();
    network
        .register(manifest, service)
        .await
        .map_err(NodeError::Transport)?;
    // Detached task with weak references only: dropping the swarm/coordinator
    // lets it exit on its next tick (or when the runtime shuts down).
    let _refresh = spawn_manifest_refresher(
        Arc::downgrade(&network),
        worker_weak,
        MANIFEST_REFRESH_INTERVAL,
    );
    let audit = AuditSelector::new(audit_bps)?;
    let mut coordinator = Coordinator::new(
        Arc::clone(&client_identity),
        network.clone(),
        network,
        ledger,
        audit,
        starter_credit,
    )?;
    if let Some(store) = audit_store {
        coordinator = coordinator.with_audit_store(store);
    }
    Ok(LocalSwarm {
        coordinator: Arc::new(coordinator),
        worker,
        worker_id,
        client_id,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detected_profile_is_sane() {
        let profile = detected_device_profile();
        assert!(profile.memory_mb >= 2_048);
        assert!(profile.reserve_mb > 0);
        assert!(profile.reserve_mb < profile.memory_mb);
        assert!(profile.usable_memory_mb() > 0);
    }

    #[test]
    fn default_profile_is_stable() {
        assert_eq!(default_device_profile().usable_memory_mb(), 6_144);
    }

    #[tokio::test]
    async fn manifest_refresher_renews_registered_manifest() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([93u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&identity),
            engine,
            default_device_profile(),
        ));
        let service: Arc<dyn tensornet_net::NodeService> = worker.clone();
        network
            .register(worker.signed_manifest().expect("signed manifest"), service)
            .await
            .expect("register");
        let first = network.list_manifests().await[0].clone();
        tokio::time::sleep(Duration::from_millis(5)).await;

        let handle = spawn_manifest_refresher(
            Arc::downgrade(&network),
            Arc::downgrade(&worker),
            Duration::from_millis(10),
        );
        let mut renewed = None;
        for _ in 0..100 {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let current = network.list_manifests().await[0].clone();
            if current.manifest.issued_unix_ms > first.manifest.issued_unix_ms {
                renewed = Some(current);
                break;
            }
        }
        handle.abort();

        let renewed = renewed.expect("manifest should be renewed");
        assert_eq!(renewed.manifest.node_id, identity.node_id());
        assert!(renewed.manifest.issued_unix_ms > first.manifest.issued_unix_ms);
        renewed
            .verify_at(tensornet_net::unix_ms_now().expect("clock"))
            .expect("renewed manifest verifies");
    }

    #[tokio::test]
    async fn explicit_identities_are_preserved_across_builds() {
        let worker_identity = Arc::new(Identity::from_seed([91u8; 32]));
        let client_identity = Arc::new(Identity::from_seed([92u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let swarm = build_swarm_with_identities(
            engine,
            Arc::clone(&worker_identity),
            Arc::clone(&client_identity),
            default_device_profile(),
            100_000,
            0,
        )
        .await
        .expect("swarm");
        assert_eq!(swarm.worker_id, worker_identity.node_id());
        assert_eq!(swarm.client_id, client_identity.node_id());
        assert_eq!(
            swarm
                .worker
                .signed_manifest()
                .expect("signed manifest")
                .manifest
                .node_id,
            swarm.worker_id
        );

        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let second = build_swarm_with_identities(
            engine,
            worker_identity,
            client_identity,
            default_device_profile(),
            100_000,
            0,
        )
        .await
        .expect("second swarm");
        assert_eq!(second.worker_id, swarm.worker_id);
        assert_eq!(second.client_id, swarm.client_id);
        assert_eq!(second.model, swarm.model);
    }
}
