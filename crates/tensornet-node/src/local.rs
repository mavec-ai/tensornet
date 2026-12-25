//! In-process loopback demo swarm used by the CLI and gateway tests.

use std::sync::Arc;

use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, NodeId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine};
use tensornet_ledger::Ledger;
use tensornet_net::LocalNetwork;
use tensornet_trust::AuditSelector;

use crate::{Coordinator, NodeError, Worker};

/// A ready-to-use local swarm: one worker, one coordinator, shared in-memory
/// ledger and loopback network. Demo/test only: identities are fresh and
/// never persisted.
pub struct LocalSwarm {
    pub coordinator: Arc<Coordinator>,
    pub worker_id: NodeId,
    pub client_id: NodeId,
    pub model: ModelProfile,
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
    let worker = Arc::new(Worker::new(Arc::clone(&worker_identity), engine, device));
    let manifest = worker.manifest();
    let model = manifest
        .models
        .first()
        .cloned()
        .ok_or(NodeError::NoModelsOffered)?;
    let network = Arc::new(LocalNetwork::new());
    network
        .register(manifest, worker)
        .await
        .map_err(NodeError::Transport)?;
    let ledger = Ledger::new();
    let audit = AuditSelector::new(audit_bps)?;
    let coordinator = Coordinator::new(
        Arc::clone(&client_identity),
        network.clone(),
        network,
        ledger,
        audit,
        starter_credit,
    )?;
    Ok(LocalSwarm {
        coordinator: Arc::new(coordinator),
        worker_id: worker_identity.node_id(),
        client_id: client_identity.node_id(),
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
}
