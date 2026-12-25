//! In-process loopback demo swarm used by the CLI and gateway tests.

use std::sync::Arc;

use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, NodeId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine};
use tensornet_ledger::Ledger;
use tensornet_net::LocalNetwork;
use tensornet_trust::AuditSelector;

use crate::{Coordinator, NodeError, Worker};

/// A ready-to-use local swarm: one mock worker, one coordinator, shared
/// in-memory ledger and loopback network. Demo/test only: identities are
/// generated fresh and never persisted.
pub struct LocalSwarm {
    pub coordinator: Arc<Coordinator>,
    pub worker_id: NodeId,
    pub client_id: NodeId,
    pub model: ModelProfile,
}

/// Builds a local demo swarm with a fresh mock worker.
///
/// # Errors
///
/// Returns an error if identity generation, registration, or setup fails.
pub async fn build_local_swarm(
    starter_credit: u64,
    audit_bps: u16,
) -> Result<LocalSwarm, NodeError> {
    let worker_identity =
        Arc::new(Identity::generate().map_err(|err| NodeError::Crypto(err.to_string()))?);
    let client_identity =
        Arc::new(Identity::generate().map_err(|err| NodeError::Crypto(err.to_string()))?);
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let device = DeviceProfile {
        kind: DeviceKind::AppleSilicon,
        memory_mb: 8_192,
        reserve_mb: 2_048,
    };
    let worker = Arc::new(Worker::new(Arc::clone(&worker_identity), engine, device));
    let manifest = worker.manifest();
    let model = manifest
        .models
        .first()
        .cloned()
        .ok_or_else(|| NodeError::Crypto("mock engine advertises no models".to_owned()))?;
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
