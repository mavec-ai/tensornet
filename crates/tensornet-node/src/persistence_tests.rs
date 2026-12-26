use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use tensornet_core::ChatMessage;
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine};
use tensornet_ledger::{JournalEntry, Ledger};
use tensornet_net::LocalNetwork;
use tensornet_store::Store;

use crate::local::{
    LocalSwarm, LocalSwarmConfig, build_coordinator, build_coordinator_from,
    build_coordinator_from_with_ledger, build_coordinator_with_ledger, build_swarm_with_config,
    default_device_profile,
};
use crate::{
    AuditError, AuditReplayStatus, AuditStore, AuditStoreConfig, ChatRequest, NodeError,
    ReplayKind, ReplayReport, ReplayVerifier,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "tensornet-node-persist-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod");
        Self { path }
    }

    fn state(&self) -> PathBuf {
        self.path.join("state")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn open_store(path: &Path) -> Arc<Store> {
    Arc::new(Store::open(path).expect("open store"))
}

fn audit_config() -> AuditStoreConfig {
    AuditStoreConfig {
        max_records: 16,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    }
}

fn chat_request(model: &str) -> ChatRequest {
    ChatRequest {
        model: model.to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 16,
        max_tokens: 5,
    }
}

fn with_verifier(mut swarm: LocalSwarm, verifier: Arc<dyn ReplayVerifier>) -> LocalSwarm {
    let coordinator = Arc::try_unwrap(swarm.coordinator)
        .ok()
        .expect("unique coordinator");
    swarm.coordinator = Arc::new(coordinator.with_replay_verifier(verifier));
    swarm
}

struct CountingSwitchVerifier {
    node: tensornet_core::NodeId,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl ReplayVerifier for CountingSwitchVerifier {
    async fn verify(&self, _record: &crate::AuditRecord) -> Result<ReplayReport, AuditError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == 1 {
            Ok(ReplayReport {
                kind: ReplayKind::WholeMock,
                prompt_tokens: 0,
                completion_tokens: 0,
                stages: 1,
            })
        } else {
            Err(AuditError::Mismatch {
                stage: 0,
                node: self.node,
                reason: "forced mismatch",
            })
        }
    }
}

struct FixedVerifier {
    result: FixedOutcome,
    calls: Arc<AtomicUsize>,
}

enum FixedOutcome {
    Mismatch(tensornet_core::NodeId),
    Unsupported,
}

#[async_trait]
impl ReplayVerifier for FixedVerifier {
    async fn verify(&self, _record: &crate::AuditRecord) -> Result<ReplayReport, AuditError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.result {
            FixedOutcome::Mismatch(node) => Err(AuditError::Mismatch {
                stage: 0,
                node: *node,
                reason: "forced mismatch",
            }),
            FixedOutcome::Unsupported => Err(AuditError::Unsupported {
                model: "unsupported-test".to_owned(),
            }),
        }
    }
}

async fn build_swarm(
    store: Arc<Store>,
    worker_seed: u8,
    client_seed: u8,
    audit_bps: u16,
    audit_store: Option<AuditStore>,
) -> LocalSwarm {
    let ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity: Arc::new(Identity::from_seed([worker_seed; 32])),
        client_identity: Arc::new(Identity::from_seed([client_seed; 32])),
        device: default_device_profile(),
        ledger,
        starter_credit: 100_000,
        audit_bps,
        audit_store,
    })
    .await
    .expect("build swarm")
}

#[tokio::test]
async fn coordinator_persists_audit_records_before_settlement() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("audit");
    let swarm = build_swarm(Arc::clone(&store), 11, 12, 10_000, Some(audit)).await;
    let outcome = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect("chat");
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.clone().expect("record");
    let audit_id = record.audit_id().expect("audit id");
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.client_id)
            .expect("balance")
            .spent,
        outcome.cost
    );
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.worker_id)
            .expect("balance")
            .earned,
        outcome.cost
    );
    drop(swarm);

    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("reopen audit");
    assert_eq!(audit.len(), 1);
    assert_eq!(audit.get(&audit_id), Some(&record));
    let report = audit
        .verify_record(&audit_id, &crate::DeterministicReplay)
        .await
        .expect("verify stored record");
    assert_eq!(report.kind, crate::ReplayKind::WholeMock);
    drop(audit);

    // Unselected completions build no record and store nothing.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let audit2 = AuditStore::open(Arc::clone(&store2), audit_config()).expect("audit2");
    let swarm2 = build_swarm(Arc::clone(&store2), 13, 14, 0, Some(audit2)).await;
    let outcome2 = swarm2
        .coordinator
        .chat(chat_request(&swarm2.model.id))
        .await
        .expect("chat2");
    assert_eq!(outcome2.audit_replay, AuditReplayStatus::NotSelected);
    assert!(outcome2.audit_record.is_none());
    drop(swarm2);
    let audit2 = AuditStore::open(Arc::clone(&store2), audit_config()).expect("reopen audit2");
    assert!(audit2.is_empty());
}

#[tokio::test]
async fn audit_store_failure_rejects_without_replay_slash_or_settlement() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let config = AuditStoreConfig {
        max_records: 1,
        max_bytes: 1024 * 1024,
        compact_records: 1,
        compact_bytes: 1024 * 1024,
    };
    let audit = AuditStore::open(Arc::clone(&store), config).expect("audit");
    let worker_identity = Arc::new(Identity::from_seed([21u8; 32]));
    let client_identity = Arc::new(Identity::from_seed([22u8; 32]));
    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    ledger
        .grant_starter(worker_identity.node_id(), 1_000)
        .expect("worker starter");
    ledger
        .lock_stake(worker_identity.node_id(), 500)
        .expect("stake");
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let mut swarm = build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity,
        client_identity,
        device: default_device_profile(),
        ledger,
        starter_credit: 100_000,
        audit_bps: 10_000,
        audit_store: Some(audit),
    })
    .await
    .expect("build swarm");
    let calls = Arc::new(AtomicUsize::new(0));
    let worker_id = swarm.worker_id;
    swarm = with_verifier(
        swarm,
        Arc::new(CountingSwitchVerifier {
            node: worker_id,
            calls: Arc::clone(&calls),
        }),
    );
    let first = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect("first chat");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let client_after_first = swarm.coordinator.balance(swarm.client_id).expect("balance");
    let worker_after_first = swarm.coordinator.balance(swarm.worker_id).expect("balance");
    assert_eq!(client_after_first.spent, first.cost);
    assert_eq!(worker_after_first.earned, first.cost);
    assert_eq!(worker_after_first.stake_locked, 500);
    assert_eq!(worker_after_first.slashed, 0);

    // Force the next pre-append compaction to fail at the snapshot rename.
    fs::create_dir(state.join("audit.snapshot")).expect("block snapshot path");
    let error = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect_err("second chat must fail on audit store");
    assert!(matches!(error, NodeError::AuditStore(_)), "{error:?}");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "replay must not run");
    assert_eq!(
        swarm.coordinator.balance(swarm.client_id).expect("balance"),
        client_after_first
    );
    assert_eq!(
        swarm.coordinator.balance(swarm.worker_id).expect("balance"),
        worker_after_first,
        "no slash on audit store failure"
    );
    drop(swarm);
    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger");
    assert!(
        ledger
            .journal()
            .iter()
            .all(|entry| !matches!(entry, JournalEntry::Slash { .. }))
    );
}

#[tokio::test]
async fn audit_store_persists_mismatch_and_unavailable_records() {
    // Mismatch evidence is persisted before the audit error and slash.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("audit mismatch");
    let worker_identity = Arc::new(Identity::from_seed([51u8; 32]));
    let client_identity = Arc::new(Identity::from_seed([52u8; 32]));
    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    ledger
        .grant_starter(worker_identity.node_id(), 1_000)
        .expect("starter");
    ledger
        .lock_stake(worker_identity.node_id(), 500)
        .expect("stake");
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let mut swarm = build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity,
        client_identity,
        device: default_device_profile(),
        ledger,
        starter_credit: 100_000,
        audit_bps: 10_000,
        audit_store: Some(audit),
    })
    .await
    .expect("swarm mismatch");
    let calls = Arc::new(AtomicUsize::new(0));
    let worker_id = swarm.worker_id;
    swarm = with_verifier(
        swarm,
        Arc::new(FixedVerifier {
            result: FixedOutcome::Mismatch(worker_id),
            calls: Arc::clone(&calls),
        }),
    );
    let error = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect_err("mismatch must fail");
    assert!(matches!(
        error,
        NodeError::Audit(AuditError::Mismatch { .. })
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    drop(swarm);
    let audit =
        AuditStore::open(Arc::clone(&store), audit_config()).expect("reopen audit mismatch");
    assert_eq!(audit.len(), 1);
    let record = audit.records().next().expect("mismatch record");
    assert_eq!(record.audit_id().expect("id"), audit.ids()[0]);
    drop(audit);
    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger mismatch");
    assert!(
        ledger
            .journal()
            .iter()
            .any(|entry| matches!(entry, JournalEntry::Slash { .. }))
    );

    // Unavailable records also persist and settle.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let audit2 = AuditStore::open(Arc::clone(&store2), audit_config()).expect("audit unavailable");
    let mut swarm2 = build_swarm(Arc::clone(&store2), 53, 54, 10_000, Some(audit2)).await;
    let calls2 = Arc::new(AtomicUsize::new(0));
    swarm2 = with_verifier(
        swarm2,
        Arc::new(FixedVerifier {
            result: FixedOutcome::Unsupported,
            calls: Arc::clone(&calls2),
        }),
    );
    let outcome = swarm2
        .coordinator
        .chat(chat_request(&swarm2.model.id))
        .await
        .expect("unavailable settles");
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Unavailable);
    assert!(outcome.audit_record.is_some());
    assert_eq!(calls2.load(Ordering::SeqCst), 1);
    drop(swarm2);
    let audit2 = AuditStore::open(Arc::clone(&store2), audit_config()).expect("reopen audit2");
    assert_eq!(audit2.len(), 1);
}

#[tokio::test]
async fn canary_probe_appends_to_audit_store() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("audit");
    let swarm = build_swarm(Arc::clone(&store), 31, 32, 0, Some(audit)).await;
    let report = swarm
        .coordinator
        .canary_probe(&swarm.model.id)
        .await
        .expect("canary");
    assert_eq!(report.outcome.audit_replay, AuditReplayStatus::Verified);
    drop(swarm);
    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("reopen audit");
    assert_eq!(audit.len(), 1);
    assert!(audit.get(&report.audit_id).is_some());
}

#[tokio::test]
async fn coordinator_settlement_persists_across_restart() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let swarm = build_swarm(Arc::clone(&store), 41, 42, 0, None).await;
    let first = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect("first chat");
    let client_after_first = swarm.coordinator.balance(swarm.client_id).expect("balance");
    let worker_after_first = swarm.coordinator.balance(swarm.worker_id).expect("balance");
    assert_eq!(client_after_first.starter, 100_000);
    assert_eq!(client_after_first.spent, first.cost);
    assert_eq!(worker_after_first.earned, first.cost);
    drop(swarm);

    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger");
    assert_eq!(
        ledger.account(Identity::from_seed([42u8; 32]).node_id()),
        client_after_first
    );
    assert_eq!(
        ledger.account(Identity::from_seed([41u8; 32]).node_id()),
        worker_after_first
    );
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let swarm = build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity: Arc::new(Identity::from_seed([41u8; 32])),
        client_identity: Arc::new(Identity::from_seed([42u8; 32])),
        device: default_device_profile(),
        ledger,
        starter_credit: 100_000,
        audit_bps: 0,
        audit_store: None,
    })
    .await
    .expect("rebuild swarm");
    let second = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect("second chat");
    let client_after_second = swarm.coordinator.balance(swarm.client_id).expect("balance");
    let worker_after_second = swarm.coordinator.balance(swarm.worker_id).expect("balance");
    assert_eq!(
        client_after_second.starter, 100_000,
        "starter not re-granted"
    );
    assert_eq!(client_after_second.spent, first.cost + second.cost);
    assert_eq!(worker_after_second.earned, first.cost + second.cost);
}

#[tokio::test]
async fn coordinator_audit_slash_persists_across_restart() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let audit = AuditStore::open(Arc::clone(&store), audit_config()).expect("audit");
    let worker_identity = Arc::new(Identity::from_seed([61u8; 32]));
    let client_identity = Arc::new(Identity::from_seed([62u8; 32]));
    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    ledger
        .grant_starter(worker_identity.node_id(), 1_000)
        .expect("starter");
    ledger
        .lock_stake(worker_identity.node_id(), 500)
        .expect("stake");
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let mut swarm = build_swarm_with_config(LocalSwarmConfig {
        engine,
        worker_identity,
        client_identity,
        device: default_device_profile(),
        ledger,
        starter_credit: 100_000,
        audit_bps: 10_000,
        audit_store: Some(audit),
    })
    .await
    .expect("swarm");
    let calls = Arc::new(AtomicUsize::new(0));
    let worker_id = swarm.worker_id;
    swarm = with_verifier(
        swarm,
        Arc::new(FixedVerifier {
            result: FixedOutcome::Mismatch(worker_id),
            calls,
        }),
    );
    let error = swarm
        .coordinator
        .chat(chat_request(&swarm.model.id))
        .await
        .expect_err("mismatch must slash");
    let NodeError::Audit(AuditError::Mismatch { .. }) = error else {
        panic!("unexpected error: {error:?}");
    };
    let worker_after = swarm.coordinator.balance(swarm.worker_id).expect("balance");
    assert_eq!(worker_after.stake_locked, 500 - worker_after.slashed);
    assert!(worker_after.slashed > 0);
    let expected_slashed = worker_after.slashed;
    drop(swarm);

    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger");
    assert_eq!(ledger.slashed_total(), expected_slashed);
    assert_eq!(
        ledger
            .account(Identity::from_seed([61u8; 32]).node_id())
            .slashed,
        expected_slashed
    );
    assert!(
        ledger
            .journal()
            .iter()
            .any(|entry| matches!(entry, JournalEntry::Slash { .. }))
    );
}

#[tokio::test]
async fn local_swarm_and_coordinator_builders_preserve_durable_ledgers() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let network = Arc::new(LocalNetwork::new());
    let client_identity = Arc::new(Identity::from_seed([71u8; 32]));
    let ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    let coordinator = build_coordinator_with_ledger(
        Arc::clone(&client_identity),
        network.clone(),
        network.clone(),
        ledger,
        123,
        0,
    )
    .expect("build coordinator with ledger");
    assert_eq!(
        coordinator
            .balance(client_identity.node_id())
            .expect("balance")
            .starter,
        123
    );
    drop(coordinator);
    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger");
    assert_eq!(ledger.account(client_identity.node_id()).starter, 123);
    let coordinator = build_coordinator_with_ledger(
        Arc::clone(&client_identity),
        network.clone(),
        network.clone(),
        ledger,
        123,
        0,
    )
    .expect("rebuild coordinator with ledger");
    assert_eq!(
        coordinator
            .balance(client_identity.node_id())
            .expect("balance")
            .starter,
        123,
        "starter grant is not duplicated"
    );
    drop(coordinator);

    let client_identity2 = Arc::new(Identity::from_seed([72u8; 32]));
    let ledger = Ledger::open(Arc::clone(&store)).expect("open ledger 2");
    let coordinator = build_coordinator_from_with_ledger(
        Arc::clone(&network),
        Arc::clone(&client_identity2),
        ledger,
        456,
        0,
    )
    .expect("build from with ledger");
    assert_eq!(
        coordinator
            .balance(client_identity2.node_id())
            .expect("balance")
            .starter,
        456
    );
    drop(coordinator);
    let ledger = Ledger::open(Arc::clone(&store)).expect("reopen ledger 2");
    assert_eq!(ledger.account(client_identity2.node_id()).starter, 456);

    // Existing in-memory builders remain non-persistent.
    let memory_client = Arc::new(Identity::from_seed([73u8; 32]));
    let coordinator = build_coordinator(
        Arc::clone(&memory_client),
        network.clone(),
        network.clone(),
        321,
        0,
    )
    .expect("in-memory coordinator");
    assert_eq!(
        coordinator
            .balance(memory_client.node_id())
            .expect("balance")
            .starter,
        321
    );
    let coordinator_from = build_coordinator_from(
        Arc::clone(&network),
        Arc::new(Identity::from_seed([74u8; 32])),
        654,
        0,
    )
    .expect("in-memory coordinator from");
    assert_eq!(
        coordinator_from
            .balance(Identity::from_seed([74u8; 32]).node_id())
            .expect("balance")
            .starter,
        654
    );
}
