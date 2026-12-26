#![cfg(unix)]
//! End-to-end tests for `--state-dir`: persisted identities/ledger/audit,
//! single-writer lock rejection, and fail-closed corrupt state.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tensornet_core::NodeId;
use tensornet_ledger::Ledger;
use tensornet_store::Store;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "tensornet-cli-state-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin() -> &'static Path {
    Path::new(env!("CARGO_BIN_EXE_tensornet"))
}

fn run_demo_json(state_dir: &Path) -> Output {
    Command::new(bin())
        .args([
            "demo",
            "--state-dir",
            state_dir.to_str().expect("utf8 state path"),
            "--prompt",
            "hi",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .expect("run tensornet demo")
}

fn parse_json(output: &Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "tensornet demo failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("valid json")
}

fn mode_of(path: &Path) -> u32 {
    fs::symlink_metadata(path)
        .expect("metadata")
        .permissions()
        .mode()
        & 0o777
}

fn parse_node_id(value: &serde_json::Value) -> NodeId {
    let hex = value.as_str().expect("node id string");
    let bytes = hex::decode(hex).expect("hex node id");
    NodeId::from_slice(&bytes).expect("32-byte node id")
}

#[test]
fn state_dir_demo_persists_identities_ledger_and_audit() {
    let temp = TempDir::new();
    let state = temp.path().join("state");

    let first = parse_json(&run_demo_json(&state));
    let second = parse_json(&run_demo_json(&state));
    assert_eq!(first["worker_id"], second["worker_id"]);
    assert_eq!(first["client_id"], second["client_id"]);
    let cost1 = first["cost"].as_u64().expect("cost1");
    let cost2 = second["cost"].as_u64().expect("cost2");
    assert_eq!(
        first["balances"]["client_available"]
            .as_u64()
            .expect("client1"),
        100_000 - cost1
    );
    assert_eq!(
        first["balances"]["worker_earned"]
            .as_u64()
            .expect("worker1"),
        cost1
    );
    assert_eq!(
        second["balances"]["client_available"]
            .as_u64()
            .expect("client2"),
        100_000 - cost1 - cost2
    );
    assert_eq!(
        second["balances"]["worker_earned"]
            .as_u64()
            .expect("worker2"),
        cost1 + cost2
    );

    assert_eq!(mode_of(&state), 0o700);
    // `AuditStore::open` creates `audit.0.wal` eagerly; attached audit record
    // persistence is asserted deterministically by the binary unit test
    // `state_dir_swarm_attaches_persistent_audit_store`.
    for name in [
        "LOCK",
        "worker.key",
        "client.key",
        "ledger.0.wal",
        "audit.0.wal",
    ] {
        let path = state.join(name);
        assert!(path.is_file(), "{name} must exist");
        assert_eq!(mode_of(&path), 0o600, "{name} must be 0600");
    }

    let store = Arc::new(Store::open(&state).expect("reopen store"));
    let ledger = Ledger::open(store).expect("reopen ledger");
    let client_id = parse_node_id(&first["client_id"]);
    let worker_id = parse_node_id(&first["worker_id"]);
    let client = ledger.account(client_id);
    let worker = ledger.account(worker_id);
    assert_eq!(client.starter, 100_000, "starter not re-granted");
    assert_eq!(client.spent, cost1 + cost2);
    assert_eq!(worker.earned, cost1 + cost2);
}

#[test]
fn state_dir_lock_rejects_second_process() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = Arc::new(Store::open(&state).expect("hold state lock"));
    let output = run_demo_json(&state);
    assert!(!output.status.success(), "second process must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("locked"), "{stderr}");
    assert!(stderr.contains("--state-dir"), "{stderr}");
    assert!(!state.join("ledger.0.wal").exists());
    drop(store);
    parse_json(&run_demo_json(&state));
}

#[test]
fn state_dir_corrupt_state_fails_closed() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    fs::create_dir(&state).expect("state dir");
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod state");
    let snapshot = state.join("ledger.snapshot");
    fs::write(&snapshot, b"corrupt ledger state").expect("write corrupt snapshot");
    fs::set_permissions(&snapshot, fs::Permissions::from_mode(0o600)).expect("chmod snapshot");

    let output = run_demo_json(&state);
    assert!(!output.status.success(), "corrupt state must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("corrupt"), "{stderr}");
    assert!(stderr.contains("--state-dir"), "{stderr}");
    assert_eq!(
        fs::read(&snapshot).expect("snapshot unchanged"),
        b"corrupt ledger state",
        "corrupt state must not be reset automatically"
    );

    // Corrupt ledger WAL fails closed and is left byte-for-byte unchanged.
    let temp = TempDir::new();
    let state = temp.path().join("state");
    fs::create_dir(&state).expect("state dir");
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod state");
    let ledger_wal = state.join("ledger.0.wal");
    let corrupt_wal = vec![0xffu8; 84];
    fs::write(&ledger_wal, &corrupt_wal).expect("write corrupt ledger wal");
    fs::set_permissions(&ledger_wal, fs::Permissions::from_mode(0o600)).expect("chmod wal");
    let output = run_demo_json(&state);
    assert!(!output.status.success(), "corrupt ledger WAL must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("corrupt"), "{stderr}");
    assert!(stderr.contains("--state-dir"), "{stderr}");
    assert_eq!(
        fs::read(&ledger_wal).expect("ledger wal unchanged"),
        corrupt_wal,
        "corrupt ledger WAL must not be reset automatically"
    );

    // Corrupt audit snapshot fails closed and is left unchanged.
    let temp = TempDir::new();
    let state = temp.path().join("state");
    fs::create_dir(&state).expect("state dir");
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod state");
    let audit_snapshot = state.join("audit.snapshot");
    fs::write(&audit_snapshot, b"corrupt audit state").expect("write corrupt audit snapshot");
    fs::set_permissions(&audit_snapshot, fs::Permissions::from_mode(0o600))
        .expect("chmod audit snapshot");
    let output = run_demo_json(&state);
    assert!(!output.status.success(), "corrupt audit snapshot must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("corrupt"), "{stderr}");
    assert!(stderr.contains("--state-dir"), "{stderr}");
    assert_eq!(
        fs::read(&audit_snapshot).expect("audit snapshot unchanged"),
        b"corrupt audit state",
        "corrupt audit snapshot must not be reset automatically"
    );

    // Corrupt audit WAL fails closed and is left unchanged.
    let temp = TempDir::new();
    let state = temp.path().join("state");
    fs::create_dir(&state).expect("state dir");
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod state");
    let audit_wal = state.join("audit.0.wal");
    let corrupt_wal = vec![0xffu8; 84];
    fs::write(&audit_wal, &corrupt_wal).expect("write corrupt audit wal");
    fs::set_permissions(&audit_wal, fs::Permissions::from_mode(0o600)).expect("chmod audit wal");
    let output = run_demo_json(&state);
    assert!(!output.status.success(), "corrupt audit WAL must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("corrupt"), "{stderr}");
    assert!(stderr.contains("--state-dir"), "{stderr}");
    assert_eq!(
        fs::read(&audit_wal).expect("audit wal unchanged"),
        corrupt_wal,
        "corrupt audit WAL must not be reset automatically"
    );
}

#[test]
fn state_dir_identity_key_precedence_skips_worker_key() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let key_path = temp.path().join("external-worker.key");
    let output = Command::new(bin())
        .args([
            "id",
            "--identity-key",
            key_path.to_str().expect("utf8 key path"),
        ])
        .output()
        .expect("run tensornet id");
    assert!(
        output.status.success(),
        "tensornet id failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let node_key = tensornet_identity::load_node_key(&key_path).expect("load external key");
    let output = Command::new(bin())
        .args([
            "demo",
            "--state-dir",
            state.to_str().expect("utf8 state path"),
            "--identity-key",
            key_path.to_str().expect("utf8 key path"),
            "--prompt",
            "hi",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .expect("run tensornet demo with identity key");
    let parsed = parse_json(&output);
    assert_eq!(
        parse_node_id(&parsed["worker_id"]),
        node_key.identity.node_id()
    );
    assert!(
        !state.join("worker.key").exists(),
        "explicit --identity-key must not create state_dir/worker.key"
    );
    assert!(state.join("client.key").is_file());
    assert_eq!(mode_of(&state.join("client.key")), 0o600);
    assert!(state.join("ledger.0.wal").is_file());
    assert!(state.join("audit.0.wal").is_file());
}
