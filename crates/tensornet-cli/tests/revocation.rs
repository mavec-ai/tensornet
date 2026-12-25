#![cfg(unix)]
//! End-to-end test for `tensornet revoke`: the printed token decodes to a valid
//! self-revocation signed by the existing key and does not modify the key file.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use tensornet_iroh::decode_revocation_token;
use tensornet_net::{RevocationReason, unix_ms_now};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "tensornet-cli-revoke-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn revoke_prints_valid_token_and_preserves_key() {
    let dir = TempDir::new();
    let key_path = dir.path.join("worker.key");
    let node_key = tensornet_identity::create_node_key(&key_path).expect("create key");
    let before = fs::read(&key_path).expect("read key");
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));

    let output = Command::new(bin)
        .args([
            "revoke",
            "--identity-key",
            key_path.to_str().expect("utf8 key path"),
            "--reason",
            "compromised",
        ])
        .output()
        .expect("run tensornet revoke");
    assert!(
        output.status.success(),
        "tensornet revoke failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let token = stdout
        .split_whitespace()
        .find(|word| word.starts_with("tensornet-revoke-v1:"))
        .unwrap_or_else(|| panic!("revocation token missing from output: {stdout}"));
    let revocation = decode_revocation_token(token).expect("decode printed token");
    let now = unix_ms_now().expect("clock");
    revocation.verify_at(now).expect("token signature verifies");
    assert_eq!(revocation.revocation.node_id, node_key.identity.node_id());
    assert_eq!(revocation.revocation.reason, RevocationReason::Compromised);
    assert!(revocation.revocation.issued_unix_ms <= now);
    assert!(revocation.revocation.issued_unix_ms > 1_600_000_000_000);

    let after = fs::read(&key_path).expect("read key after revoke");
    assert_eq!(before, after, "revoke must never modify the key file");

    // Seeding a node with a revocation of its own identity is rejected before
    // binding or starting an engine, with self-revocation help.
    let output = Command::new(bin)
        .args([
            "serve",
            "--addr",
            "127.0.0.1:0",
            "--identity-key",
            key_path.to_str().expect("utf8 key path"),
            "--p2p",
            "--p2p-offline",
            "--p2p-bind",
            "127.0.0.1:0",
            "--revocation",
            token,
        ])
        .output()
        .expect("run tensornet serve with own revocation");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("own identity") && stderr.contains("--identity-key"),
        "expected self-revocation help, got: {stderr}"
    );

    // Missing key files are rejected with actionable help, never created.
    let missing = dir.path.join("missing.key");
    let output = Command::new(bin)
        .args([
            "revoke",
            "--identity-key",
            missing.to_str().expect("utf8 key path"),
        ])
        .output()
        .expect("run tensornet revoke on missing key");
    assert!(!output.status.success());
    assert!(!missing.exists(), "revoke must not create a key");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("existing key file"),
        "expected actionable help, got: {stderr}"
    );
}
