#![cfg(unix)]
//! End-to-end smoke for `--identity-key`: a persistent key must yield the same
//! worker id across runs, keep the key bytes unchanged, and stay a private
//! 38-byte key file.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "tensornet-cli-identity-{}-{}",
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

fn run_demo_json(bin: &Path, key: &Path) -> Output {
    Command::new(bin)
        .args([
            "demo",
            "--identity-key",
            key.to_str().expect("utf8 key path"),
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
    serde_json::from_slice(&output.stdout).expect("demo --json output")
}

#[test]
fn demo_identity_key_is_stable_and_private() {
    let dir = TempDir::new();
    let key = dir.path.join("worker.key");
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));

    let first = parse_json(&run_demo_json(bin, &key));
    let key_after_first = fs::read(&key).expect("read key after first run");
    let second = parse_json(&run_demo_json(bin, &key));

    for run in [&first, &second] {
        let selected = run["audit_selected"].as_bool().expect("audit_selected");
        let replay = run["audit_replay"].as_str().expect("audit_replay");
        let audit_id = &run["audit_id"];
        assert!(matches!(
            replay,
            "verified" | "unavailable" | "not_selected"
        ));
        if selected {
            // The mock engine is replay-supported, so a selected demo is verified.
            assert_eq!(replay, "verified");
            let id = audit_id.as_str().expect("audit_id present with record");
            assert_eq!(id.len(), 64);
            assert!(
                id.bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            );
        } else {
            assert_eq!(replay, "not_selected");
            assert!(audit_id.is_null());
        }
    }

    let first_worker = first["worker_id"].as_str().expect("worker_id");
    let second_worker = second["worker_id"].as_str().expect("worker_id");
    assert_eq!(
        first_worker.len(),
        64,
        "worker_id must be a full NodeId hex"
    );
    assert_eq!(
        first_worker, second_worker,
        "full worker_id must be stable across runs with --identity-key"
    );
    assert_ne!(
        first["client_id"], second["client_id"],
        "client identity stays ephemeral"
    );
    assert_eq!(
        &key_after_first[..6],
        b"TNID\x00\x01",
        "new key file must start with TNID v1 magic/version"
    );
    assert_eq!(key_after_first.len(), 38);
    assert_eq!(
        fs::read(&key).expect("read key after second run"),
        key_after_first,
        "loading an existing key must not rewrite it"
    );

    let metadata = fs::metadata(&key).expect("key metadata");
    assert_eq!(metadata.len(), 38);
    assert_eq!(
        metadata.permissions().mode() & 0o777,
        0o600,
        "new key file must be created 0600"
    );
}
