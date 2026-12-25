#![cfg(unix)]
//! End-to-end tests for `tensornet id`, `tensornet mesh init|invite|revoke`
//! and mesh `serve` preflight validation (token/key handling before binding).

use std::fs;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tensornet_core::NodeId;
use tensornet_iroh::{
    decode_mesh_invite_token, decode_mesh_revocation_token, encode_mesh_invite_token,
    encode_mesh_revocation_token,
};
use tensornet_net::{
    MAX_MESH_CLOCK_SKEW_MS, MAX_MESH_INVITE_TTL_MS, MESH_SCHEMA_V1, MeshId, MeshInvite,
    MeshRevocation, MeshRevocationSubject, RevocationReason, SignedMeshInvite,
    SignedMeshRevocation, unix_ms_now,
};

struct TempDir {
    path: PathBuf,
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "tensornet-cli-mesh-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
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

fn run(bin: &Path, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .output()
        .expect("run tensornet")
}

fn stderr_text(output: &Output) -> String {
    let raw = String::from_utf8_lossy(&output.stderr);
    let ascii: String = raw
        .chars()
        .map(|ch| if ch.is_ascii() { ch } else { ' ' })
        .collect();
    ascii.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn assert_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "command failed: {}",
        stderr_text(output)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn find_token<'a>(stdout: &'a str, prefix: &str) -> &'a str {
    stdout
        .split_whitespace()
        .find(|word| word.starts_with(prefix))
        .unwrap_or_else(|| panic!("token {prefix:?} missing from output: {stdout}"))
}

fn node_id_from_stdout(stdout: &str) -> String {
    stdout
        .split_whitespace()
        .find(|word| word.len() == 64 && word.chars().all(|ch| ch.is_ascii_hexdigit()))
        .unwrap_or_else(|| panic!("node id missing from output: {stdout}"))
        .to_owned()
}

fn mesh_id_from_stdout(stdout: &str) -> String {
    stdout
        .split_whitespace()
        .find(|word| word.len() == 64 && word.chars().all(|ch| ch.is_ascii_hexdigit()))
        .unwrap_or_else(|| panic!("mesh id missing from output: {stdout}"))
        .to_owned()
}

#[test]
fn id_and_mesh_init_create_stable_private_keys() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let worker_key = dir.path.join("worker.key");
    let worker_key_str = worker_key.to_str().expect("utf8 key path");

    let stdout = assert_success(&run(bin, &["id", "--identity-key", worker_key_str]));
    let first_id = node_id_from_stdout(&stdout);
    let first_bytes = fs::read(&worker_key).expect("read worker key");
    assert_eq!(&first_bytes[..6], b"TNID\x00\x01");
    assert_eq!(first_bytes.len(), 38);
    assert_eq!(
        fs::metadata(&worker_key)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    let loaded = tensornet_identity::load_node_key(&worker_key).expect("load worker key");
    assert_eq!(loaded.identity.node_id().to_string(), first_id);
    let stdout = assert_success(&run(bin, &["id", "--identity-key", worker_key_str]));
    assert_eq!(node_id_from_stdout(&stdout), first_id);
    assert_eq!(
        fs::read(&worker_key).expect("read again"),
        first_bytes,
        "id must not rewrite an existing key"
    );

    let mesh_key = dir.path.join("mesh.key");
    let mesh_key_str = mesh_key.to_str().expect("utf8 mesh path");
    let stdout = assert_success(&run(bin, &["mesh", "init", "--mesh-key", mesh_key_str]));
    let mesh_id = mesh_id_from_stdout(&stdout);
    let authority = tensornet_identity::load_node_key(&mesh_key).expect("load mesh key");
    assert_eq!(
        mesh_id,
        MeshId::from_authority(&authority.identity).to_string()
    );
    let bytes = fs::read(&mesh_key).expect("read mesh key");
    let stdout = assert_success(&run(bin, &["mesh", "init", "--mesh-key", mesh_key_str]));
    assert_eq!(mesh_id_from_stdout(&stdout), mesh_id);
    assert_eq!(fs::read(&mesh_key).expect("read mesh key again"), bytes);
}

#[test]
fn mesh_invite_and_revoke_tokens_verify_and_preserve_keys() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let worker_key = dir.path.join("worker.key");
    let mesh_key = dir.path.join("mesh.key");
    let worker_hex = node_id_from_stdout(&assert_success(&run(
        bin,
        &["id", "--identity-key", worker_key.to_str().expect("utf8")],
    )));
    let mesh_hex = mesh_id_from_stdout(&assert_success(&run(
        bin,
        &[
            "mesh",
            "init",
            "--mesh-key",
            mesh_key.to_str().expect("utf8"),
        ],
    )));
    let mesh_bytes_before = fs::read(&mesh_key).expect("read mesh key");

    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "invite",
            "--mesh-key",
            mesh_key.to_str().expect("utf8"),
            "--invitee",
            &worker_hex,
            "--ttl-hours",
            "2",
        ],
    ));
    assert!(
        stdout.contains("older invites remain valid"),
        "missing old-invite rotation hint: {stdout}"
    );
    let token = find_token(&stdout, "tensornet-mesh-invite-v1:");
    let invite = decode_mesh_invite_token(token).expect("decode invite token");
    let now = unix_ms_now().expect("clock");
    invite.verify_at(now).expect("invite token verifies");
    assert_eq!(invite.mesh_id().to_string(), mesh_hex);
    assert_eq!(invite.invitee().to_string(), worker_hex);
    assert_eq!(
        invite.expires_unix_ms() - invite.invite.issued_unix_ms,
        2 * 3_600_000
    );
    assert_ne!(invite.nonce(), [0u8; 16]);
    assert!(
        stdout.contains(&hex::encode(invite.nonce())),
        "invite id/nonce missing from output: {stdout}"
    );

    // Member revocation token.
    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_key.to_str().expect("utf8"),
            "--member",
            &worker_hex,
            "--reason",
            "compromised",
        ],
    ));
    let token = find_token(&stdout, "tensornet-mesh-revoke-v1:");
    let revocation = decode_mesh_revocation_token(token).expect("decode member revocation");
    revocation
        .verify_at(now)
        .expect("member revocation verifies");
    assert_eq!(revocation.mesh_id().to_string(), mesh_hex);
    assert_eq!(
        revocation.revocation.subject,
        MeshRevocationSubject::Member(invite.invitee())
    );
    assert_eq!(revocation.revocation.reason, RevocationReason::Compromised);

    // Invite-nonce revocation token.
    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_key.to_str().expect("utf8"),
            "--invite-id",
            &hex::encode(invite.nonce()),
            "--reason",
            "superseded",
        ],
    ));
    let token = find_token(&stdout, "tensornet-mesh-revoke-v1:");
    let revocation = decode_mesh_revocation_token(token).expect("decode invite revocation");
    revocation
        .verify_at(now)
        .expect("invite revocation verifies");
    assert_eq!(
        revocation.revocation.subject,
        MeshRevocationSubject::Invite(invite.nonce())
    );
    assert_eq!(revocation.revocation.reason, RevocationReason::Superseded);

    assert_eq!(
        fs::read(&mesh_key).expect("read mesh key after invite/revoke"),
        mesh_bytes_before,
        "invite/revoke must never modify the mesh key"
    );

    // Missing authority keys are rejected with actionable help, never created.
    let missing = dir.path.join("missing-mesh.key");
    for args in [
        vec![
            "mesh",
            "invite",
            "--mesh-key",
            missing.to_str().expect("utf8"),
            "--invitee",
            &worker_hex,
        ],
        vec![
            "mesh",
            "revoke",
            "--mesh-key",
            missing.to_str().expect("utf8"),
            "--member",
            &worker_hex,
        ],
    ] {
        let output = run(bin, &args);
        assert!(!output.status.success());
        assert!(!missing.exists(), "authority key must not be created");
        let stderr = stderr_text(&output);
        assert!(stderr.contains("mesh init"), "expected help, got {stderr}");
    }
}

#[test]
fn mesh_invite_rejects_bad_ttl_targets_and_keys() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let mesh_key = dir.path.join("mesh.key");
    let mesh_key_str = mesh_key.to_str().expect("utf8");
    let worker_hex = "11".repeat(32);
    assert_success(&run(bin, &["mesh", "init", "--mesh-key", mesh_key_str]));

    for ttl in ["0", "721"] {
        let output = run(
            bin,
            &[
                "mesh",
                "invite",
                "--mesh-key",
                mesh_key_str,
                "--invitee",
                &worker_hex,
                "--ttl-hours",
                ttl,
            ],
        );
        assert!(!output.status.success());
        let stderr = stderr_text(&output);
        assert!(stderr.contains("--ttl-hours"), "got {stderr}");
    }
    let max_ttl = MAX_MESH_INVITE_TTL_MS / 3_600_000;
    assert_eq!(max_ttl, 720);

    let output = run(
        bin,
        &[
            "mesh",
            "invite",
            "--mesh-key",
            mesh_key_str,
            "--invitee",
            "not-hex",
        ],
    );
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("64-character"), "got {stderr}");

    let output = run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_key_str,
            "--member",
            &worker_hex,
            "--invite-id",
            &"22".repeat(16),
        ],
    );
    assert!(!output.status.success());
    let output = run(bin, &["mesh", "revoke", "--mesh-key", mesh_key_str]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("--member"), "got {stderr}");

    let output = run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_key_str,
            "--invite-id",
            "abcd",
        ],
    );
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("32-character"), "got {stderr}");
}

#[test]
fn serve_mesh_preflight_rejects_bad_input_before_binding_or_engine() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let worker_key = dir.path.join("worker.key");
    let other_key = dir.path.join("other.key");
    let mesh_key = dir.path.join("mesh.key");
    let worker_path = worker_key.to_str().expect("utf8");
    let other_path = other_key.to_str().expect("utf8");
    let mesh_path = mesh_key.to_str().expect("utf8");
    let worker_hex = node_id_from_stdout(&assert_success(&run(
        bin,
        &["id", "--identity-key", worker_path],
    )));
    assert_success(&run(bin, &["id", "--identity-key", other_path]));
    assert_success(&run(bin, &["mesh", "init", "--mesh-key", mesh_path]));

    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "invite",
            "--mesh-key",
            mesh_path,
            "--invitee",
            &worker_hex,
            "--ttl-hours",
            "1",
        ],
    ));
    let invite_token = find_token(&stdout, "tensornet-mesh-invite-v1:").to_owned();
    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_path,
            "--member",
            &worker_hex,
        ],
    ));
    let member_revoke_token = find_token(&stdout, "tensornet-mesh-revoke-v1:").to_owned();
    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "revoke",
            "--mesh-key",
            mesh_path,
            "--invite-id",
            &hex::encode(
                decode_mesh_invite_token(&invite_token)
                    .expect("decode")
                    .nonce(),
            ),
        ],
    ));
    let invite_revoke_token = find_token(&stdout, "tensornet-mesh-revoke-v1:").to_owned();

    let serve = |extra: &[&str]| {
        let mut args = vec![
            "serve",
            "--addr",
            "127.0.0.1:0",
            "--p2p",
            "--p2p-offline",
            "--p2p-bind",
            "127.0.0.1:0",
        ];
        args.extend_from_slice(extra);
        run(bin, &args)
    };

    // Public --revocation mixed with mesh invite.
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--revocation",
        "tensornet-revoke-v1:00",
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("cannot be combined") && stderr.contains("--mesh-revocation"),
        "got {stderr}"
    );

    // Missing identity key (manual preflight, not clap generic error).
    let output = serve(&["--mesh-invite", &invite_token]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("--identity-key") && stderr.contains("tensornet id"),
        "got {stderr}"
    );

    // Invitee mismatch with an existing other key.
    let output = serve(&["--identity-key", other_path, "--mesh-invite", &invite_token]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("does not match") && stderr.contains("Issue the invite"),
        "got {stderr}"
    );

    // Existing --identity-key path required in mesh mode; missing file is not
    // created for an otherwise valid invite.
    let missing_key = dir.path.join("missing-worker.key");
    let missing_path = missing_key.to_str().expect("utf8 missing path");
    let output = serve(&[
        "--identity-key",
        missing_path,
        "--mesh-invite",
        &invite_token,
    ]);
    assert!(!output.status.success());
    assert!(
        !missing_key.exists(),
        "mesh serve must not create a missing identity key"
    );
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("Mesh mode requires an existing --identity-key"),
        "got {stderr}"
    );

    // Member revocation of the invitee.
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--mesh-revocation",
        &member_revoke_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("has been revoked")
            && stderr.contains("new worker identity")
            && stderr.contains("tensornet id"),
        "got {stderr}"
    );

    // Invite-nonce revocation of the invite.
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--mesh-revocation",
        &invite_revoke_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("has been revoked") && stderr.contains("new mesh invite"),
        "got {stderr}"
    );

    // Expired invite token.
    let authority = tensornet_identity::load_node_key(&mesh_key).expect("authority");
    let now = unix_ms_now().expect("clock");
    let expired = SignedMeshInvite::sign(
        &authority.identity,
        MeshInvite {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority.identity),
            invitee: decode_mesh_invite_token(&invite_token)
                .expect("decode")
                .invitee(),
            issued_unix_ms: now - 10_000,
            expires_unix_ms: now - 5_000,
            nonce: [5u8; 16],
        },
    )
    .expect("sign expired invite");
    let expired_token = encode_mesh_invite_token(&expired).expect("encode expired");
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &expired_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("invalid mesh invite") || stderr.contains("expired"),
        "got {stderr}"
    );

    // Tampered token from another mesh.
    let other_authority = tensornet_identity::load_node_key(&other_key).expect("other");
    let foreign = SignedMeshRevocation::sign(
        &other_authority.identity,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&other_authority.identity),
            subject: MeshRevocationSubject::Member(NodeId::new([9u8; 32])),
            issued_unix_ms: now,
            reason: RevocationReason::Retired,
        },
    )
    .expect("foreign revocation");
    let foreign_token =
        tensornet_iroh::encode_mesh_revocation_token(&foreign).expect("encode foreign");
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--mesh-revocation",
        &foreign_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("different mesh"), "got {stderr}");

    // Malformed token.
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        "tensornet-mesh-invite-v1:zz",
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("mesh invite token"), "got {stderr}");

    // Not-yet-valid invite beyond skew.
    let future_invite = SignedMeshInvite::sign(
        &authority.identity,
        MeshInvite {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority.identity),
            invitee: decode_mesh_invite_token(&invite_token)
                .expect("decode")
                .invitee(),
            issued_unix_ms: now + MAX_MESH_CLOCK_SKEW_MS + 10_000,
            expires_unix_ms: now + MAX_MESH_CLOCK_SKEW_MS + 20_000,
            nonce: [6u8; 16],
        },
    )
    .expect("sign future invite");
    let future_token = encode_mesh_invite_token(&future_invite).expect("encode future");
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &future_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("invalid mesh invite") && stderr.contains("future"),
        "got {stderr}"
    );

    // Structurally valid invite with a tampered 64-byte signature.
    let mut tampered_invite = decode_mesh_invite_token(&invite_token).expect("decode");
    tampered_invite.signature[0] ^= 0xff;
    let tampered_token = encode_mesh_invite_token(&tampered_invite).expect("encode tampered");
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &tampered_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("invalid mesh invite") && stderr.contains("signature"),
        "got {stderr}"
    );

    // Invalid token is rejected before the missing identity key path is loaded
    // or created.
    let missing_for_invalid = dir.path.join("missing-invalid.key");
    let output = serve(&[
        "--identity-key",
        missing_for_invalid.to_str().expect("utf8"),
        "--mesh-invite",
        &tampered_token,
    ]);
    assert!(!output.status.success());
    assert!(
        !missing_for_invalid.exists(),
        "invalid token must not create identity key"
    );
    let stderr = stderr_text(&output);
    assert!(stderr.contains("invalid mesh invite"), "got {stderr}");

    // Malformed mesh revocation token.
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--mesh-revocation",
        "tensornet-mesh-revoke-v1:zz",
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(stderr.contains("mesh revocation token"), "got {stderr}");

    // Future-dated mesh revocation beyond skew.
    let future_revocation = SignedMeshRevocation::sign(
        &authority.identity,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority.identity),
            subject: MeshRevocationSubject::Member(NodeId::new([8u8; 32])),
            issued_unix_ms: now + MAX_MESH_CLOCK_SKEW_MS + 10_000,
            reason: RevocationReason::Retired,
        },
    )
    .expect("sign future revocation");
    let future_revocation_token =
        encode_mesh_revocation_token(&future_revocation).expect("encode future revocation");
    let output = serve(&[
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
        "--mesh-revocation",
        &future_revocation_token,
    ]);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("mesh revocation token") && stderr.contains("future"),
        "got {stderr}"
    );

    // More than 64 distinct mesh revocations rejected before binding.
    let many_tokens: Vec<String> = (0u8..65)
        .map(|index| {
            let mut seed = [0u8; 32];
            seed[0] = index;
            seed[1] = 0x77;
            let revocation = SignedMeshRevocation::sign(
                &authority.identity,
                MeshRevocation {
                    schema: MESH_SCHEMA_V1,
                    mesh_id: MeshId::from_authority(&authority.identity),
                    subject: MeshRevocationSubject::Member(NodeId::new(seed)),
                    issued_unix_ms: now,
                    reason: RevocationReason::Retired,
                },
            )
            .expect("sign batch revocation");
            encode_mesh_revocation_token(&revocation).expect("encode batch revocation")
        })
        .collect();
    let mut many_args = vec![
        "serve",
        "--addr",
        "127.0.0.1:0",
        "--p2p",
        "--p2p-offline",
        "--p2p-bind",
        "127.0.0.1:0",
        "--identity-key",
        worker_path,
        "--mesh-invite",
        &invite_token,
    ];
    for token in &many_tokens {
        many_args.push("--mesh-revocation");
        many_args.push(token);
    }
    let output = run(bin, &many_args);
    assert!(!output.status.success());
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("too many distinct mesh revocations"),
        "got {stderr}"
    );

    // Preflight validation wins before TCP binding: a pre-bound port is not
    // reported as a bind error when the token is invalid.
    let occupied = TcpListener::bind("127.0.0.1:0").expect("bind occupied listener");
    let occupied_addr = occupied.local_addr().expect("occupied addr");
    let occupied_output = run(
        bin,
        &[
            "serve",
            "--addr",
            &occupied_addr.to_string(),
            "--p2p",
            "--p2p-offline",
            "--p2p-bind",
            "127.0.0.1:0",
            "--identity-key",
            worker_path,
            "--mesh-invite",
            &tampered_token,
        ],
    );
    assert!(!occupied_output.status.success());
    let stderr = stderr_text(&occupied_output);
    assert!(
        stderr.contains("invalid mesh invite") && !stderr.contains("cannot bind"),
        "preflight must fail before binding: {stderr}"
    );
    drop(occupied);
}

#[test]
fn mesh_invite_ttl_boundaries_one_and_720_hours_are_accepted() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let mesh_key = dir.path.join("mesh.key");
    let mesh_key_str = mesh_key.to_str().expect("utf8");
    let worker_hex = "33".repeat(32);
    assert_success(&run(bin, &["mesh", "init", "--mesh-key", mesh_key_str]));
    let now = unix_ms_now().expect("clock");
    for ttl in ["1", "720"] {
        let stdout = assert_success(&run(
            bin,
            &[
                "mesh",
                "invite",
                "--mesh-key",
                mesh_key_str,
                "--invitee",
                &worker_hex,
                "--ttl-hours",
                ttl,
            ],
        ));
        let token = find_token(&stdout, "tensornet-mesh-invite-v1:");
        let invite = decode_mesh_invite_token(token).expect("decode");
        invite.verify_at(now).expect("verifies");
        assert_eq!(
            invite.expires_unix_ms() - invite.invite.issued_unix_ms,
            ttl.parse::<u64>().expect("ttl") * 3_600_000
        );
    }
}

#[test]
fn serve_mesh_positive_startup_canonicalizes_revocations_and_exits_on_sigint() {
    let dir = TempDir::new();
    let bin = Path::new(env!("CARGO_BIN_EXE_tensornet"));
    let worker_key = dir.path.join("worker.key");
    let mesh_key = dir.path.join("mesh.key");
    let worker_path = worker_key.to_str().expect("utf8");
    let mesh_path = mesh_key.to_str().expect("utf8");
    let worker_hex = node_id_from_stdout(&assert_success(&run(
        bin,
        &["id", "--identity-key", worker_path],
    )));
    let mesh_hex = mesh_id_from_stdout(&assert_success(&run(
        bin,
        &["mesh", "init", "--mesh-key", mesh_path],
    )));
    let stdout = assert_success(&run(
        bin,
        &[
            "mesh",
            "invite",
            "--mesh-key",
            mesh_path,
            "--invitee",
            &worker_hex,
            "--ttl-hours",
            "1",
        ],
    ));
    let invite_token = find_token(&stdout, "tensornet-mesh-invite-v1:").to_owned();
    let authority = tensornet_identity::load_node_key(&mesh_key).expect("authority");
    let now = unix_ms_now().expect("clock");
    let subject = MeshRevocationSubject::Member(NodeId::new([44u8; 32]));
    let older = SignedMeshRevocation::sign(
        &authority.identity,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority.identity),
            subject,
            issued_unix_ms: now.saturating_sub(1_000).max(1),
            reason: RevocationReason::Retired,
        },
    )
    .expect("older revocation");
    let newer = SignedMeshRevocation::sign(
        &authority.identity,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority.identity),
            subject,
            issued_unix_ms: now,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("newer revocation");
    let older_token = encode_mesh_revocation_token(&older).expect("encode older");
    let newer_token = encode_mesh_revocation_token(&newer).expect("encode newer");

    let probe = TcpListener::bind("127.0.0.1:0").expect("probe bind");
    let port = probe.local_addr().expect("probe addr").port();
    drop(probe);

    let log_path = dir.path.join("serve.log");
    let log = fs::File::create(&log_path).expect("create log");
    let log_err = log.try_clone().expect("clone log");
    let mut child = Command::new(bin)
        .args([
            "serve",
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--identity-key",
            worker_path,
            "--p2p",
            "--p2p-offline",
            "--p2p-bind",
            "127.0.0.1:0",
            "--mesh-invite",
            &invite_token,
            "--mesh-revocation",
            &older_token,
            "--mesh-revocation",
            &newer_token,
        ])
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        .spawn()
        .expect("spawn mesh serve");

    let deadline = Instant::now() + Duration::from_secs(10);
    let contents = loop {
        let current = fs::read_to_string(&log_path).unwrap_or_default();
        if current.contains("tensornet-peer-v1:") || child.try_wait().expect("try_wait").is_some() {
            break current;
        }
        assert!(
            Instant::now() < deadline,
            "mesh serve did not start; log: {current}"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        contents.contains("tensornet-peer-v1:"),
        "mesh serve exited early; log: {contents}"
    );
    assert!(contents.contains("private mesh"), "log: {contents}");
    assert!(contents.contains(&mesh_hex), "log: {contents}");
    assert!(
        contents.contains("1 mesh revocation(s)"),
        "duplicate subject must canonicalize to one revision count; log: {contents}"
    );

    // SIGINT graceful shutdown (Ctrl-C path).
    let status = Command::new("kill")
        .arg("-INT")
        .arg(child.id().to_string())
        .status()
        .expect("send SIGINT");
    assert!(status.success(), "kill -INT failed");
    let deadline = Instant::now() + Duration::from_secs(10);
    let exit = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "mesh serve did not exit on SIGINT"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(exit.code(), Some(0), "mesh serve exit status: {exit:?}");
    let final_log = fs::read_to_string(&log_path).unwrap_or_default();
    assert!(final_log.contains("shutting down"), "log: {final_log}");
}
