# M4-A Identity, Signed Manifests, and Wire Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build the transport-independent M4-A foundation: validated bounded protocol data, a persistent Ed25519 identity file store, signed time-bounded node manifests, and a framed versioned wire contract with async stream I/O.

**Architecture:** `tensornet-core` owns shared limits and validated IDs; new `tensornet-identity` owns key file I/O; `tensornet-net` owns signed directory manifests (`manifest` module) and the framed wire contract (`wire` module) used by `LocalNetwork`; `tensornet-node` produces/consumes signed manifests and accepts explicit identities; `tensornet-cli` exposes `--identity-key`. No transport/I/O socket is added in M4-A.

**Tech Stack:** Rust 1.96.1 edition 2024, postcard, ed25519-dalek (via `tensornet-crypto`), BLAKE3, thiserror, tokio (`AsyncRead`/`AsyncWrite` + `duplex` tests), getrandom, uuid.

**Spec:** `docs/superpowers/specs/2026-12-25-m4a-identity-signed-manifests-wire-contract-design.md`

## Global Constraints

- Rust 1.96.1, edition 2024, `#![forbid(unsafe_code)]` in every crate.
- `tensornet-core` remains pure data/validation: no I/O, no clock, no workspace dependencies.
- No new external crates beyond workspace deps already present (`getrandom`, `uuid`, `thiserror`, `tokio`, `serde`, `postcard`, plus `libc`/`rustix` promoted from the existing transitive lockfile for `O_NOFOLLOW`/`O_NONBLOCK` and effective-UID checks).
- Postcard is the only canonical encoding; decode rejects trailing bytes.
- Limits (exact): messages `64`, per-content `256 KiB`, total content `1 MiB`, model id `1..=64` ASCII `[A-Za-z0-9._-]`, frame `4 MiB`, output `2 MiB`, stream delta `64 KiB`, remote error `4096` bytes, request `max_tokens` `1..=1_048_576`, `context_tokens` `1..=16_777_216`.
- Manifest: schema `1`, domain `tensornet.manifest.v1`, default TTL `24h`, max TTL `7d`, max clock skew `5m`, signature 64 bytes.
- Identity file: exact 38 bytes = `TNID` + `u16` big-endian version `1` + 32-byte seed; Unix mode must have no group/other bits (`0600` created).
- Every commit is preceded by a subagent code review; all gates must be clean before commit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.

## Review Focus

1. Concurrent `load_or_create` on the same missing path must never overwrite a winner's key or return two different identities.
2. Symlink, directory, loose-permission (`0644`), wrong magic/version, truncated/oversized key files must fail closed without printing seed bytes.
3. A hostile length prefix (`0xFFFF_FFFF` / zero / mismatched length) must fail before allocating a 4 GiB buffer; clean EOF returns `Ok(None)` while partial prefix/body errors.
4. Manifests that are unsigned, signed by another key, expired, future-dated beyond skew, structurally invalid, or replayed past expiry must never enter directory/coordinator selection or poison digest-conflict checks.
5. Decoded frames with invalid `RequestId` values or control characters in `RemoteError.message` must be rejected even when the constructor was bypassed.

---

### Task 1: Core limits, model-id validation, validated `RequestId`

**Files:**
- Modify: `crates/tensornet-core/src/error.rs`, `crates/tensornet-core/src/ids.rs`, `crates/tensornet-core/src/protocol.rs`, `crates/tensornet-core/src/lib.rs`
- Test: inline `#[cfg(test)]` modules in `ids.rs` / `lib.rs`

**Interfaces:**
- Produces:
  - `CoreError::InvalidModelId(String)`
  - `protocol::{MAX_MESSAGES, MAX_MESSAGE_CONTENT_BYTES, MAX_TOTAL_CONTENT_BYTES, MAX_MODEL_ID_BYTES}`
  - `protocol::validate_model_id(&str) -> Result<(), CoreError>`
  - `RequestId::validate(&self) -> Result<(), CoreError>`
  - `RequestId: Serialize` (derived) + validating manual `Deserialize`
- Consumes: existing `RequestId::parse`, `validate_messages`.

- [x] **Step 1: Write failing tests** in `tensornet-core`: `validate_messages` rejects 65 messages, 256 KiB + 1 char content, total content > 1 MiB, accepts exact boundaries; `validate_model_id` accepts `mock-tiny`, `SmolLM2-135M-Instruct-Q4_K_M`, rejects empty, 65 chars, spaces, `/`, non-ASCII; `codec::decode::<RequestId>` rejects postcard-encoded empty/129-char/non-ASCII strings and round-trips a valid id.
- [x] **Step 2: Run `cargo test -p tensornet-core`; confirm new tests fail.**
- [x] **Step 3: Implement** constants, `CoreError` variant, `validate_model_id`, bounded `validate_messages`, `RequestId::validate`, manual `Deserialize` via `String::deserialize` + `RequestId::parse` mapped to `serde::de::Error::custom`; re-export new items in `lib.rs`.
- [x] **Step 4: Run `cargo test -p tensornet-core`; all pass.**

### Task 2: `tensornet-identity` crate

**Files:**
- Create: `crates/tensornet-identity/Cargo.toml`, `crates/tensornet-identity/src/lib.rs`
- Modify: root `Cargo.toml` (workspace member), `Cargo.lock`

**Interfaces:**
- Produces:
  - `tensornet_identity::{KEY_FILE_MAGIC, KEY_FILE_VERSION, KEY_FILE_BYTES, IdentityStoreError, load, create, load_or_create}`
  - `load(path: &Path) -> Result<Identity, IdentityStoreError>`
  - `create(path: &Path) -> Result<Identity, IdentityStoreError>`
  - `load_or_create(path: &Path) -> Result<Identity, IdentityStoreError>`
- Consumes: `tensornet_crypto::Identity::{from_seed, node_id}`, `getrandom::fill`, `uuid` for temp names, `libc` (`O_NOFOLLOW`/`O_NONBLOCK`/`ELOOP`), `rustix::process::geteuid` (effective-UID checks).

- [x] **Step 1: Write failing tests** (lib.rs `tests` module): create writes 38 bytes `TNID` + version 1 + seed and mode `0600`; reload same `NodeId`; create on existing path returns `AlreadyExists` and does not modify content; `load_or_create` idempotent; 8-thread barrier concurrent `load_or_create` yields one `NodeId` and valid file; reject loose mode `0644`, wrong magic, wrong version, 37/39-byte files, symlink to key, directory path; missing parent dirs created `0700`.
- [x] **Step 2: Add crate + workspace member; run tests; confirm fail.**
- [x] **Step 3: Implement** exact format, permission checks (Unix `PermissionsExt`/`OpenOptionsExt`/`DirBuilderExt`), symlink/regular checks, temp file + `sync_all` + `hard_link` publish + cleanup, load-or-create race retry, `IdentityStoreError` with no seed in messages.
- [x] **Step 4: Run `cargo test -p tensornet-identity`; all pass; `cargo clippy -p tensornet-identity --all-targets -- -D warnings`.**

### Task 3: Signed node manifests in `tensornet-net`

**Files:**
- Create: `crates/tensornet-net/src/manifest.rs`
- Modify: `crates/tensornet-net/src/lib.rs` (manifest re-exports, `NetError`, `NodeManifest` moved/re-exported, `Directory`, `LocalNetwork::register/list_manifests`, tests use signed manifests)
- Modify: `crates/tensornet-llama/src/manifest.rs` (delegate `validate_model_id` to core)

**Interfaces:**
- Produces:
  - `manifest::{MANIFEST_SCHEMA_V1, MANIFEST_SIGNING_DOMAIN, DEFAULT_MANIFEST_TTL_MS, MAX_MANIFEST_TTL_MS, MAX_MANIFEST_CLOCK_SKEW_MS, ManifestError, NodeManifest, SignedNodeManifest, unix_ms_now}`
  - `NodeManifest::validate(&self) -> Result<(), ManifestError>`
  - `SignedNodeManifest::sign(&Identity, NodeManifest) -> Result<SignedNodeManifest, ManifestError>`
  - `SignedNodeManifest::verify_at(&self, now_unix_ms: u64) -> Result<(), ManifestError>`
  - `NetError::InvalidManifest(#[from] ManifestError)`
  - `Directory::manifests() -> Result<Vec<SignedNodeManifest>, NetError>`
  - `LocalNetwork::register(SignedNodeManifest, Arc<dyn NodeService>)`, `list_manifests() -> Vec<SignedNodeManifest>`
- Consumes: `tensornet_core::{codec, validate_model_id, ...}`, `tensornet_crypto::Identity`.

- [x] **Step 1: Write failing manifest tests** in `manifest.rs`: sign/verify roundtrip with fixed `now`; deterministic signature; wrong signer (`node_id` mismatch on sign and foreign signature on verify); tampered device/model/engine/expiry fields rejected; schema != 1; empty models; duplicate model ids; zero layers/weights/kv; `memory_mb == 0`; `reserve_mb >= memory_mb`; TTL 0 and > 7 days; expired; future-dated beyond skew; exact skew boundary accepted; signature wrong length; codec roundtrip; `unix_ms_now() > 0`.
- [x] **Step 2: Update net tests** (`register_list_and_duplicate_rejection`, `infer_roundtrips_through_wire_codec`, `deregister_removes_node`) to use `SignedNodeManifest`; add tests `register_rejects_tampered_expired_and_future_manifests` and `refresh_manifest_rotates_valid_manifest_and_rejects_invalid` (the latter added during review hardening for manifest renewal). Run `cargo test -p tensornet-net`; confirm failures.
- [x] **Step 3: Implement** `manifest.rs` and net API changes; keep `LocalNetwork::infer` wire-codec behavior for this task (framed path lands in Task 4).
- [x] **Step 4: Run `cargo test -p tensornet-net -p tensornet-llama`; all pass.**

### Task 4: Framed wire contract v2 + LocalNetwork framed/error round-trip

**Files:**
- Create: `crates/tensornet-net/src/wire.rs`
- Modify: `crates/tensornet-net/src/lib.rs` (`NetError::{Wire, Remote}`, `LocalNetwork::infer` framed path, re-exports), `crates/tensornet-net/Cargo.toml` (tokio `io-util` already workspace)
- Test: `wire.rs` tests + net tests

**Interfaces:**
- Produces:
  - `wire::{WIRE_PROTOCOL_VERSION, MAX_FRAME_BYTES, MAX_OUTPUT_BYTES, MAX_CHUNK_BYTES, MAX_REMOTE_ERROR_BYTES, MAX_REQUEST_TOKENS, MAX_CONTEXT_TOKENS, WireError, WireFrame, WireBody, RemoteError, RemoteErrorCode, StreamChunk, encode_frame, decode_frame, write_frame, read_frame}`
  - `RemoteError::new(Option<RequestId>, RemoteErrorCode, impl Into<String>) -> RemoteError`
  - `WireFrame::new(WireBody) -> WireFrame`, `WireFrame::validate(&self) -> Result<(), WireError>`
  - `NetError::Wire(#[from] WireError)`, `NetError::Remote(RemoteError)`
- Consumes: `tensornet_core::{codec, RequestId, validate_messages, validate_model_id}`, `tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt}`.

- [x] **Step 1: Write failing wire tests**: encode/decode roundtrip for Request/Response/Error/StreamChunk; deterministic encoding; wrong version; zero length; oversized length prefix (without large allocation); declared/actual length mismatch; trailing bytes; truncated prefix/body; async duplex `write_frame`/`read_frame` multi-frame + clean EOF `Ok(None)` + partial prefix error; invalid requests (bad model id, empty messages, over-limit content, `max_tokens` 0 / too large, `context_tokens` 0 / too large); oversized output/delta/error; `RemoteError::new` strips control chars, trims, falls back to code label, truncates on char boundary; directly constructed `RemoteError` with control char fails `validate`; wrong-version and invalid body rejected in `encode_frame`.
- [x] **Step 2: Update LocalNetwork tests**: handler failure round-trips as `WireBody::Error` and caller gets `NetError::Remote(RemoteError { code: HandlerFailed, message: "synthetic failure" .. })`; `LocalNetwork::infer` uses framed round-trip for Request, Response, Error. Run `cargo test -p tensornet-net`; confirm failures.
- [x] **Step 3: Implement** `wire.rs`, `RemoteErrorCode::as_str` + `Display`, framed `LocalNetwork::infer` (with `WireBody::Response(Box<InferResponse>)`), net exports.
- [x] **Step 4: Run `cargo test -p tensornet-net`; all pass; clippy clean.**

### Task 5: Node integration (worker, coordinator, local builder)

**Files:**
- Modify: `crates/tensornet-node/src/lib.rs`, `crates/tensornet-node/src/local.rs`

**Interfaces:**
- Produces:
  - `Worker::manifest_body_at(&self, now_unix_ms: u64) -> Result<NodeManifest, ManifestError>` (default TTL)
  - `Worker::signed_manifest_at(&self, now_unix_ms: u64) -> Result<SignedNodeManifest, ManifestError>`
  - `Worker::signed_manifest(&self) -> Result<SignedNodeManifest, NetError>`
  - `local::build_swarm_with_identities(engine: Arc<dyn Engine>, worker_identity: Arc<Identity>, client_identity: Arc<Identity>, device: DeviceProfile, starter_credit: u64, audit_bps: u16) -> Result<LocalSwarm, NodeError>`
  - Coordinator filter helper `verified_manifests_at(Vec<SignedNodeManifest>, now_ms: u64) -> Vec<NodeManifest>` (private, unit-tested)
- Consumes: `SignedNodeManifest`, `Directory` returning signed manifests, `unix_ms_now`, existing `Worker`, `Coordinator`, `build_swarm_with_engine`.

- [x] **Step 1: Write failing tests**: malicious directory returns one valid + one tampered + one expired manifest → `models()` lists only valid model, `chat()` with tampered-only directory returns `ModelNotHosted`; persistent identity builder yields same `worker_id` and same `client_id` when passed the same identities; existing tests updated to `signed_manifest()` and re-signed mutations (wrong-signer test signs manifest with advertised identity; conflicting-digest test re-signs mutated model digest; failing fallback test re-signs lower-memory device).
- [x] **Step 2: Run `cargo test -p tensornet-node`; confirm failures.**
- [x] **Step 3: Implement** worker manifest methods, coordinator verification/filtering in `models()` and `chat()`, local builder refactor + registration with signed manifest; keep `build_local_swarm`/`build_swarm_with_engine` signatures.
- [x] **Step 4: Run `cargo test -p tensornet-node -p tensornet-gateway`; all pass.**

### Task 6: CLI `--identity-key`

**Files:**
- Modify: `crates/tensornet-cli/Cargo.toml`, `crates/tensornet-cli/src/main.rs`

**Interfaces:**
- Produces: `--identity-key <PATH>` on `demo` and `serve`; `CliError::from_identity(IdentityStoreError)`; `build_swarm(model, llama_server, threads, identity_key: Option<PathBuf>, audit_bps)`.
- Consumes: `tensornet_identity::load_or_create`, `build_swarm_with_identities`, existing engine setup.

- [x] **Step 1: Add CLI unit tests** for identity error help mapping and clap debug_assert still valid with new flag.
- [x] **Step 2: Implement** flag plumbing: when provided, load-or-create worker identity; else generate ephemeral; client identity always generated; print worker id (banner already shows it). Map `tensornet_identity` errors with actionable help.
- [x] **Step 3: Run CLI unit tests; automated integration test** (`crates/tensornet-cli/tests/identity_key.rs`, `demo_identity_key_is_stable_and_private`): two mock `demo --identity-key <mktemp -d 0700>/worker.key` runs print identical worker id and leave a 38-byte `0600` key; real model `demo --model ... --identity-key ...` and `serve --identity-key` Ctrl-C cleanup verified manually; key `0644` rejected with helpful error. `/tmp` directly is rejected because it is group/other-writable.
- [x] **Step 4: Clean temp smoke files.**

### Task 7: Documentation, full gates, reviewed commits

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`

- [x] **Step 1: Update docs** per spec §6: identity key file format/flag, signed manifest schema/signature/TTL/skew rules, wire v2 byte layout/limits/error mapping, stream frame semantics, LocalNetwork framed path, new threat rows/residual gaps, roadmap M4-A done / M4-B next, README quick-start identity example and status.
- [x] **Step 2: Run full gates**: fmt check, clippy `-D warnings`, `cargo test --workspace`, rustdoc `-D warnings`, real engine ignored tests with SmolLM2 model, CLI bench/demo smoke.
- [x] **Step 3: Subagent code review before each commit** (see commit boundaries below); fix every finding; re-run affected gates.
- [x] **Step 4: Delivered commits** (actual history; Tasks 3–6 were combined after review):
  1. `456afe8` `feat(core,identity): bounded messages, validated RequestId, file-backed identity store` (Tasks 1–2, llama model-id delegation, identity review hardening)
  2. `3e2274b` `feat(net,node,cli): signed node manifests, wire contract v2, persistent identity flag` (Tasks 3–6, manifest renewal after review)
  3. docs commit `docs: document M4-A identity, manifests, wire contract and threat model` (Task 7 + spec/plan)

## Self-review notes

- Spec coverage: every spec section maps to Tasks 1–7; builder-check resolutions (getrandom seed, LocalNetwork error frames + `NetError::Remote`, validating `RequestId` + control-free `RemoteError`) are included in Tasks 1, 4, 5.
- Type consistency: `SignedNodeManifest`, `WireFrame::new`, `NetError::{InvalidManifest, Wire, Remote}`, `build_swarm_with_identities` names match across tasks.
- Review focus tests are assigned: concurrent key creation (Task 2), bad key files (Task 2), frame length/EOF (Task 4), manifest trust (Task 3 + Task 5), decoded invalid id/control chars (Task 1 + Task 4).
