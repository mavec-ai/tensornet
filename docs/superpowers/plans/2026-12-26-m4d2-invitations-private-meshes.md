# M4-D-2 Invitations, Private Meshes and Mesh-Authority Revocation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add private meshes to TensorNet: authority-signed identity-bound invites, delegation-based admission on every mesh directory/inference connection, mesh-scoped bounded directory caches/gossip with shared in-process cache handles, mesh-authority member/invite revocation with fail-closed runtime enforcement and a bounded revocation floor, copyable operator tokens, CLI workflow, and docs — leaving public M4-D-1 behavior/wire/ALPNs unchanged.

**Architecture:** `tensornet-net::mesh` owns transport-independent signed mesh records (`MeshId`, invites, revocations, delegations, `MeshMember`, views, `MeshDirectoryCache`, canonicalization). `tensornet-iroh::mesh` defines versioned mesh frames (auth + directory) and packing; `IrohNode::start_mesh` / `IrohClient::bind_mesh(_with_cache)` are separate mesh-mode constructors using only mesh ALPNs and sharing an opaque `MeshCacheHandle` in CLI. `tensornet-cli` adds `id`, `mesh init|invite|revoke`, and `serve --mesh-invite/--mesh-revocation`.

**Tech Stack:** Rust 1.96.1, edition 2024, postcard codec, Ed25519, tokio, iroh 1.7.0, clap 4, async-trait, serde, hex, getrandom (workspace). No new external crates; CLI adds `getrandom.workspace = true`.

**Spec:** `docs/superpowers/specs/2026-12-26-m4d2-invitations-private-meshes-design.md`

## Global Constraints

- `#![forbid(unsafe_code)]`; no panics/unwraps on network/config input; no secrets in errors/Debug; sanitize remote errors with `RemoteError`.
- Public M4-D-1 ALPNs/frames/caches/tokens/APIs/tests unchanged. Mesh uses new ALPNs only:
  `ALPN_DIRECTORY_MESH = b"tensornet.directory.mesh.v1"`,
  `ALPN_INFERENCE_MESH = b"tensornet.infer.mesh.v1"`,
  `ALPN_INFERENCE_STREAM_MESH = b"tensornet.infer.stream.mesh.v1"`.
- Constants: `MESH_SCHEMA_V1 = 1`; signing domains `tensornet.mesh.invite.v1`, `tensornet.mesh.revocation.v1`, `tensornet.mesh.delegate.v1`; `MAX_MESH_MEMBERS = 64`, `MAX_MESH_REVOCATIONS = 64`, `MAX_MESH_REVOCATION_TOMBSTONES = 64`, `MAX_MESH_INVITE_TTL_MS = 30 * 24 * 60 * 60 * 1000`, `MAX_MESH_CLOCK_SKEW_MS = MAX_MANIFEST_CLOCK_SKEW_MS` (5 min), `MAX_MESH_AUTH_FRAME_BYTES = 8 * 1024`, mesh directory frame cap `256 * 1024`, mesh token caps 4 KiB, invite nonce 16 bytes, signature/proof 64 bytes.
- Frozen schema-1 order: `MeshRevocationSubject::{Member(NodeId), Invite([u8; 16])}`; record field order exactly as spec. Invite/revocation/delegation signing uses `domain || codec::encode(body)`; delegation message is `domain || codec::encode(&invite) || delegate.as_bytes()`.
- Mesh admission: directory/inference require verified delegation tied to `connection.remote_id()`; unauthorized requests never mutate cache, acquire limiter, or call service; mesh limiter key is invitee `NodeId`; mesh client requires own invite valid + not revoked and target active member; no public fallback in mesh mode.
- Cache rules: pin self first-wins (member slot + own invite nonce + own revocation subjects); pinned node only accepts pinned invite nonce (`PinnedInviteMismatch`); remote member/revocation cap 64; remote revocation tombstones cap 64; `merge_view` rejects wrong mesh whole-view, skips any per-record rejection, returns `MeshMergeOutcome.revoked_subjects` for all valid offered revocations; same-merge anti-resurrection; sorted by `NodeId`/subject.
- CLI preflight before bind/engine: reject public `--revocation` + mesh; require manual existing `--identity-key` help (clap requires only `--p2p` for `--mesh-invite`); decode/verify tokens before using key; mesh mode never creates keys; reject own revoked member/invite; `--mesh-revocation` requires `--mesh-invite`.
- Gates/reviews: every commit preceded by subagent review; before commits run `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; env-gated real tests; public + mesh CLI smoke; honest residuals in `docs/threat-model.md` and `docs/roadmap.md`.

## Review Focus

1. Revocation-floor edge: full 64 stored + 64 tombstones, new valid revocation still removes member, per-merge outcome denies caller/self even beyond floor; next merge rejection while tombstoned; wrong-mesh/tampered revocation never revokes.
2. Admission/trust edge: delegation proof bound to delegate == QUIC remote id, invitee signer, mesh match, expiry/skew boundary, tampered invite/proof, pinned invite mismatch rejection, caller/own membership rechecks after offer merge, malformed/oversized auth/request/directory frames.
3. Cross-mesh/public isolation: two mesh ids with same/different authorities and public client/server; no record/token/cache leakage, no fallback, public M4-D-1 tests unchanged.
4. Shared-cache/runtime fail-closed: server/client sharing `MeshCacheHandle`; revocation observed by one applies immediately; invite expiry at exact boundary; server rejects inference after own revocation even with full caches; client refuses inactive targets; old invite revoked while new invite re-admits node.
5. CLI/operator safety: invalid/missing tokens/keys do not create keys or bind sockets; invitee mismatch/own revoked/public-mix help; authority key read-only for invite/revoke; old invite stays valid until expiry/revocation hint; four-node mesh smoke + public node isolation.

---

### Task 1: `tensornet-net` mesh types, cache, views, canonicalization

**Files:**
- Create: `crates/tensornet-net/src/mesh.rs`
- Modify: `crates/tensornet-net/src/lib.rs` (`pub mod mesh;` root re-exports; `NetError::InvalidMesh(#[from] MeshError)`)

**Interfaces (produce, re-export at crate root):**
- `pub struct MeshId([u8; 32]);` `new`, `from_authority(&Identity) -> Self`, `authority_node_id() -> NodeId`, `as_bytes()`, `Display` hex, serde/Ord/Hash.
- `pub struct MeshInvite { pub schema: u16, pub mesh_id: MeshId, pub invitee: NodeId, pub issued_unix_ms: u64, pub expires_unix_ms: u64, pub nonce: [u8; 16] }` + `validate() -> Result<(), MeshError>`.
- `pub struct SignedMeshInvite { pub invite: MeshInvite, pub signature: Vec<u8> }` + `sign(&Identity, MeshInvite) -> Result<Self, MeshError>`, `verify_signature() -> Result<(), MeshError>`, `verify_at(u64) -> Result<(), MeshError>`, accessors `mesh_id()`, `invitee()`, `nonce()`, `expires_unix_ms()`.
- `pub enum MeshRevocationSubject { Member(NodeId), Invite([u8; 16]) }` (derive Ord in that order); `pub struct MeshRevocation { schema, mesh_id, subject, issued_unix_ms, reason: RevocationReason }` + `validate()`; `pub struct SignedMeshRevocation { revocation, signature }` + `sign(&Identity, MeshRevocation)`, `verify_signature()`, `verify_at(u64)`, `mesh_id()`.
- `pub struct MeshDelegation { invite: SignedMeshInvite, delegate: NodeId, proof: Vec<u8> }` + `sign(invitee: &Identity, invite: SignedMeshInvite, delegate: NodeId) -> Result<Self, MeshError>`, `verify_at(u64) -> Result<(), MeshError>`, `validate_structure() -> Result<(), MeshError>`.
- `pub struct MeshMember { invite: SignedMeshInvite, manifest: SignedNodeManifest }` + `verify_at(MeshId, u64) -> Result<(), MeshError>`, `validate_structure(MeshId) -> Result<(), MeshError>`, `node_id()`, `invite_nonce()`.
- `pub struct MeshDirectoryView { mesh_id: MeshId, members: Vec<MeshMember>, revocations: Vec<SignedMeshRevocation> }` + `validate_structure()`, `verified_members_at(u64) -> Vec<MeshMember>`, `verified_manifests_at(u64) -> Vec<NodeManifest>`.
- `pub fn canonicalize_mesh_revocations(Vec<SignedMeshRevocation>, MeshId, u64) -> Result<Vec<SignedMeshRevocation>, MeshError>`.
- `pub struct MeshMergeOutcome { revoked_subjects: BTreeSet<MeshRevocationSubject> }` + `revokes_member(NodeId, [u8; 16]) -> bool`, `revoked_subjects()`.
- `pub struct MeshDirectoryCache` with `new(MeshId)`, `mesh_id()`, `pin_self(NodeId, [u8; 16])`, `observe_member(MeshMember, u64) -> Result<ObserveOutcome, MeshError>`, `observe_revocation(SignedMeshRevocation, u64) -> Result<ObserveOutcome, MeshError>`, `merge_view(MeshDirectoryView, u64) -> Result<MeshMergeOutcome, MeshError>`, `members_at(u64)`, `manifests_at(u64)`, `pinned_member_active(u64) -> bool`, `revocations()`, `directory_view_at(u64)`, `is_revoked(NodeId, [u8; 16]) -> bool`, `is_active_member(NodeId, u64) -> bool`, `member_count()`, `revocation_count()`, `tombstone_count()`.
- `pub enum MeshError` variants as spec (Schema, AuthorityMismatch, MeshIdMismatch, InviteeMismatch, InvalidValidity, InvalidNonce, PinnedInviteMismatch, NotYetValid{now,issued}, Expired{now,expires}, InvalidSignatureLength, InvalidSignature, Manifest(#[from] ManifestError), Encode).

- [x] **Step 1: Write inline tests** in `mesh.rs`:
  - invite sign/verify deterministic, accessors, TTL/zero-issued/expiry boundary (`now == expires` valid, `now > expires` Expired), future-skew boundary (issued `now+5min` valid, +1ms rejected), nonce zero rejected, TTL max boundary+1 rejected, bad schema/tampered fields/foreign authority/wrong mesh sign rejected, codec roundtrip.
  - revocation sign/verify/tamper/foreign/mesh mismatch/future boundary, `Invite` zero nonce rejected, canonical `MeshRevocationSubject` ordering/serde roundtrip, canonicalize helper duplicates/losers accepted, >64 distinct/invalid/wrong-mesh/future errors, deterministic sorted output.
  - delegation sign requires invitee identity + authority signature valid; verify at expiry; tampered invite/proof/delegate fails; wrong signer/invite signature fails.
  - member/view validation: wrong mesh, invitee mismatch, tampered/expired/future invite/manifest, wrong sig lengths rejected; `verified_members_at` ignores invalid/wrong-mesh/revoked records and drops member when either member node or invite nonce revoked.
  - cache members: accept/update/stale/unchanged, equal-issue tie both orders including invite tie-break, expiry/capacity prunes expired remote and rejects new remote, pinned own slot survives expired pruning/hostile 64 crowd-out, pin first-wins, pinned node different invite nonce -> `PinnedInviteMismatch`, pinned_member_active only with pinned nonce + valid manifest/invite.
  - cache revocations: canonical both orders, Member removes node, Invite removes matching nonce member, capacity -> `CapacityReached` + affected member removed + tombstone inserted; next merge cannot re-add tombstoned member; tombstone floor full (pre-load 64 stored + 64 tombstones) merge outcome still revokes offered caller member and skips same-merge member; pinned self Member/Invite revocations bypass full cache+floor; `tombstone_count`/`revocation_count` bounds; old Invite revocation + new invite member re-admitted while Member revocation blocks.
  - `merge_view`: wrong mesh -> `MeshIdMismatch` no mutation; revocations before members; invalid per-record skipped incl pinned mismatch; outcome contains valid capacity-rejected subjects; members sorted; `is_active_member`/views expire correctly.
- [x] **Step 2: Implement** module, errors, re-exports, `NetError::InvalidMesh`.
- [x] **Step 3: Verify** `cargo test -p tensornet-net`, `cargo clippy -p tensornet-net --all-targets -- -D warnings`, `cargo fmt --all -- --check`; review; commit group `net`.

### Task 2: `tensornet-iroh` mesh wire protocol, tokens, error, re-exports

**Files:**
- Create: `crates/tensornet-iroh/src/mesh.rs`
- Modify: `crates/tensornet-iroh/src/directory.rs` (make framing helpers `pub(crate)` and parameterize max frame size; public v1/v2 behavior/signatures unchanged), `src/ticket.rs`, `src/error.rs`, `src/lib.rs`, `Cargo.toml` if needed (no new deps).

**Interfaces:**
- `pub mod mesh`: constants `MESH_PROTOCOL_VERSION = 1`, `MAX_MESH_AUTH_FRAME_BYTES = 8 * 1024`, `MAX_MESH_DIRECTORY_FRAME_BYTES = 256 * 1024`, `MAX_MESH_MEMBERS_PER_SYNC = 64`, `MAX_MESH_REVOCATIONS_PER_SYNC = 64`; `MeshAuth { delegation: MeshDelegation }`, `MeshSyncRequest { delegation: MeshDelegation, offers: MeshDirectoryView }`, `MeshDirectoryMessage::{SyncRequest(MeshSyncRequest), SyncResponse(MeshDirectoryView), Error(RemoteError)}` with `validate() -> Result<(), WireError>`; frame codecs `encode/decode/read/write_mesh_auth_frame` and `encode/decode/read/write_mesh_directory_frame`; `pack_mesh_view(MeshDirectoryView, Option<NodeId>, impl FnMut(&MeshDirectoryView) -> Result<(), WireError>) -> Result<MeshDirectoryView, WireError>`.
- `ticket.rs`: `MESH_INVITE_TOKEN_PREFIX = "tensornet-mesh-invite-v1:"`, `MESH_REVOKE_TOKEN_PREFIX = "tensornet-mesh-revoke-v1:"`, `MAX_MESH_INVITE_TOKEN_BYTES = 4096`, `MAX_MESH_REVOKE_TOKEN_BYTES = 4096`; `encode/decode_mesh_invite_token`, `encode/decode_mesh_revocation_token` (map malformed/oversize to `IrohError::Mesh`).
- `IrohError::Mesh(String)`; root re-exports ALPNs, token constants/functions, `pub mod mesh` (server/client configs/handle added in Task 3).

- [x] **Step 1: Write unit tests** in `mesh.rs` / `ticket.rs`:
  - auth frame roundtrip + hostile version/length/truncation/oversize >8 KiB/proof 63 bytes/invite sig 63 bytes.
  - directory frame roundtrip, wrong version, >256 KiB, >64 members/revocations, per-record wrong mesh id, invitee != manifest node, manifest invalid, revocation wrong mesh, SyncRequest delegation invite mesh != offers mesh rejected, Error sanitization rules, async read EOF/hostile length/partial frames.
  - packing: required member first, duplicate node-id semantics, revocations prioritized, frame budget trimming, cap trimming (65 inputs -> 64 wire), oversized required error, empty view fits, deterministic output.
  - token roundtrip/tamper structural decode: wrong prefix/hex/odd/oversize/trailing, sig len 63, schema bad, whitespace trim; encode rejects invalid structure/oversize; `verify_at` separately proves signature/time.
- [x] **Step 2: Implement** `mesh.rs`, generic framing refactor, ticket tokens, error variant, lib exports/ALPN constants.
- [x] **Step 3: Verify** existing iroh lib tests + new tests pass, clippy/fmt clean; review; commit group `iroh-wire`.

### Task 3: `tensornet-iroh` mesh runtime (`IrohNode::start_mesh`, `IrohClient::bind_mesh(_with_cache)`, shared handle)

**Files:**
- Modify: `crates/tensornet-iroh/src/endpoint.rs` (`bind_endpoint_with_alpns`; public `bind_endpoint` unchanged), `src/server.rs`, `src/client.rs`, `src/lib.rs` (re-export configs/handle)
- Create: `crates/tensornet-iroh/tests/mesh.rs` (localhost QUIC offline tests; existing `tests/transport.rs` and `tests/real_llama.rs` remain passing; optionally extend `real_llama.rs` with ignored mesh test)

**Interfaces:**
- `pub struct MeshServerConfig { pub invite: SignedMeshInvite, pub initial_revocations: Vec<SignedMeshRevocation> }`
- `pub struct MeshClientConfig { pub delegation: MeshDelegation, pub initial_revocations: Vec<SignedMeshRevocation> }`
- `#[derive(Clone)] pub struct MeshCacheHandle` (opaque `Arc<Mutex<MeshDirectoryCache>>`; Debug redacted).
- `IrohNode::start_mesh(secret_key, config, service, manifests, mesh: MeshServerConfig) -> Result<Self, IrohError>`
- `IrohNode::mesh_cache_handle(&self) -> Option<MeshCacheHandle>`
- `IrohClient::bind_mesh(secret_key, config, bootstraps, mesh: MeshClientConfig) -> Result<Self, IrohError>`
- `IrohClient::bind_mesh_with_cache(secret_key, config, bootstraps, mesh: MeshClientConfig, cache: MeshCacheHandle) -> Result<Self, IrohError>`
- `IrohClient::add_mesh_revocation(&self, SignedMeshRevocation) -> Result<(), IrohError>`
- `NodeState` adds `mesh: Option<Arc<MeshNodeState>>`; existing public methods unchanged; `IrohClient` adds `mesh: Option<MeshClientState>`.
- Mesh startup helpers validate invite/identity/delegation/revocations with `canonicalize_mesh_revocations`, pin self before observing, reject own revoked; server source manifest refresh filters own-node manifests; directory handler order per spec (wrong kind -> own membership -> offers mesh mismatch InvalidRequest "mesh id mismatch" -> caller admission -> merge outcome/cache caller+own recheck -> refresh own -> pinned_member_active -> pack required own -> SyncResponse); inference handlers read MeshAuth + bounded request then deny with request id (read failures close like public), limiter keyed by invitee in mesh mode; client mesh directory query uses only `ALPN_DIRECTORY_MESH`, requires bootstrap active member, merges view, checks own membership, returns active manifests with empty public revocations; client mesh infer checks own membership + target active before dialing, sends auth then wire request.

- [x] **Step 1: Write `tests/mesh.rs`** covering:
  - mesh directory sync returns own member; delegated ephemeral client endpoint admitted (invitee != delegate); transitive gossip (client bootstraps A+B warms caches, fresh client on A sees B).
  - non-stream + stream inference through `Coordinator` over mesh (mock worker) settles verified credits; request through delegated client to worker node id (self-like setup).
  - shared cache: node A's `mesh_cache_handle` passed to client A; client C offers valid revocation of A member to A server -> A's shared client immediately fails closed (directory/infer errors) and A server rejects inference/directory; `add_mesh_revocation` own revocation shared fail-closed; standalone unshared client semantics maybe.
  - admission denials: wrong mesh invite (structurally valid foreign mesh request -> raw server returns InvalidRequest "mesh id mismatch" or client fails), expired/tampered invite/delegation, delegate != remote id, revoked caller, unauthorized caller offers valid records -> rejected and server cache unchanged (raw v2 frame / follow-up query proves no member), caller offers own revocation -> denied and server cache records revocation, pinned own revocation survives full remote revocation cache + tombstone floor (fill 64 revocations + 64 tombstones via raw offers, offer own Member revocation; server fails closed), expired invite runtime fail-closed (short TTL via direct signed invite with small expires), full 64 hostile members don't evict own pinned member, server refresh keeps own member.
  - public/mesh ALPN isolation: public client against mesh server fails/no models; mesh client against public server fails; raw public ALPN connect to mesh fails; mesh ALPN connect to public fails.
  - cross-mesh: A/B different mesh ids; records/revocations from B rejected in A; foreign invite/token rejected at startup; cache merge mismatch protocol error; no leakage.
  - client validation/caps: invalid/future/wrong-mesh/>64 initial revocations startup errors, own revoked startup error, delegation delegate mismatch startup error, cache handle mismatch mesh/pin error, public `add_mesh_revocation` returns Mesh error.
  - raw hostile server: missing own member, mesh mismatch, wrong kind, remote error, invalid offered records ignored, oversized/bad frames; `pack_mesh_view` integration.
  - existing public tests in `tests/transport.rs` all pass unchanged; optionally env-gated `real_llama` mesh inference test.
- [x] **Step 2: Implement** endpoint, server, client runtime; keep public paths behavior identical.
- [x] **Step 3: Verify** `cargo test -p tensornet-iroh`, clippy/fmt clean; review; commit group `iroh-runtime`.

### Task 4: `tensornet-cli` `id`, `mesh` commands, `serve --mesh-invite/--mesh-revocation`

**Files:**
- Modify: `crates/tensornet-cli/Cargo.toml` (+ `getrandom.workspace = true`), `Cargo.lock`, `crates/tensornet-cli/src/main.rs`
- Create: `crates/tensornet-cli/tests/mesh.rs` (integration)

**Interfaces:**
- Commands: `Id { identity_key: PathBuf }`; nested `Mesh { command: MeshCommand }` with `Init { mesh_key: PathBuf }`, `Invite { mesh_key: PathBuf, invitee: String, ttl_hours: u64 (default 24) }`, `Revoke { mesh_key: PathBuf, member: Option<String>, invite_id: Option<String>, reason: RevokeReasonArg (default retired) }`.
- `ServeArgs`/Serve clap args: `mesh_invite: Option<String>` (`--mesh-invite`, requires `p2p`), `mesh_revocations: Vec<String>` (`--mesh-revocation`, requires `mesh_invite`).
- Helper functions: `parse_node_id_hex`, `parse_invite_id_hex`, `canonicalize_mesh_revocations_cli`, `preflight_mesh_serve(...) -> Result<MeshServePreflight, CliError>` (rejects public revocation mix, missing identity_key with dedicated help, decodes/verifies invite and mesh revocations at now, same mesh, cap 64 distinct, own revoked; then load existing worker key and check invitee match with help; no side effects on invalid input).
- `CliError::from_iroh` adds `IrohError::Mesh` arm with actionable mesh help.

- [x] **Step 1: Write unit/parse tests** in main.rs (`id` parse, mesh subcommand parse/defaults/requirements, node-id/invite-id parsing boundaries, mesh revocation canonicalization, output helpers) and integration `tests/mesh.rs`:
  - `mesh init` creates 0600 authority key, prints mesh id == authority node id, idempotent; `mesh invite` existing key only, missing key error not created, decodes token/verifies, invitee/ttl/expiry/nonce non-zero, old-invite hint; `mesh revoke --member` and `--invite-id` tokens decode/verify subject/reason/mesh; `id` creates/loads stable key and prints full 64-hex node id.
  - `serve --mesh-invite` preflight failures (no listener bind/engine/key creation): public `--revocation` mix; missing `--identity-key`; invitee mismatch; expired/not-yet-valid/tampered token; own member/invite revocation token; clap `--mesh-revocation` requires `--mesh-invite`.
- [x] **Step 2: Implement** CLI commands, preflight order per spec, mesh serve start/shared client delegation/banner/shutdown, error help, Cargo dep/lock.
- [x] **Step 3: Verify** `cargo test -p tensornet-cli --locked`, clippy/fmt clean; review; commit group `cli`.

### Task 5: Docs, full gates, real tests, public + mesh CLI smoke, final commits/push

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`, spec status, this plan (checkboxes + Delivered record).

**Deliverables:**
- Docs: mesh record schemas/domains/token formats, frozen layout/earliest canonical reason, invite TTL/identity-bound capability/old invites valid until expiry/revocation, delegation model/why, mesh ALPNs/frames/caps, admission flow server/client/shared cache handle, revocation floor exact bounds + propagation limits, CLI commands/flags/validation order, threat mitigations (numbered after 56) + residuals (single mesh, identity-bound reusable invite/delegation, authority single root, in-memory/tombstone bounds, propagation isolation, separate standalone caches, limiter/compromise, no anonymity, no multi-mesh/public+mesh), roadmap M4-D-2 done + M4-E next, README status/table/quickstart/evidence.
- [x] **Step 1: Update docs**; review docs before commit.
- [x] **Step 2: Full gates**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; env-gated real tests (`tensornet-llama` 5 + `tensornet-iroh` real_llama incl mesh if added); public M4-D-1 CLI smoke regression; mesh multi-process CLI smoke (authority init/invites, A real SmolLM2 + B/C mock mesh nodes with B/C gateway inference routed over mesh to A, C seeds A authority revocation so A fails closed and B/C drop A, public node P bootstrapped to A sees nothing from mesh, clean exit 0/no leftover processes).
- [x] **Step 3: Review/commit/push**: subagent review per commit group (net, iroh-wire, iroh-runtime, cli, docs), fix all findings and re-request confirmation; commit coherently; push to `mave-ai/tensornet` `main`; verify `git status` clean; fill Delivered record with commit hashes, exact test counts, smoke evidence, review findings/resolutions.

## Delivered record

- Delivered: 2026-12-26. Code commits: net `edb0371`, iroh `44615db` (includes minimal CLI
  `IrohError::Mesh` help arm so the workspace compiles at that commit), cli `9322567`; docs
  commit contains this plan/spec + README/architecture/protocol/threat-model/roadmap.
- Review: subagent review before every commit with confirmation after fixes.
  - net: No High/Medium findings. Fixed Low items: `pin_self` reconciles a pre-existing
    cached member with a different invite nonce; `SignedMeshInvite::verify_at` verifies the
    authority signature before skew/expiry checks; added equal-issue revocation tie-break
    (cache + canonicalize both orders), exact skew boundary, Invite-subject tombstone
    blocking re-add, tombstone exclusion from view, over-cap/wrong-mesh view validation
    tests.
  - iroh: No High/Medium security/protocol defects. Fixed: flaky 200ms invite-expiry test ->
    2500ms TTL with dynamic sleep; `start_mesh` validates mesh config/invite/revocations/cache/
    own member and loads manifests before binding endpoint/network side effects;
    `pack_mesh_view` per-record encoded-size + 64/64 cap pre-check before exact encoder
    `fits`; atomic shared-cache own-membership recheck+snapshot on client and server (proper
    HandlerFailed vs Internal classification); removed ineffective raw hostile response case;
    added wrong-kind/malformed auth+request closure test, invite rotation over QUIC,
    streaming per-invitee limiter sharing, startup invite-nonce self-revocation/>64 cases,
    cross-authority cache mismatch, `add_mesh_revocation` wrong-mesh/capacity tests.
  - cli: Fixed own-revoked preflight branching (Member -> permanent revoke help for new
    worker identity; Invite -> revoked invite id help for new invite); all-zero invite id
    rejected with invite-id help; fmt/diff warning fixes; expanded preflight tests
    (not-yet-valid, tampered 64-byte signature, invalid token with missing key not created,
    malformed/future revocation, >64 distinct cap, pre-bound port proving preflight-before-
    bind, duplicate-subject canonicalization, TTL 1/720, positive serve startup/banner/
    SIGINT exit 0); confirmation No findings.
- Final gates: `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets
  -- -D warnings` clean; `cargo test --workspace --locked` **315 passed + 7 ignored**;
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` clean; env-gated real tests
  5/5 llama + 2/2 iroh `real_llama` (public + mesh) passed; public M4-D-1 CLI four-node
  smoke re-run clean; private-mesh CLI four-node smoke passed (A real SmolLM2 mesh node,
  B mock delegated gateway returned verified Paris answer over mesh, C seeded A authority
  revocation -> A gateway HTTP 502 fail-closed and B/C dropped A, public P saw only
  `mock-tiny`, all exit 0, no leftover llama-server).
- Residuals documented in `docs/threat-model.md` and `docs/roadmap.md`: single mesh per
  process; identity-bound reusable invites/delegation, old invite nonce remains valid until
  expiry/explicit revoke; single authority root (no rotation/threshold/transparency);
  in-memory state/tombstones bounded local-only (64 stored + 64 tombstone remote subjects,
  beyond bound forgotten after merge); revocation only affects nodes receiving it; standalone
  separate caches unless using shared handle; inference admission not manifest expiry and
  mid-stream revocation not aborted; per-invitee limiter residual under compromised invitee;
  no anonymity; no multi-mesh/public+mesh simultaneously; M4-E next (rate limits, pooling,
  concurrency caps, persistence M6).
