# M4-D-1 Directory Freshness, Revocation and Bounded Gossip — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Make TensorNet's directory layer freshness-aware, revocation-capable, and transitively gossiped without breaking M4-B/M4-C peers: signed self-revocations under a dedicated domain, a bounded in-memory `DirectoryCache` with anti-rollback and deterministic merge, directory protocol v2 snapshot sync over a new ALPN with v1 fallback, fail-closed enforcement in coordinator/transports/servers, and CLI `revoke` + `--revocation`.

**Architecture:** `tensornet-net` owns transport-independent `Revocation`/`SignedRevocation`, `DirectoryView`, and bounded `DirectoryCache` (freshness/revocation rules); `Directory` gains a default `directory_view()`; `LocalNetwork` swaps manifest storage for revocation-aware views. `tensornet-iroh` adds `DirectoryMessageV2::{SyncRequest,SyncResponse,Error}` over `tensornet.directory.v2` (same 256 KiB framing, 64/64 caps, shared frame-budget packing), rebuilds server `NodeState` around a `Mutex<DirectoryCache>` (v2 gossip sync, v1 compatibility handler, own-revocation fail-closed), and extends `IrohClient` with a query-crossing cache, v2 sync + v1 fallback, `add_revocation`, and revoked-target refusal; `ticket` gains `tensornet-revoke-v1:` tokens. `Coordinator` filters revoked manifests via `DirectoryView::verified_manifests_at`. CLI adds `tensornet revoke` and `serve --p2p --revocation <token>`.

**Tech Stack:** Rust 1.96.1, edition 2024, postcard codec, Ed25519, tokio sync/async, iroh 1.7.0, async-trait, serde, hex, clap. No new external crates.

**Spec:** `docs/superpowers/specs/2026-12-26-m4d1-directory-freshness-revocation-gossip-design.md`

## Global Constraints

- `#![forbid(unsafe_code)]`; no panics/unwraps on network/config input; no secrets; no new external crates (CLI adds workspace path dep `tensornet-net`).
- `NodeManifest` schema 1, `MANIFEST_SIGNING_DOMAIN`, inference wire v2, gateway SSE, receipt schema, directory v1 frames unchanged.
- Caps/constants: `MAX_DIRECTORY_MANIFESTS = 64`, `MAX_DIRECTORY_REVOCATIONS = 64`, `MAX_MANIFESTS_PER_RESPONSE = 64`, `MAX_REVOCATIONS_PER_SYNC = 64`, `MAX_DIRECTORY_FRAME_BYTES = 256 KiB`, `MAX_REVOCATION_TOKEN_BYTES = 4096`, revocation skew = `MAX_MANIFEST_CLOCK_SKEW_MS` (5 min), delta channel etc unchanged.
- Revocation: only self-signed (`signer == node_id`), domain `tensornet.revocation.v1`, schema 1, `issued_unix_ms > 0`, future-dated rejected, permanent in cache.
- Freshness: cache accepts newer `issued_unix_ms`; rejects older (`Stale`); identical → `Unchanged`; equal-issue different signature → keep lexicographically smaller signature (order-independent `Updated`/`Stale`); revoked nodes never cached; full manifest cache prunes expired entries first then `CapacityReached`; full revocation cache rejects new subject (`CapacityReached`) but valid revocation still removes cached manifest and blocks same-merge manifest re-add; operators get an error from `add_revocation`/startup when capacity/invalid.
- Ordering: cache snapshots sorted by `NodeId` ascending; packing places required own manifest/revocation first, then remaining revocations, then remaining manifests, skipping anything that would exceed the 256 KiB frame.
- Compatibility: endpoints advertise v1 + v2 directory ALPNs; new client tries v2, falls back to v1 only if v2 connect fails; v1 own-manifest requirement preserved; new server serves v1; v2 response must include responder's own valid manifest or own valid revocation.
- Fail-closed: coordinator excludes revoked nodes; `LocalNetwork`/`IrohClient` reject revoked targets; running `IrohNode` rejects inference and stops serving own manifest once it observes its own revocation; startup rejects own-identity revocation in initial list.
- Gates before commit + subagent review before every commit: fmt check, clippy workspace `-D warnings`, workspace tests, rustdoc `-D warnings`, env-gated real tests, CLI smoke.

## Review Focus

1. Revocation authenticity/state: invalid/tampered/future/foreign revocations never revoke; self-only signature rule; canonical dedupe; revocation removes cached manifest and prevents same-merge/later resurrection (except documented bounded-cache residual); startup/CLI errors when capacity/invalid/self-revoked.
2. Freshness/anti-rollback: older manifest never replaces newer across queries; equal-issue conflict deterministic both orders; expiry/capacity bounds; ordering deterministic; view verification filters invalid revocations/manifests.
3. Gossip protocol safety: v2 frame codec validates length/version/counts/signature lengths before allocation; packing under 256 KiB always produces valid frame and includes required own record; single req/resp no recursion; server merges offers revocations-before-manifests with per-record verification; client merges responses revocations-before-manifests; no unbounded memory/loops.
4. Compatibility/fallback: existing raw v1 directory tests pass via fallback with acceptable latency; new server v1 handler serves bounded cached manifests and requires own; v1 client cannot inject revocations; old peers ignore new ALPN; no silent v2 downgrade on protocol errors.
5. Fail-closed/CLI: coordinator `models`/`prepare_chat` excludes revoked; LocalNetwork/IrohClient reject revoked; IrohNode rejects inference after own revocation; CLI revoke token valid/copyable + error help; `--revocation` requires `--p2p`; token decoded/verified before binding; server/client both seeded.

---

### Task 1: `tensornet-net` revocation, directory cache/view, Directory/LocalNetwork

**Files:**
- Create: `crates/tensornet-net/src/revocation.rs`, `crates/tensornet-net/src/directory.rs`
- Modify: `crates/tensornet-net/src/lib.rs`
- Tests: inline in new modules + `lib.rs` tests

**Interfaces:**
- `revocation`: `REVOCATION_SCHEMA_V1`, `REVOCATION_SIGNING_DOMAIN`, `MAX_REVOCATION_CLOCK_SKEW_MS`, `RevocationReason { Retired, Compromised, Superseded }`, `Revocation { schema, node_id, issued_unix_ms, reason }` + `validate()`, `SignedRevocation { revocation, signature }` + `sign(identity, revocation)`/`verify_at(now)`, `RevocationError`.
- `directory`: `MAX_DIRECTORY_MANIFESTS = 64`, `MAX_DIRECTORY_REVOCATIONS = 64`, `DirectoryView { manifests, revocations }` + `verified_manifests_at(now)`, `ObserveOutcome { Accepted, Updated, Unchanged, Stale, Revoked, CapacityReached }`, `DirectoryCache` (`new`, `observe_manifest`, `observe_revocation`, `merge_records`, `manifests_at`, `revocations`, `directory_view_at`, `is_revoked`, counts).
- `lib.rs`: re-exports; `NetError::InvalidRevocation(#[from] RevocationError)`; `Directory::directory_view()` default; `LocalNetwork { nodes, revocations }` with `revoke`, `revocations`, revoked filtering in `Directory::manifests`/`directory_view`, infer/infer_stream revoked rejection (`NetError::Handler("node identity is revoked")`).

- [x] **Step 1: Write failing tests**:
  - revocation sign/verify/tamper fields/foreign signer/truncated/3-byte sig, schema/zero issued, future skew boundary, codec roundtrip, mismatched identity sign.
  - cache: newer updates, older stale, identical unchanged, equal-issue conflicting signature both insertion orders converge to smaller signature, expired prune/capacity, capacity rejects new node, observe revoked returns Revoked, revocation removes manifest, invalid/future revocation doesn't remove, canonical revocation selection order-independent, full revocation cache returns CapacityReached and keeps existing + valid-but-unstored revocation blocks same-merge manifest re-add, `merge_records` revocations-before-manifests, `verified_manifests_at` filters invalid/revoked (including malformed manifest).
  - LocalNetwork: revoke rejects invalid, `Directory::manifests`/`directory_view` exclude revoked and include revocation, re-register etc; direct infer/infer_stream to revoked returns Handler revoked; existing tests unchanged.
- [x] **Step 2: Implement** modules + re-exports + LocalNetwork changes.
- [x] **Step 3: `cargo test -p tensornet-net`; clippy/fmt clean.**

### Task 2: `tensornet-iroh` directory v2 codec, packing, token, ALPN, error

**Files:**
- Modify: `crates/tensornet-iroh/src/directory.rs`, `src/ticket.rs`, `src/error.rs`, `src/lib.rs`, `src/endpoint.rs`
- Tests: inline in directory.rs, ticket.rs, endpoint.rs

**Interfaces:**
- directory.rs: `DIRECTORY_V2_VERSION = 2`, `MAX_REVOCATIONS_PER_SYNC = 64`, `DirectoryMessageV2 { SyncRequest(DirectoryView), SyncResponse(DirectoryView), Error(RemoteError) }` + `validate()`, `encode_directory_v2_frame`, `decode_directory_v2_frame`, `read_directory_v2_frame`, `write_directory_v2_frame`; shared internal framing helper reused by v1/v2; `pack_directory_view(view, required: Option<NodeId>, fits: impl FnMut(&DirectoryView) -> Result<(), WireError>) -> Result<DirectoryView, WireError>`; keep v1 public API unchanged.
- ticket.rs: `REVOCATION_TOKEN_PREFIX`, `MAX_REVOCATION_TOKEN_BYTES`, `encode_revocation_token`, `decode_revocation_token` (re-exported).
- error.rs: `IrohError::Revocation(String)`.
- lib.rs/endpoint.rs: `ALPN_DIRECTORY_V2 = b"tensornet.directory.v2"`; endpoint ALPN list includes v1, v2, infer, infer stream; re-exports.

- [x] **Step 1: Tests**: v1 tests still pass; v2 roundtrip deterministic, version mismatch v1↔v2 rejected, hostile lengths/truncation/trailing/oversize frame, >64 manifests/revocations rejected, 63-byte revocation sig / bad schema rejected, wrong message kinds accepted structurally; packing tests (fits all, drops optional items to fit, required item always kept and oversized required errors, revocations prioritized, deterministic order); token roundtrip/malformed/oversize/trailing/bad signature length/schema; endpoint ALPN list includes v2 (existing offline tests).
- [x] **Step 2: Implement.**
- [x] **Step 3: `cargo test -p tensornet-iroh --lib`; clippy/fmt clean.**

### Task 3: `tensornet-iroh` server/client gossip, cache, fallback, revocation enforcement

**Files:**
- Modify: `crates/tensornet-iroh/src/server.rs`, `src/client.rs`
- Tests: `crates/tensornet-iroh/tests/transport.rs` (+ helpers)

**Interfaces:**
- server: `NodeState.directory: Mutex<DirectoryCache>`, `IrohNode::start_with_revocations(secret_key, config, service, manifests, revocations)`, `start` delegates empty; startup validation error mapping; `DirectoryV2Handler` on `ALPN_DIRECTORY_V2`; v2 sync handler (offer merge → refresh own manifests → pack response with required own manifest/revocation); v1 handler cache-backed bounded response + own-revocation error; inference revoked rejection; source refresh helper.
- client: `directory: Mutex<DirectoryCache>`, `add_revocation`, `sync_v2_from` with packed offers + response own record requirement + cache merge revocations-then-manifests, `sync_v1_from` fallback merged into cache, `Directory::directory_view`/`manifests`, revoked target refusal in infer/infer_stream, straggler/timeout preserved.

- [x] **Step 1: Tests**:
  - existing transport tests pass (raw v1 fallback timing); explicit new-node v1 compatibility test.
  - v2 sync end-to-end + revocations returned; transitive gossip (client1 bootstraps A+B and repopulates A cache, client2 bootstraps only A sees B manifest); anti-rollback across queries via raw v2 server newer→older returns newer; raw v2 errors (missing own record, wrong kind, Error remote, invalid revocation ignored, valid extra revocation applied); v1 fallback keeps old behavior.
  - revocation: running node A receives own valid revocation via client offer → A v2 directory serves its own revocation with no own manifest (other cached non-revoked manifests may still be relayed), A v1 directory errors, A inference returns HandlerFailed revoked; client config `add_revocation` filters target and refuses transport (`node identity is revoked`); invalid/future token rejected; startup rejects initial own revocation/invalid/future/>64; capacity via add_revocation errors; tampered revocation doesn't revoke.
  - coordinator over iroh excludes revoked node (maybe in node tests too).
- [x] **Step 2: Implement.**
- [x] **Step 3: `cargo test -p tensornet-iroh`; clippy/fmt clean.**

### Task 4: `tensornet-node` coordinator revocation filtering

**Files:**
- Modify: `crates/tensornet-node/src/lib.rs`

**Interfaces:**
- `Coordinator::models` and `prepare_chat` use `Directory::directory_view()` + `DirectoryView::verified_manifests_at(now)` before existing logic; old coordinator helper removed and existing tests migrated to `DirectoryView::verified_manifests_at(now)`; no new error variants.

- [x] **Step 1: Tests**: LocalNetwork revoked node excluded from `models()`/`chat` (`ModelNotHosted`) with balance unchanged; custom StaticDirectory view with valid revocation excludes manifest and ignores invalid revocation; existing directory tests unchanged.
- [x] **Step 2: Implement.**
- [x] **Step 3: `cargo test -p tensornet-node`; clippy/fmt clean.**

### Task 5: `tensornet-cli` revoke command + `--revocation`

**Files:**
- Modify: `crates/tensornet-cli/Cargo.toml`, `src/main.rs`, `tests/` (new integration test or in existing)
- Add: `tensornet-net` workspace path dep.

**Interfaces:**
- `Command::Revoke { identity_key, reason }` (`RevokeReasonArg` ValueEnum retired/compromised/superseded) → `run_revoke` loads existing `NodeKey`, signs `SignedRevocation` at now, prints token/node/reason; errors actionable.
- `ServeArgs`/`Command::Serve` add `revocations: Vec<String>` (`--revocation`, requires `p2p`); parse/decode/verify tokens before binding; pass to `IrohNode::start_with_revocations` + `IrohClient::add_revocation`; banner revocation count if non-zero; `CliError::from_iroh` Revocation arm.
- Tests: clap parse (revoke defaults, `--revocation` requires `--p2p`), reason mapping, error help; integration test creates the key with `tensornet_identity::create_node_key` directly, runs `revoke`, decodes token and verifies signature/time via `tensornet_net`/`tensornet_iroh`, confirms key file untouched, and checks self-revocation rejection plus missing-key non-creation.

- [x] **Step 1: Write failing tests.**
- [x] **Step 2: Implement.**
- [x] **Step 3: `cargo test -p tensornet-cli`; clippy/fmt clean.**

### Task 6: Docs, gates, CLI smoke, reviews, commits

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`
- Add: this plan + design spec.

- [x] **Step 1: Update docs** per spec: directory v2 ALPN/messages/limits/packing, revocation record/domain/token/CLI, freshness/anti-rollback/equal-issue tie-break/cache bounds, gossip flow/transitivity/offline address caveat, v1 fallback/compat, fail-closed enforcement points, coordinator/API changes, new mitigations/residuals (in-memory state, self-revocation limits, bounded revocation cache crowding/same-merge rule, no address gossip, old v1 peers no revocations), roadmap M4-D-1 done/M4-D-2 next, README status/table/quickstart (revoke/--revocation), architecture/sequence.
- [x] **Step 2: Full gates**: fmt check, clippy workspace `-D warnings`, workspace tests, rustdoc `-D warnings`, env-gated real tests (5 llama + 1 iroh), CLI multi-process smoke: (a) gossip: A (real SmolLM2) + B (mock) with B peer A, warm B via `/v1/models`, then C (mock) with only `--peer B` sees A's model via gossip; (b) revocation: `tensornet revoke --identity-key A` token passed to D `--revocation` with A as peer; D lists only `mock-tiny` and its chat to A's model returns 404 `model_not_found`; A observes its own revocation and drops its own model; clean shutdown; no leftovers.
- [x] **Step 3: Subagent review before each commit** (groups: net; iroh; node; cli; docs); fix all findings; rerun gates. Commit coherently; push to `mavec-ai/tensornet`.
- [x] **Step 4: Final status clean**; record test counts/evidence in plan Delivered record.

## Self-review notes

- Spec coverage: net revocation/cache/view/LocalNetwork; iroh directory v2 codec/packing/token/ALPN/error; server gossip/v1 fallback/own revocation/startup validation; client cache/v2 sync/fallback/revocation enforcement; node coordinator view filtering; CLI revoke token + serve --revocation; docs/gates/smoke all mapped.
- Type consistency: `Revocation`, `SignedRevocation`, `RevocationReason`, `DirectoryView`, `DirectoryCache`, `ObserveOutcome`, `DirectoryMessageV2`, `pack_directory_view`, `ALPN_DIRECTORY_V2`, `DIRECTORY_V2_VERSION`, `MAX_REVOCATIONS_PER_SYNC`, `encode_revocation_token`/`decode_revocation_token`, `IrohNode::start_with_revocations`, `IrohClient::add_revocation`, `NetError::InvalidRevocation`, `IrohError::Revocation` used consistently.

## Delivered record

- Delivered: 2026-12-26. Code commits: net `1999c51` + pinned-manifest follow-up
  `171f0c0`, node `92a2f9c`, iroh `76a4682`, cli `9d82c3a`; docs commit contains this
  plan/spec + README/architecture/protocol/threat-model/roadmap.
- Review: subagent review before every commit. Findings resolved before delivery:
  - net: own revocation could be crowded out of a full remote cache → first-wins pinned
    own revocation slot (`pin_node`) plus server pinning; mixed-TTL pruning floor residual
    documented; `RevocationError::Clock`; added canonical tie-break, ordering, expiry,
    LocalNetwork and default-view tests.
  - iroh: own manifest could be evicted by 64 hostile offers after TTL expiry → pinned own
    manifest slot (same first-wins pin; remote manifest cap counted separately; pruning
    retains pinned entry); startup self-revocation contract documented as
    `IrohError::Revocation`; added streaming revoked branch, >64 startup rejection,
    server-side hostile SyncRequest per-record rejection, and expired-own-manifest crowding
    transport test; net tests for prune-with-expired-pinned and pinned-insert-at-capacity.
  - cli: self-revocation preflight with dedicated `--identity-key` help and
    `IrohError::Revocation` mapping; accurate revocation help text; client cleanup when
    seeding fails; canonical dedupe of `--revocation` tokens and distinct count in banner;
    sign/encode errors mapped to `CliError::io`.
  - node: No findings.
- Final gates: `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets
  -- -D warnings` clean; `cargo test --workspace` 256 passed + 6 ignored; `RUSTDOCFLAGS="-D
  warnings" cargo doc --workspace --no-deps` clean; env-gated real tests 5/5 llama + 1/1
  iroh real_llama passed; CLI multi-process (four-node) smoke passed (A real SmolLM2, B warm
  gossip to C, D revoked A with HTTP 404 `model_not_found`, A self-revoked and dropped own
  model, all nodes exited 0, no leftover llama-server).
- Residuals documented in `docs/threat-model.md` and `docs/roadmap.md`: in-memory
  freshness/revocation state and mixed-TTL pruning floor; self-revocation authority limit;
  bounded cache crowding/capacity; no dial-address gossip, v1 peers don't propagate
  revocations, no full eclipse/Sybil resistance; no connection pooling/rate limits yet
  (M4-D-2/M4-E/M6).
