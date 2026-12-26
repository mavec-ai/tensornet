# M6-B Persistence and Restart Safety Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution with fresh subagent review before every commit) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship M6-B: reusable crash-safe `tensornet-store` (private dir, single-writer lock, snapshot claim guard, header+frame checksummed WAL, atomic snapshots with generation rotation), durable ledger with automatic compaction, bounded deduplicated audit record store wired into the pre-settlement audit gate, durable directory/mesh anti-rollback snapshots wired into iroh with shared cache handles and invite rotation, CLI `--state-dir` for `demo`/`serve`, docs, env/CLI/CI evidence.

**Architecture:** New workspace crate `tensornet-store` owns `Store`/`Wal`/`SnapshotWrite`/`ClaimGuard`/`StoreError`. `tensornet-ledger` adds optional persistence to `Ledger` (`Ledger::open`, `compact`, automatic thresholds). `tensornet-audit` adds `AuditStore` (snapshot + WAL, caps, dedupe, threshold compaction, query/export/verify). `tensornet-net` adds validated `DirectoryCacheState`/`MeshDirectoryCacheState` load/restore/attach/persist with rollback and claim guards. `tensornet-iroh` adds `IrohError::State`, `DirectoryCacheHandle`, state-aware node/client constructors, shared directory/mesh cache handles, own-manifest refresh skip, invite rotation, and sanitized persistence errors. `tensornet-node` adds `Coordinator::with_audit_store`, `NodeError::AuditStore`, `LocalSwarmConfig`/`build_swarm_with_config`, ledger-aware coordinator builders. `tensornet-gateway` maps/sanitizes new errors. `tensornet-cli` adds `--state-dir` with persistent worker/client keys, ledger, audit store, and P2P caches.

**Tech Stack:** Rust workspace edition 2024/rust-version 1.91, `#![forbid(unsafe_code)]`, existing workspace crates only (`blake3`, `thiserror`, `rustix`, `libc`, `serde`/`postcard` via core, `hex`, tokio, async-trait), no new external crates.

**Spec:** `docs/superpowers/specs/2026-12-26-m6b-persistence-design.md` (builder-check passed: round 2 No High/Medium; 21 Lows folded). Read the spec with every task; it fixes exact contracts, formats, error mappings, bounds, and tests.

## Global Constraints

- No new external crates; no `unsafe`; new workspace member `tensornet-store` (deps: `blake3`, `thiserror`, `rustix`, `libc`; dev tests use std temp dirs). Update `Cargo.lock` with cargo before `--locked` gates.
- Preserve wire v2, shard wire v1, directory/mesh frames, ALPNs, receipt/manifest schemas, gateway routes, existing CLI flags/commands, and in-memory behavior when no store/state dir is attached. Additive APIs only: `--state-dir`, state-aware constructors, `DirectoryCacheHandle`, `NodeError::AuditStore`, `IrohError::State`, error variants.
- Never touch `/Users/deni/Developer/dinoe`, xocr dirs/caches, or CoreSimulator devices; Apache-2.0; credits/stake wording only (no token/coin wording); no speedup/WAN/LLM-quality/privacy claims; local single-writer persistence residuals stay explicit.
- Every task: tests first (expected failure), implement, targeted tests, full gates (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), fresh subagent review of staged diff before commit, resolve findings/re-review until no findings, then commit. Track boxes in this file.
- Work inline in `/Users/deni/Developer/tensornet` on `main`; keep working tree staged/clean per commit; no unrelated changes.
- Test hygiene: unique temp dirs per test (parallel tests); drop all `Arc<Store>`/cache/coordinator clones before reopening a state dir; use `UnixListener::bind` or `mkfifo` fallback for non-regular file tests; gate foreign-owner tests to `euid == 0`; CLI integration tests spawn the binary with unique dirs.

## Review Focus

1. **Crash consistency** — WAL header checksum validated before EOF classification; middle-frame length/header corruption fails closed unchanged; torn tail only for incomplete header/payload; rename is snapshot commit point (`PublishedUnsynced` committed, never rollback/delete new WAL); generation rotation/orphan WAL/missing-snapshot higher-gen fail closed; checked sequence arithmetic.
2. **Atomicity/rollback** — ledger validates before persist/apply; batch one WAL record; failed ops append nothing; directory/mesh clone-before-mutate rollback only on pre-rename persist error; claim guard dropped on any attach error; public `Clone` detaches store/claim.
3. **Single-writer/shared state** — `Store::open` lock; `Store::claim` prevents two in-process caches attaching same snapshot; CLI public P2P shares node `DirectoryCacheHandle`; mesh shares `MeshCacheHandle`; standalone client uses `bind_with_state`; no two writers for `directory.snapshot`/`mesh.snapshot`.
4. **Anti-rollback validation** — restore re-verifies signatures/structure/future skew, keeps expired floors, rejects revoked+manifest/member, enforces remote caps (mesh total `MAX+2` pinned revocations), pinned identity/mesh mismatch fail closed, invite rotation preserves floors and fails closed at full remote revocation cap.
5. **Audit evidence** — store validates envelope/id, dedupes, caps/evicts FIFO, compacts on thresholds (not every eviction), config shrink loads/evicts, mismatch evidence persists, coordinator appends before verify and fails closed on store error without settlement, gateway sanitizes paths.
6. **Amplification/claims** — own-manifest refresh skip predicate exact (body fields, valid/not revoked, full invite equality for mesh); remote-offer residual documented; no per-request snapshot rewrite; audit compaction not per eviction; CLI persistent client key prevents starter re-grant; `client.key` transport identity consistent.

---

### Task 1: `tensornet-store` crash-safe primitives

**Files:**
- Modify: `Cargo.toml` (workspace members), `Cargo.lock`
- Create: `crates/tensornet-store/Cargo.toml`, `src/lib.rs`, `src/error.rs`, `src/store.rs`, `src/snapshot.rs`, `src/wal.rs`

**Interfaces:**
- Consumes: `blake3`, `thiserror`, `rustix::process::geteuid`, `libc` open flags; std `File::try_lock`.
- Produces (re-exported at crate root): `StoreError` + `is_corruption`, `Store`, `ClaimGuard`, `SnapshotData`, `SnapshotWrite::{Durable, PublishedUnsynced, is_durable}`, `Wal`, `WalRecord`, `WalReplay`, constants (`STORE_LOCK_FILE`, `SNAPSHOT_MAGIC/VERSION/HEADER_BYTES/CHECKSUM_DOMAIN`, `WAL_MAGIC/VERSION/KIND_RECORD/HEADER_BYTES/HEADER_CHECKSUM_DOMAIN/FRAME_CHECKSUM_DOMAIN`, `MAX_SNAPSHOT_PAYLOAD_BYTES`, `MAX_FILE_NAME_BYTES`).

- [x] **Step 1: Write failing tests** in `store.rs`/`snapshot.rs`/`wal.rs` per spec §1.5:
  - `open_creates_private_dir_and_locks_exclusively` (0700 dir, 0600 lock, second open `Locked`, drop/reopen, symlink-to-dir/dangling symlink rejected).
  - `rejects_insecure_dirs_files_symlinks_and_non_regular` (0755/0777 dir, 0644 lock/WAL/snapshot, symlink files, directory at snapshot path, FIFO/socket non-blocking, foreign-owner gated).
  - `snapshot_roundtrip_tamper_and_commit_point` (roundtrip, tamper every field/checksum/trailing, oversize, missing, atomic overwrite no temp, pre-rename error preserves old, private helper failing dir sync -> `PublishedUnsynced` with new target).
  - `wal_append_replay_sequence_and_limits` (append/replay/reopen, wrong first_seq `Sequence`, append before replay `WalNotReplayed`, record/total caps `TooLarge`, create_wal empty/non-empty, seq `u64::MAX` overflow `Corrupt`).
  - `wal_torn_tail_is_truncated_but_corruption_fails_closed` (truncate every header/payload boundary -> recovery + truncation + next append; flip every byte of middle frame header including payload_len and payload/checksum -> fail closed unchanged; bad magic/version/kind/oversized length/sequence gap).
  - `failed_write_with_successful_rollback_preserves_wal` / `failed_write_with_failed_rollback_poisons_wal` (test-only fault hook or closed handle; rollback success leaves previous length and next append works; rollback failure poisons).
  - `claims_and_file_listing` (`claim` twice `AlreadyClaimed`, guard drop releases, `list_files`/`file_len` skip temp/lock, unrelated files + directory named `ledger.1.wal` fail closed, name validation).
- [x] **Step 2: Run `cargo test -p tensornet-store --locked`** expecting failure (after adding member/Cargo.toml; update lock once without `--locked`).
- [x] **Step 3: Implement** per spec §1:
  - `error.rs`: `StoreError` variants + `is_corruption`.
  - `store.rs`: `Store::open` (symlink_metadata first, private dir/owner/mode, lock file open/create private + `try_lock`), `path`, `claim`/`ClaimGuard` (redacted Debug, Drop removes), `open_wal`/`create_wal` (private open/create, handle checks, dir fsync on create, `Wal` holds `Arc<Store>`), `read_snapshot` (lstat+open dev/ino+handle checks+size cap+envelope), `write_snapshot` (name validation, temp create_new+set_permissions 0600+sync, rename commit point, dir sync -> `Durable`/`PublishedUnsynced`, non-Unix `UnsupportedPlatform`), `remove_file`, `file_exists`, `file_len`, `list_files`.
  - `snapshot.rs`: envelope encode/decode/checksum/constants, `SnapshotData`, `SnapshotWrite`.
  - `wal.rs`: 84-byte header (header checksum + frame checksum), `Wal::replay` (total cap, header validation before EOF classification, torn tail truncation, kind check, checked seq, frame checksum, idempotent), `Wal::append` (replayed/poisoned/record+total caps/checked seq, write+sync, rollback/poison), accessors.
- [x] **Step 4: Run `cargo test -p tensornet-store --locked`** all pass.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §1; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(store): add crash-safe local state store`.

---

### Task 2: Durable ledger (`tensornet-ledger`)

**Files:**
- Modify: `crates/tensornet-ledger/Cargo.toml` (deps `tensornet-store`, `serde`), `src/lib.rs`
- Tests: in `crates/tensornet-ledger/src/lib.rs` (or `tests/persistence.rs`)

**Interfaces:**
- Consumes: `Store`, `Wal`, `SnapshotWrite`, `StoreError`; `tensornet_core::codec`.
- Produces: `Ledger::{open, compact, is_persistent}`; `LedgerError::{Persistence, Corrupt}`; `JournalEntry`/`Account` serde; constants `LEDGER_SNAPSHOT_SCHEMA_V1`, `LEDGER_WAL_SCHEMA_V1`, `MAX_LEDGER_SNAPSHOT_BYTES`, `MAX_LEDGER_WAL_RECORD_BYTES`, `MAX_LEDGER_WAL_BYTES`, `LEDGER_COMPACT_RECORDS_THRESHOLD`, `LEDGER_COMPACT_BYTES_THRESHOLD`.

- [x] **Step 1: Write failing tests** per spec §2.3:
  - `persistent_ledger_roundtrips_accounts_journal_and_slash` (all ops, drop/reopen, starter idempotence, reopen again).
  - `failed_mutations_are_not_persisted` (insufficient, overflow, zero, self-settlement, over-unlock, over-slash, duplicate starter; reopen unchanged).
  - `batch_settlement_is_one_atomic_wal_record` (batch, reopen, truncate last WAL record -> pre-batch state).
  - `compact_rotates_generation_and_reopen_matches` (compact/mutate/reopen, old WAL removed, crash simulations: new snapshot + old WAL; orphan empty new WAL; post-rename `PublishedUnsynced` committed via store helper/caller logic).
  - `automatic_compaction_bounds_wal` (128+ mutations -> snapshot exists, generation advanced, WAL bounded, reopen matches; byte threshold with large batch).
  - `corrupt_snapshot_and_wal_fail_closed` (tamper snapshot/WAL header/frame/checksum/magic/sequence/schema/empty entries/semantic invalid; missing snapshot + non-empty higher-gen WAL; `last_seq=u64::MAX`/`seq=u64::MAX` no panic; corruption leaves file unchanged).
  - `locked_store_is_rejected` (second `Store::open` `Locked`).
- [x] **Step 2: Run `cargo test -p tensornet-ledger --locked`** expecting failure.
- [x] **Step 3: Implement** per spec §2:
  - serde derives; manual `Default`/`Debug`; `LedgerPersistence { store, wal, generation, wal_records, wal_bytes }`.
  - `Ledger::open`: snapshot read/decode/replay/validate slashed_total; missing-snapshot/higher-gen WAL scan; WAL open/replay/decode/apply; error mapping (`is_corruption` -> `Corrupt`, else `Persistence`); counters; compact if thresholds.
  - `compact`: checked seq/gen, create new WAL, encode snapshot, `write_snapshot` commit semantics, swap/remove old.
  - Refactor public mutations: validate all preconditions, pre-append compact if thresholds, encode/append one WAL record, apply validated entries; update counters; failed ops append nothing. Internal `validate_entry`/`apply_entry_unchecked`/`apply_entry_checked`; batch entries `[Spend(total), Earn...]`.
  - `LedgerError` new variants; existing tests unchanged.
- [x] **Step 4: Run `cargo test -p tensornet-ledger --locked`** all pass; workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §2; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(ledger): persist ledger journal and snapshots`.

---

### Task 3: Bounded audit record store (`tensornet-audit`)

**Files:**
- Modify: `crates/tensornet-audit/Cargo.toml` (deps `tensornet-store`, `hex`), `src/lib.rs`
- Create: `crates/tensornet-audit/src/store.rs`
- Tests: `src/store.rs` tests or `src/tests.rs` additions

**Interfaces:**
- Consumes: `Store`, `Wal`, `SnapshotWrite`, `StoreError`; `AuditRecord::{validate, audit_id}`, `ReplayVerifier`, `ReplayReport`, `AuditError`; `codec`.
- Produces: `AuditStore`, `AuditStoreConfig`, `AuditStoreError`, constants `AUDIT_STORE_SCHEMA_V1`, `DEFAULT_AUDIT_STORE_MAX_RECORDS`, `DEFAULT_AUDIT_STORE_MAX_BYTES`, `MAX_AUDIT_STORE_RECORDS`, `MAX_AUDIT_STORE_BYTES`, `MAX_AUDIT_STORE_RECORD_BYTES`, `MAX_AUDIT_WAL_RECORD_BYTES`, `MAX_AUDIT_WAL_BYTES`, `DEFAULT_AUDIT_COMPACT_RECORDS`, `DEFAULT_AUDIT_COMPACT_BYTES`.

- [x] **Step 1: Write failing tests** per spec §3.4:
  - `audit_store_roundtrips_dedupes_and_queries` (append, len/get/ids/records/export, duplicate no growth, reopen, verify_record WholeMock, verify_all).
  - `audit_store_enforces_record_and_byte_caps_with_fifo_eviction` (small caps, FIFO, reopen, oversized `RecordTooLarge`, invalid config `Config`, generation unchanged before threshold).
  - `audit_store_compacts_on_threshold_not_every_eviction` (`max_records=2`, `compact_records=4`, 5 appends -> generation advances on 5th, snapshot retained, WAL bounded, reopen).
  - `audit_store_config_shrink_evicts_and_compacts` (large config write, small config reopen -> evict/compact; single record > new max_bytes -> Corrupt).
  - `audit_store_persists_mismatch_evidence_and_reports_verify_error` (tampered valid-envelope record, reopen, verify_record Mismatch/ReplayMismatch, verify_all).
  - `audit_store_corruption_torn_tail_and_overflow` (truncate last WAL -> recover; tamper header/frame/checksum/magic/sequence/snapshot/schema/duplicate -> Corrupt/Store; invalid stored record -> Corrupt; missing snapshot + non-empty higher-gen WAL -> Corrupt; `last_seq`/`seq` u64::MAX no panic).
  - `audit_store_compaction_generation_rotation` (compact/append/reopen, old WAL removed, crash simulations, `PublishedUnsynced` committed).
- [x] **Step 2: Run `cargo test -p tensornet-audit --locked`** expecting failure.
- [x] **Step 3: Implement** per spec §3:
  - `AuditStoreConfig` default/validate (bounds incl. compact thresholds); `AuditStoreError` variants.
  - `AuditStore::open`: global snapshot read cap, decode/validate records/id/size/unique, missing/higher-gen WAL scan, WAL replay/dedupe/conflict, eviction, counters, compact if eviction/threshold.
  - `append`: validate/id/encode/size; dedupe/conflict; encode WAL record; pre-append compact on thresholds/max WAL; append; insert/order/bytes/counters; evict FIFO; no per-eviction compact.
  - `compact`: checked seq/gen, new WAL, snapshot encode/write commit semantics, swap/reset counters/remove old.
  - Query/export/verify APIs; manual `Debug`.
- [x] **Step 4: Run `cargo test -p tensornet-audit --locked`** all pass; workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §3; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(audit): persist bounded audit records`.

---

### Task 4: Node/gateway audit store and ledger builders (`tensornet-node`, `tensornet-gateway`)

**Files:**
- Modify: `crates/tensornet-node/src/lib.rs`, `src/local.rs`, `src/canary.rs` (doc), `crates/tensornet-node/Cargo.toml` (already depends audit/ledger), `crates/tensornet-gateway/Cargo.toml` (dep `tensornet-ledger`), `crates/tensornet-gateway/src/lib.rs`
- Tests: `crates/tensornet-node/src/audit_tests.rs` / `local.rs` tests; gateway tests

**Interfaces:**
- Consumes: `AuditStore`, `Ledger::open`, `Store`; existing `Coordinator`, `LocalSwarm`, `NodeError`, `ApiError`.
- Produces: `Coordinator::with_audit_store(AuditStore)`; `NodeError::AuditStore(String)`; `LocalSwarmConfig`, `build_swarm_with_config`; `build_coordinator_with_ledger`, `build_coordinator_from_with_ledger`; gateway `audit_store_error` 500 sanitized + ledger persistence/corrupt sanitized.

- [x] **Step 1: Write failing tests**:
  - Node: `coordinator_persists_audit_records_before_settlement` (selected mock chat with `AuditStore` stores record + settles; reopen after drop; unselected bps 0 stores nothing; `AuditStore` failure path with `max_records=1, compact_records=1`: first append succeeds/compacts, create directory at `audit.snapshot`, second append fails -> `NodeError::AuditStore`, no settlement; canary forced audit appends when store configured).
  - Node: `coordinator_settlement_persists_across_restart` (Ledger::open, mock chat, drop, reopen balances/journal; starter not duplicated; slash persists).
  - Node: `local_swarm_and_coordinator_builders_preserve_durable_ledgers` (build_swarm_with_config/ledger builders with durable state; existing in-memory builders unchanged).
  - Gateway: `audit_store_and_ledger_persistence_errors_are_sanitized` (500 `audit_store_error` fixed message no path; ledger Persistence/Corrupt fixed messages, other ledger errors unchanged); existing audit 502 tests unchanged.
- [x] **Step 2: Run `cargo test -p tensornet-node -p tensornet-gateway --locked`** expecting failure.
- [x] **Step 3: Implement**:
  - `Coordinator` field `audit_store: Option<Mutex<AuditStore>>`, builder; `audit_completion` append after validate before verify; lock poison/append error -> `NodeError::AuditStore`; no replay/slash/settle on error.
  - `NodeError::AuditStore`; gateway arm 500 `audit_store_error` fixed message; sanitize `NodeError::Ledger(LedgerError::Persistence|Corrupt)` fixed messages; add `tensornet-ledger` dep.
  - `LocalSwarmConfig`/`build_swarm_with_config`; existing local builders delegate; `build_coordinator_with_ledger`/`build_coordinator_from_with_ledger`; existing delegate.
  - Update `canary_probe` doc comment for audit store behavior; CLI help later.
- [x] **Step 4: Run targeted tests + workspace gates.**
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §3.3/§5.1; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(node,gateway): wire durable ledger and audit store`.

---

### Task 5: Directory/mesh cache persistence (`tensornet-net`)

**Files:**
- Modify: `crates/tensornet-net/Cargo.toml` (dep `tensornet-store`), `src/lib.rs`, `src/manifest.rs`, `src/revocation.rs`, `src/directory.rs`, `src/mesh.rs`

**Interfaces:**
- Consumes: `Store`, `ClaimGuard`, `SnapshotWrite`, `StoreError`; `codec`; existing manifest/revocation/mesh types.
- Produces: `SignedNodeManifest::verify_signature`; `MeshMember::verify_signature`; `ManifestError::Persistence`, `RevocationError::Persistence`, `MeshError::Persistence`, `MeshError::InvalidState`, `is_persistence` helpers; `DirectoryCacheState`, `DirectoryCacheError`, `DIRECTORY_CACHE_SCHEMA_V1`, `MAX_DIRECTORY_SNAPSHOT_BYTES`; `MeshDirectoryCacheState`, `MESH_CACHE_SCHEMA_V1`, `MAX_MESH_SNAPSHOT_BYTES`; `DirectoryCache::{load, from_state, snapshot_state, attach_store, persist, pinned_node, cached_manifest}`; `MeshDirectoryCache::{load, from_state, snapshot_state, attach_store, persist, member, rotate_pinned_invite}`; `pin_node`/`merge_records`/`pin_self` return Results; re-exports in `lib.rs`.

- [x] **Step 1: Write failing tests** per spec §4.5:
  - Directory: `directory_cache_snapshot_roundtrips_and_preserves_floor`, `directory_cache_restore_rejects_invalid_states`, `directory_cache_persistence_failure_rolls_back`, `directory_cache_attach_store_never_overwrites` (incl. claim conflict mapping, clone detaches).
  - Mesh: `mesh_cache_snapshot_roundtrips_tombstones_and_pinned_self`, `mesh_cache_pinned_member_and_invite_revocations_roundtrip_at_capacity`, `mesh_cache_restore_rejects_invalid_states`, `mesh_cache_persistence_failure_rolls_back`, `mesh_cache_invite_rotation_preserves_floors`, `mesh_cache_attach_store_never_overwrites`.
  - Update existing tests for `pin_node`/`merge_records`/`pin_self` Results.
- [x] **Step 2: Run `cargo test -p tensornet-net --locked`** expecting failure.
- [x] **Step 3: Implement** per spec §4.1–§4.3:
  - Signature helpers + error variants/helpers.
  - State structs/constants; `from_state` validation (signatures, future skew saturating, expired floors, revoked invariants, remote caps incl. mesh `MAX+2` pinned revocations, pinned consistency, zero-nonce tombstone, mesh id per revocation); `load` (snapshot read/decode/from_state/claim; claim conflict mapping); `attach_store` (same store no-op, claim, existing snapshot compare/no overwrite, missing snapshot persist if non-empty, claim cleanup on any error); `persist` (`DirectoryCacheError`/`MeshError`, `SnapshotWrite` committed); manual `Clone` detach + private `clone_attached`; manual `Debug`.
  - Internal non-persisting observe helpers; public wrappers clone-before/rollback-on-pre-rename-error; `merge_records`/`merge_view` single persist; `pin_node`/`pin_self`; `rotate_pinned_invite`; getters.
  - Re-export new types/constants in `lib.rs`.
- [x] **Step 4: Run `cargo test -p tensornet-net --locked`** all pass; workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §4.1–§4.3; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(net): persist directory and mesh anti-rollback state`.

---

### Task 6: Iroh state integration (`tensornet-iroh`)

**Files:**
- Modify: `crates/tensornet-iroh/Cargo.toml` (dep `tensornet-store`), `src/lib.rs`, `src/error.rs`, `src/server.rs`, `src/client.rs`, `src/mesh.rs` (DirectoryCacheHandle maybe new module or client/server)
- Tests: `crates/tensornet-iroh/tests/state.rs` (new), existing tests updates for error variants

**Interfaces:**
- Consumes: `Store`, `DirectoryCache`/`MeshDirectoryCache` persistence APIs, `DirectoryCacheHandle`/`MeshCacheHandle`, `IrohNode`/`IrohClient`.
- Produces: `IrohError::State(String)`; `DirectoryCacheHandle` re-exported; `IrohNode::{directory_cache_handle, start_with_state, start_with_revocations_and_state, start_mesh_with_state}`; `IrohClient::{bind_with_state, bind_with_cache_and_state, bind_mesh_with_state, bind_mesh_with_cache_and_state}`; sanitized persistence error mapping; own-manifest refresh skip; invite rotation.

- [x] **Step 1: Write failing tests** per spec §4.5:
  - `client_directory_revocation_survives_restart` (client state dir, add revocation for bootstrap, drop/rebind, query refuses revoked bootstrap).
  - `node_and_client_share_directory_state` (node + client share store + directory handle; client adds revocation/new manifest; node persists different state; drop/reopen; both survived).
  - `node_directory_state_survives_restart` (node state dir, seed remote revocation, shutdown/restart, directory v2 still has revocation; different node identity same state dir fails `State`; repeated directory requests with fresh-issued own manifest do not rewrite snapshot).
  - `mesh_state_survives_restart_and_invite_rotation` (mesh node state dir, revocation/tombstone persists; wrong mesh id fails closed; renewed invite same node id succeeds preserving floors; repeated mesh directory requests do not rewrite snapshot; client-only `bind_mesh_with_state` rotation in `client_mesh_state_rotates_invite`).
  - Error mapping tests: `fetch_directory_from` propagates `State`; mesh persistence errors -> `RemoteError::Internal` fixed string; bind attach errors -> `State`.
- [x] **Step 2: Run `cargo test -p tensornet-iroh --locked`** expecting failure.
- [x] **Step 3: Implement** per spec §4.4:
  - `IrohError::State`; `DirectoryCacheHandle` (Clone/Debug/from_arc/lock) re-export; `NodeState.directory`/`IrohClient.directory` use handle/Arc; `IrohNode.directory_cache_handle`.
  - Public/mesh state constructors: fetch/validate manifests, load cache read-only, check pinned identity/mesh, bind endpoint, apply pin/rotation/revocations/own records with endpoint close on any later error; persistence errors -> `State`; sanitized `RemoteError::Internal` fixed strings.
  - Own-manifest/member skip predicate (body fields equality, valid/not revoked, full invite equality for mesh; source fetch outside lock).
  - Client state constructors: load/attach/claim, shared cache handles, pin/rotate/revocations, error mapping; `fetch_directory_from` propagate `State`; `sync_v1_from`/`sync_v2_exchange`/`mesh_directory_exchange` persistence -> `State`.
  - Existing constructors delegate with no state; existing tests unchanged.
- [x] **Step 4: Run `cargo test -p tensornet-iroh --locked`** all pass; workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §4.4; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(iroh): load and persist directory and mesh state`.

---

### Task 7: CLI `--state-dir` (`tensornet-cli`)

**Files:**
- Modify: `crates/tensornet-cli/Cargo.toml` (deps `tensornet-store`, `tensornet-ledger`, `tensornet-audit`), `src/main.rs`
- Create: `crates/tensornet-cli/tests/state_dir.rs`

**Interfaces:**
- Consumes: `Store`, `Ledger::open`, `AuditStore::open`, `LocalSwarmConfig`/`build_swarm_with_config`, `build_coordinator_from_with_ledger`, `IrohNode`/`IrohClient` state constructors, `DirectoryCacheHandle`/`MeshCacheHandle`.
- Produces: `--state-dir` on `demo` and `serve`; persistent `worker.key`/`client.key`/ledger/audit/P2P caches; actionable error help; integration tests.

- [x] **Step 1: Write failing tests** per spec §5.2:
  - CLI integration `state_dir_demo_persists_identities_ledger_and_audit` (two runs, same ids, balances math, files/modes, reopen ledger, no snapshot requirement).
  - `state_dir_lock_rejects_second_process` (hold `Arc<Store>` until child exits; actionable lock error; no corruption).
  - `state_dir_corrupt_state_fails_closed` (corrupt WAL/snapshot; non-zero exit; error mentions corrupt/state; file unchanged).
  - `state_dir_flag_parses_for_demo_and_serve` + `state_and_ledger_errors_map_to_actionable_help` (flags parse and error help; existing `ServeArgs` literals updated with `state_dir: None`).
  - Unit tests for `CliError` mappings (`StoreError::Locked/AlreadyClaimed/Insecure*/Corrupt/TooLarge/...`, `LedgerError`, `AuditStoreError`, `IrohError::State`).
- [x] **Step 2: Run `cargo test -p tensornet-cli --locked`** expecting failure.
- [x] **Step 3: Implement** per spec §5.2:
  - Add flags/args/state_dir fields; `CliError::from_store`/`from_audit_store`/help updates; `IrohError::State` help.
  - State context helper: open `Arc<Store>`, effective worker key (`--identity-key` or `state_dir/worker.key`), client `NodeKey` (`state_dir/client.key`), `Ledger::open`, `AuditStore::open`; keep store alive.
  - Local `build_swarm` with state: `build_swarm_with_config`; no state path unchanged.
  - P2P `run_serve_p2p`: open store, effective node key/preflight mesh, client NodeKey transport secret, ledger, audit store; server state constructors; client shared directory/mesh cache handles + state constructors; coordinator with ledger/audit; no state path unchanged.
  - `run_demo`/`run_serve` signatures/args; human output optional state line; JSON fields unchanged.
- [x] **Step 4: Run `cargo test -p tensornet-cli --locked`** all pass; workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §5.2; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(cli): add persistent state directory`.

---

### Task 8: Documentation and delivered records

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`, `docs/superpowers/specs/2026-12-26-m6b-persistence-design.md`, `docs/superpowers/plans/2026-12-26-m6b-persistence.md`

- [x] **Step 1: Update docs** per spec §6:
  - README status/quick start `--state-dir` usage/files/residuals; architecture store crate, durable ledger/audit/directory/mesh, iroh state constructors/handles, extension table; protocol local persistence formats/state dir/no wire change; threat-model new mitigations + explicit residuals (local single-writer, no replication/disk-loss, no rate/abort persistence, no global starter pool, no audit wire RPC, client.key deletion resets starter, remote-offer write amplification, backward clock fail-closed, mesh rotation cap residual); roadmap M6-B delivered record.
  - Spec delivered record; plan checkboxes/delivered record.
- [x] **Step 2: Fresh subagent docs review**; fix/re-review to no findings.
- [x] **Step 3: Commit** `docs: document M6-B persistence and restart safety`.

---

### Task 9: Push, CI, CI record

- [x] **Step 1: Final verification on committed code**: full gates, env-gated real tests (llama 5/5, iroh `real_llama` 2/2), CLI evidence (`demo --state-dir` twice, lock rejection, corrupt state fail-closed, P2P two-process restart with state dirs, no leftover llama-server).
- [x] **Step 2: Push `origin/main`**; monitor GitHub Actions until green; fix failures if any.
- [x] **Step 3: Fill CI placeholders** in roadmap/spec/plan (pushed docs commit id, run id/duration/status), commit `docs: record M6-B CI verification`, push, monitor follow-up CI green.
- [x] **Step 4: Verify clean tree, no leftover processes, update ledger.**

---

## Verification Commands

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

Env-gated real tests (after integration):

```sh
TENSORNET_TEST_GGUF="$HOME/.cache/tensornet/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" \
TENSORNET_TEST_LLAMA_SERVER=/opt/homebrew/bin/llama-server \
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 \
cargo test -p tensornet-llama --locked -- --ignored

TENSORNET_TEST_GGUF="$HOME/.cache/tensornet/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" \
TENSORNET_TEST_LLAMA_SERVER=/opt/homebrew/bin/llama-server \
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 \
cargo test -p tensornet-iroh --test real_llama --locked -- --ignored
```

CLI evidence: `demo --state-dir` twice (same ids, persisted balances, audit WAL), lock rejection, corrupt state fail-closed, P2P two-process restart with state dirs (revocation/ledger persists), no leftover `llama-server`.

---

## Delivered record (2026-12-26)

- Feature commits: `a5ed056`, `9f906e2`, `04ff97d`, `e9c593e`, `0c0f34e`, `0b9114d`,
  `4c88c63` (`tensornet-store`, durable ledger, bounded audit store, node/gateway wiring,
  directory/mesh snapshot persistence, iroh state integration, CLI `--state-dir`), plus docs and
  CI-record commits.
- Reviews: builder-check 2 rounds -> No High/Medium (21 Lows folded); fresh subagent review
  before every commit and re-review to No findings after each fix round (store 7+2 Lows;
  ledger 1 Medium + 3 Lows + claim; audit 1 Medium + 4 Lows; node/gateway 5 Lows; net 2 Medium
  + 3 Lows; iroh 3 Medium + 4 Lows; CLI 4 Lows, with 1 follow-up Low).
- Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace --locked` (**655 passed + 7 ignored**), `RUSTDOCFLAGS="-D warnings"
  cargo doc --workspace --no-deps` clean; env-gated `tensornet-llama` 5/5 and
  `tensornet-iroh --test real_llama` 2/2 passed.
- CLI/P2P evidence: `demo --state-dir` twice (same ids, cost 48 each, client available
  99952 -> 99904, worker earned 48 -> 96, `LOCK`/keys/`ledger.0.wal`/`audit.0.wal`); lock
  rejection during local `serve` (exit 1, locked + help); corrupt `ledger.snapshot` fail-closed
  unchanged; two-process mock P2P restart with state dirs and seeded revocation (both runs
  `"warm credit quiet quiet"`; restarted node retained `LOCK`/keys/`ledger.0.wal` [430 B]/
  `audit.0.wal`/`directory.snapshot` [589 B]); no leftover processes.
- CI: docs commit `33c9d3f` (covering feature commits `a5ed056`, `9f906e2`, `04ff97d`,
  `e9c593e`, `0c0f34e`, `0b9114d`, `4c88c63`) pushed to `origin/main`; GitHub Actions run
  `51983975950` (`main CI`: fmt, clippy, test, docs) completed **success** in 2m24s; this
  follow-up `docs: record M6-B CI verification` commit records the run.
