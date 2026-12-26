# M6-B: crash-safe local persistence and restart safety

Status: implemented (M6-B; builder-check round 2 No High/Medium, 21 Lows folded; delivered record §8)
Date: 2026-12-26
Milestone: M6-B (second increment of M6 hardening after M6-A)
Follows: M6-A audit replay, compute verification and audit seed foundation (delivered through `5e0fe76`)

## Intent and why

M6-A made selected mock/reference completions replay-verifiable before settlement and added
audit records, but every piece of durable state is still in memory:

- `tensornet-ledger::Ledger` keeps accounts, the append-only journal, and `slashed_total` only
  in RAM; a restart forgets balances, stake, slashes, and the starter grant;
- `DirectoryCache` and `MeshDirectoryCache` keep freshness floors, revocations, members, and
  mesh tombstones only in RAM; a restart forgets them until peers re-gossip or the operator
  re-seeds tokens, reopening rollback and resurrection windows;
- `AuditRecord` is attached to `ChatOutcome` and then dropped; there is no bounded local audit
  evidence store to query or re-verify after the process exits;
- the CLI has no state directory: worker/client identities, ledger, audit records, and
  directory/mesh caches are all ephemeral unless `--identity-key` is passed for the worker.

M6-B closes the local durability gap without external services, new external crates, wire
changes, or `unsafe`:

1. a reusable `tensornet-store` crate providing a private state directory, single-writer lock,
   per-snapshot claim guard, checksummed framed WAL with header+frame checksums, sequence
   numbers and torn-tail recovery, and atomic checksummed snapshots with generation rotation;
2. durable ledger: `Ledger::open(Arc<Store>)` loads snapshot + WAL, every mutation is persisted
   atomically before it becomes visible in memory, batch settlement is one WAL record,
   automatic compaction bounds the WAL, and `Ledger::compact()` is public;
3. durable audit evidence: `tensornet-audit::AuditStore` stores bounded, deduplicated
   `AuditRecord`s in a snapshot + WAL, validates envelopes and canonical `audit_id` on load,
   supports query/export and on-demand replay verification, compacts on thresholds, and is
   wired into the coordinator's pre-settlement audit gate;
4. durable directory/mesh anti-rollback state: `DirectoryCache` and `MeshDirectoryCache` can
   load/restore validated snapshots, persist synchronously after state changes (rolling back
   only when the snapshot was not published), and are wired into `IrohNode`/`IrohClient`
   through additive state-aware constructors and shared cache handles;
5. CLI `--state-dir` for `demo` and `serve` (local and P2P) with persistent worker/client
   identities, ledger, audit store, and P2P directory/mesh caches; default in-memory behavior
   is unchanged when the flag is absent.

Wire v2, shard wire v1, directory/mesh frames, ALPNs, receipt/manifest schemas, gateway HTTP
routes, and existing CLI flags/commands are unchanged. Persistence is **local, single-writer,
and not replicated**: it protects against process crashes/restarts and torn writes, not against
disk loss, a malicious same-user process, whole-directory rollback, or a compromised host.
Those residuals are explicit below.

## Research findings (executed 2026-12-26, repo at `5e0fe76`)

- `tensornet-ledger::Ledger` is `#[derive(Debug, Default)]` with `accounts: BTreeMap<NodeId,
  Account>`, `journal: Vec<JournalEntry>`, `slashed_total: u64`; `JournalEntry` is not
  serializable yet. `Coordinator` holds `Mutex<Ledger>` and calls `grant_starter`,
  `settle_work`, `settle_work_batch`, and `slash` synchronously. `settle_work_batch` already
  validates all payments before mutating and journals one `Spend` plus one `Earn` per unique
  worker. `LedgerError` derives `PartialEq, Eq`.
- `tensornet-net::directory::DirectoryCache` has private `manifests`, `revocations`,
  `pinned_node`; `observe_manifest`/`observe_revocation` verify time/signature and return
  `ManifestError`/`RevocationError`; `merge_records` returns `()` and ignores per-record
  errors; `pin_node` returns `()`. `DirectoryCache` is `Clone, Debug, Default` and bounded to
  64 remote manifests + 64 remote revocations plus first-wins pinned own slots. Expired
  manifests are retained until capacity pruning, which preserves the issue floor.
- `tensornet-net::mesh::MeshDirectoryCache` has private `mesh_id`, `members`, `revocations`,
  `tombstones`, `pinned_node`, `pinned_invite`; `observe_member`/`observe_revocation` return
  `Result<ObserveOutcome, MeshError>`; `merge_view` returns `Result<MeshMergeOutcome,
  MeshError>`; `pin_self` returns `()`. It is `Clone, Debug`, bounded to 64 remote members +
  64 remote full revocations + 64 local tombstones plus pinned slots. `is_pinned_subject`
  matches **two** subjects (`Member(pinned_node)` and `Invite(pinned_invite)`), so a valid
  cache can hold `MAX_MESH_REVOCATIONS + 2` full revocations. `MeshError` is used throughout
  `tensornet-net` and `tensornet-iroh`.
- `tensornet-iroh::IrohNode` owns `NodeState.directory: Mutex<DirectoryCache>` and optional
  `MeshNodeState.cache: Arc<Mutex<MeshDirectoryCache>>`; `IrohClient` owns
  `directory: Mutex<DirectoryCache>` and optional shared `MeshCacheHandle`. Both construct
  fresh in-memory caches in `start`/`start_with_revocations`/`start_mesh` and
  `bind`/`bind_mesh`/`bind_mesh_with_cache`. `IrohServerConfig`/`IrohClientConfig` are public
  structs with many full-literal test constructors, so adding config fields would churn tests;
  additive state-aware constructors are less invasive. Public P2P CLI runs a node and an
  in-process client in one process; without a shared directory cache handle they would both
  write `directory.snapshot`.
- `tensornet-audit::AuditRecord` is `Clone, Serialize, Deserialize`, validates universal
  envelope invariants, and computes canonical `audit_id()` (BLAKE3 over
  `tensornet.audit-record.v1 || postcard(record)`). `Coordinator::audit_completion` builds and
  validates the record, then verifies it; there is no store. `NodeError::Audit` maps to
  gateway 502 `verification_failed`; audit store failures are internal errors, not worker
  verification failures.
- `tensornet-identity` already establishes the local file-safety pattern: private parent
  directory checks, `0600` files, `O_NOFOLLOW`/`O_NONBLOCK`, `dev`/`ino` TOCTOU checks, atomic
  temp + `fsync` + hard-link/rename publication, and no secret leakage. `tensornet-store`
  reuses the same patterns for state files and adds `File::try_lock` (Rust 1.96, no new crate)
  for single-writer exclusion.
- Workspace constraints: Rust 1.96.1, edition 2024, `#![forbid(unsafe_code)]`, no new external
  crates. Existing workspace deps usable by the new crate: `blake3`, `thiserror`, `rustix`
  (`process` feature for `geteuid`), `libc` (open flags), `serde`/`postcard` via
  `tensornet-core::codec`, `hex` for audit id display. `File::try_lock` returns
  `Result<(), std::fs::TryLockError>` (`WouldBlock` vs `Error(io::Error)`).
- `tensornet-cli` `demo`/`serve` build local swarms through `build_swarm` and P2P through
  `IrohNode`/`IrohClient` + `build_coordinator_from`; worker identity comes from
  `--identity-key` or is ephemeral, client identity is always ephemeral, and the ledger is
  always `Ledger::new()`. Mesh `serve` requires an existing `--identity-key`; public P2P
  generates a key when absent. `CliError` has actionable help per error family. CLI
  `Cargo.toml` currently lacks `tensornet-store`, `tensornet-ledger`, and `tensornet-audit`
  dependencies.
- `Worker::manifests()` signs a fresh manifest with a new `issued_unix_ms` on every call;
  server directory handlers observe it on every request. Persisting every own-manifest refresh
  would let any remote peer trigger a full snapshot write + fsyncs per directory request.
- `MeshInvite` nonces are random per invite; renewing an invite for the same worker identity
  produces a new nonce. A persistent mesh cache pinned to the old nonce must support explicit
  invite rotation for the same node id without discarding revocation/tombstone floors.

## Alternatives compared (decision)

| Option | Scope | Why not / verdict |
|---|---|---|
| **M6-B generic crash-safe store + domain adapters (chosen)** | New `tensornet-store` (private dir, lock, claim guard, framed checksummed WAL, atomic snapshots, generation rotation); durable ledger + audit store + directory/mesh snapshots; additive iroh/node/CLI integration | Reusable primitives, one crash/permission/locking model, no new external crates, no wire changes, testable at each layer; keeps in-memory APIs working when no store is attached. |
| Ad-hoc per-domain file writes | Each crate writes its own JSON/postcard file with its own temp/rename/checksum logic | Duplicated security/crash logic, inconsistent torn-tail/corruption policy, easy to miss fsync/lock/permission checks; rejected. |
| Embedded SQLite/redb/other DB | Use a transactional embedded database | New external crate (and C/unsafe build for SQLite), overkill for bounded local state, adds dependency/supply-chain and migration surface; rejected. |
| Snapshot-only for everything | Rewrite full state atomically on every mutation | Simple but O(state) per ledger operation and audit append; loses append-only journal/WAL semantics; acceptable only for bounded directory/mesh caches (chosen there), not for ledger/audit. |
| WAL-only, no snapshots | Replay entire history on every start | Unbounded startup time/disk; no compaction; rejected for ledger/audit. |
| Ledger wrapper type (`LedgerStore`) instead of optional backend on `Ledger` | Separate durable ledger type | Would duplicate the ledger API and force Coordinator to be generic or hold an enum; optional backend keeps `Coordinator::new(..., Ledger, ...)` and atomic validation/persist/apply inside `Ledger`. |
| Persist rate/abort buckets too | Serialize token buckets/abort budgets | Time-dependent, process-local abuse state; restart is operator-controlled and not a security boundary; adds complexity without closing a core state-loss gap. Explicit residual. |
| Replicated ledger/global pool | Network consensus/replication | Out of scope for local M6-B; requires identity/economics/consensus work; explicit residual. |

## Global non-goals and honest residuals for M6-B

- No new external crates; no `unsafe`; no wire/schema/ALPN/route changes; no new CLI commands
  (only additive `--state-dir` on `demo` and `serve`).
- Persistence is local and single-writer. It does not protect against disk loss, filesystem
  rollback of the whole state directory, a malicious same-user process (which can read/delete
  state files), a compromised host, or state-directory deletion. There is no replication,
  consensus, remote backup, or tamper-evident transparency log. Deleting `client.key` (or the
  whole state dir) yields a fresh starter grant for a new client identity; deleting state files
  can roll back local floors/ledger. Missing snapshots with non-empty higher-generation WALs
  fail closed, but deliberate deletion of all state files is indistinguishable from a fresh
  node.
- No global starter pool or Sybil resistance: persistent identities are opt-in and not
  hardware-bound.
- No rate/abort/connection/metrics persistence: `tensornet-iroh` abuse buckets, abort budgets,
  pool state, and metrics remain process-local and reset on restart. Remote peers can still
  cause snapshot writes by offering genuinely newer valid manifests/members/revocations (bounded
  by directory rate limits); coalescing/throttling remote-offer persistence is future work.
- `canary_probe` forced audits append records to a configured audit store; update its doc
  comment/CLI help accordingly.
- No audit wire RPC, auditor pool/bonds/two-auditor rule, external slashing, worker-attested
  traces, public randomness beacon/VRF, or llama.cpp/quantized replay tolerance (M6-A residuals
  remain). Forced canary probes append audit records to a configured audit store like any other
  forced audit.
- No automatic pruning of the ledger journal: snapshots include the full journal (bounded by
  `MAX_LEDGER_SNAPSHOT_BYTES`); a very large journal makes `compact()` fail closed with a
  persistence/size error rather than silently dropping history. Ledger replication/decay/
  journal pruning remains future work.
- No multi-mesh state: one `mesh.snapshot` per state directory; switching mesh id with the same
  state directory fails closed (`MeshIdMismatch`/state error) until the operator uses a fresh
  directory or removes the old mesh snapshot. Directory state pinned to a different node id
  fails closed similarly. Mesh invite rotation for the **same** node id is supported explicitly
  (`rotate_pinned_invite`); if the old invite revocation exists and rotating would push remote
  revocations over `MAX_MESH_REVOCATIONS`, rotation fails closed rather than dropping a
  revocation.
- No automatic migration of pre-M6-B state (none existed); unsupported snapshot/WAL versions
  fail closed. Corrupt state is never silently reset. A backward clock step can make a stored
  future-dated-but-in-skew manifest/member/revocation fail closed on restore (same as live
  verification); operator must fix the clock or use a fresh state dir.
- Audit store replay verification on load is envelope + canonical `audit_id` validation only;
  full replay is explicit (`verify_record`/`verify_all`) because a maximal record can cost
  work comparable to a generation and mismatch records are stored as evidence. Untrusted
  snapshot/WAL files are size-capped before allocation; callers still must protect the state
  directory and budget verification.
- No OS-level sandbox/keystore, privacy tiers, multi-mesh, partial billing, or native llama.cpp
  sharding; prior M5-B/M6 residuals remain.

## 1. `tensornet-store` crate

New workspace member `crates/tensornet-store` (`#![forbid(unsafe_code)]`, Apache-2.0, workspace
metadata). Dependencies: `blake3`, `thiserror`, `rustix` (workspace, `process` feature),
`libc` (workspace, Unix open flags). No serde dependency; payloads are opaque bytes. Dev tests
use std temp dirs only. Add member to root `Cargo.toml` and update `Cargo.lock` with cargo.

### 1.1 Constants and `StoreError`

Public constants:
- `STORE_LOCK_FILE = "LOCK"`;
- `SNAPSHOT_MAGIC: [u8; 4] = *b"TNSN"`, `SNAPSHOT_VERSION: u16 = 1`,
  `SNAPSHOT_HEADER_BYTES: usize = 60`,
  `SNAPSHOT_CHECKSUM_DOMAIN: &[u8] = b"tensornet.store.snapshot.v1"`;
- `WAL_MAGIC: [u8; 4] = *b"TNWL"`, `WAL_VERSION: u16 = 1`, `WAL_KIND_RECORD: u8 = 0`,
  `WAL_HEADER_BYTES: usize = 84`, `WAL_HEADER_CHECKSUM_DOMAIN: &[u8] =
  b"tensornet.store.wal.header.v1"`, `WAL_FRAME_CHECKSUM_DOMAIN: &[u8] =
  b"tensornet.store.wal.v1"`;
- `MAX_SNAPSHOT_PAYLOAD_BYTES: usize = 256 * 1024 * 1024`;
- `MAX_FILE_NAME_BYTES: usize = 128`.

```rust
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    Io { path: PathBuf, #[source] source: std::io::Error },
    InsecureDirectory { path: PathBuf, reason: String },
    InsecurePermissions { path: PathBuf, mode: u32 },
    WrongOwner { path: PathBuf, uid: u32, expected: u32 },
    NotRegularFile(PathBuf),
    Locked(PathBuf),
    AlreadyClaimed(String),
    InvalidName(String),
    Corrupt { path: PathBuf, offset: u64, reason: String },
    UnsupportedVersion { path: PathBuf, version: u16, expected: u16 },
    Sequence { path: PathBuf, expected: u64, found: u64 },
    TooLarge { path: PathBuf, limit: usize },
    AlreadyExists(PathBuf),
    WalNotReplayed(PathBuf),
    Poisoned(String),
    UnsupportedPlatform(&'static str),
}

impl StoreError {
    /// True for integrity/format/size failures that must fail closed.
    pub fn is_corruption(&self) -> bool {
        matches!(self, Self::Corrupt { .. } | Self::UnsupportedVersion { .. }
            | Self::Sequence { .. } | Self::TooLarge { .. })
    }
}
```

`StoreError` is not `Clone`/`PartialEq` (wraps `io::Error`); tests match variants/messages.
Domain mapping rule: `StoreError::is_corruption()` -> domain `Corrupt`; other store errors ->
domain `Persistence` (or `Store` wrapper in `DirectoryCacheError`/`AuditStoreError`).

### 1.2 `Store` (private directory + single-writer lock + snapshot claims)

- `Store::open(path: &Path) -> Result<Store, StoreError>`:
  - Use `fs::symlink_metadata(path)` first: a symlink (including symlink-to-dir or dangling
    symlink) is rejected with `InsecureDirectory`/`NotRegularFile`; a non-directory is
    rejected. If `NotFound`, create recursively with mode `0700` (Unix
    `DirBuilderExt::mode`), then re-stat the final path and reject symlinks/non-directories.
  - On Unix require the directory owned by `rustix::process::geteuid()` and mode with no
    group/other bits (`mode & 0o077 == 0`); otherwise `InsecureDirectory` with an actionable
    reason. On non-Unix skip owner/mode checks.
  - Open/create `LOCK` with `O_NOFOLLOW | O_NONBLOCK` (Unix), mode `0600`, read+write; reject
    symlink/non-regular/foreign owner/group-or-other permission bits on the opened handle.
    Call `File::try_lock()`; `TryLockError::WouldBlock` -> `Locked(lock_path)`,
    `TryLockError::Error(e)` -> `Io`. Keep the lock `File` in `Store` for its lifetime (drop
    releases the lock). `Store` is not `Clone`; callers share `Arc<Store>`. `Debug` prints only
    the directory path.
- `Store::path(&self) -> &Path`.
- `Store::claim(self: &Arc<Self>, name: &str) -> Result<ClaimGuard, StoreError>`:
  - Validate `name`; lock an internal `Mutex<BTreeSet<String>>`; if already claimed ->
    `AlreadyClaimed(name)`; else insert and return `ClaimGuard { store: Arc::clone(self),
    name }`. `ClaimGuard` is not `Clone`; `Drop` removes the name. Used by directory/mesh
    caches so two independent caches in one process cannot attach the same snapshot file.
- `Store::open_wal(self: &Arc<Self>, name: &str, max_record_bytes: usize, max_total_bytes:
  usize, first_seq: u64) -> Result<Wal, StoreError>`: validate `name` (1..=128 bytes, ASCII
  `[A-Za-z0-9._-]`, not `.`/`..`, no path separators), open/create file read+write with
  `O_NOFOLLOW|O_NONBLOCK`, mode `0600`, check regular/owner/no group-other bits on the opened
  handle; if the file was newly created (create_new succeeded), `sync_all` the directory;
  return `Wal` holding `Arc<Store>`, `first_seq`, `max_record_bytes`, `max_total_bytes`,
  `valid_len = file len`, `replayed = false`.
- `Store::create_wal(self: &Arc<Self>, name: &str, max_record_bytes: usize, max_total_bytes:
  usize, first_seq: u64) -> Result<Wal, StoreError>`: create a new file with `create_new(true)`
  and mode `0600`; if it already exists, open it with the same checks and accept only an
  **empty** file (orphan from a failed compaction); a non-empty existing file -> `Corrupt`
  ("new WAL already has data"). `sync_all` the directory after creation. Return `Wal` with
  `replayed = true` (empty).
- `Store::read_snapshot(&self, name: &str, max_payload_bytes: usize) -> Result<Option<SnapshotData>,
  StoreError>`: `None` if missing; reject symlink/non-regular/foreign owner/group-other bits;
  open with `O_NOFOLLOW|O_NONBLOCK`, compare opened `dev`/`ino` to `lstat` on Unix and re-check
  type/owner/permissions on the opened handle; use handle length; reject file size `>
  SNAPSHOT_HEADER_BYTES + min(max_payload_bytes, MAX_SNAPSHOT_PAYLOAD_BYTES)` with `TooLarge`;
  parse/validate the snapshot envelope (below); truncated/short file -> `Corrupt`; envelope
  `payload_len > max_payload_bytes` -> `TooLarge`; exact file length must equal `60 +
  payload_len`.
- `Store::write_snapshot(&self, name: &str, generation: u64, last_seq: u64, payload: &[u8]) ->
  Result<SnapshotWrite, StoreError>`: validate `name`; reject `payload.len() >
  MAX_SNAPSHOT_PAYLOAD_BYTES` with `TooLarge`; build envelope; write to a unique same-directory
  temp file (`.tmp-<pid>-<counter>-<nanos>`, `create_new`, mode `0600`, then
  `set_permissions(0600)` on the opened handle and check regular/owner/0600), `write_all`,
  `sync_all`, rename over `name`, then `sync_all` the directory. Atomic replace is Unix-only;
  on non-Unix `write_snapshot` returns `StoreError::UnsupportedPlatform` before writing.
  **Rename is the commit point**:
  - any error before rename -> remove temp, return `Err(StoreError)`; the previous snapshot is
    intact;
  - rename succeeds but directory `sync_all` fails -> return `Ok(SnapshotWrite::PublishedUnsynced
    { path, source })`; the new snapshot is visible/committed for process-crash recovery, only
    power-loss durability of the directory entry is uncertain;
  - success -> `Ok(SnapshotWrite::Durable)`.
  Callers must treat both `Ok` variants as committed and must not roll back/delete new WALs on
  `PublishedUnsynced`. `SnapshotWrite` has `is_durable()`.
- `Store::remove_file(&self, name: &str) -> Result<(), StoreError>`: validate name; remove file,
  `NotFound` -> `Ok(())`, other I/O -> `Io`.
- `Store::file_exists(&self, name: &str) -> Result<bool, StoreError>`: validate name;
  `symlink_metadata`; `NotFound` -> `Ok(false)`, other errors -> `Io`.
- `Store::file_len(&self, name: &str) -> Result<Option<u64>, StoreError>`: validate name;
  `symlink_metadata`; `NotFound` -> `Ok(None)`; reject symlink/non-regular; return length.
- `Store::list_files(&self) -> Result<Vec<String>, StoreError>`: list UTF-8 entry names in the
  state directory (skip `.tmp-*` and `LOCK`; non-UTF-8 names -> `Corrupt`); sorted; includes
  non-regular entries so callers fail closed via `file_len`/open. Callers filter exact decimal
  `ledger.<gen>.wal`/`audit.<gen>.wal` names (non-decimal/overflow names are ignored as
  unrelated; decimal overflow -> `Corrupt`), ignore unrelated files, and treat `file_len`
  errors (e.g. a directory named `ledger.1.wal`) as fail-closed.

### 1.3 Snapshot envelope

```text
offset  size  field
0       4     magic "TNSN"
4       2     version u16 BE (1)
6       2     reserved u16 BE (0)
8       8     generation u64 BE
16      8     last_seq u64 BE
24      4     payload_len u32 BE
28      32    checksum = BLAKE3("tensornet.store.snapshot.v1" || header[0..28] || payload)
60      N     payload
```

`SnapshotData { generation: u64, last_seq: u64, payload: Vec<u8> }`.
`SnapshotWrite { Durable, PublishedUnsynced { path: PathBuf, source: io::Error } }`.
Reject bad magic/version/reserved/checksum/length with `Corrupt`/`UnsupportedVersion`; exact
file length must equal `60 + payload_len` (no trailing bytes). `read_snapshot` checks
`payload_len <= max_payload_bytes` before allocating/reading payload.

### 1.4 `Wal` (checksummed framed append-only log)

```text
offset  size  field
0       4     magic "TNWL"
4       2     version u16 BE (1)
6       1     kind u8 (0)
7       1     reserved u8 (0)
8       8     seq u64 BE
16      4     payload_len u32 BE
20      32    header_checksum = BLAKE3("tensornet.store.wal.header.v1" || header[0..20])
52      32    frame_checksum = BLAKE3("tensornet.store.wal.v1" || header[0..52] || payload)
84      N     payload
```

- `Wal` fields: `store: Arc<Store>`, `path`, `file`, `max_record_bytes`, `max_total_bytes`,
  `first_seq`, `next_seq`, `valid_len`, `replayed`, `poisoned`.
- `Wal::replay(&mut self) -> Result<WalReplay, StoreError>`:
  - Check file length `<= max_total_bytes` (else `TooLarge`, fail closed).
  - Reads from offset 0; `expected_seq = first_seq`.
  - Clean EOF at a frame boundary -> done.
  - Fewer than `WAL_HEADER_BYTES` (84) bytes remaining -> **torn tail**: truncate the file to
    the last valid offset, `sync_all`, return records with `torn_tail_bytes = old_len -
    valid_len`; set `next_seq = expected_seq`, `valid_len = last valid offset`, `replayed =
    true`.
  - Full header with bad magic/version/reserved/`kind != WAL_KIND_RECORD`/header checksum, or
    `payload_len > max_record_bytes` -> fail closed (`Corrupt`/`UnsupportedVersion`/`TooLarge`);
    do not truncate/rewrite. A complete zero-filled header left by a filesystem extending
    length without data fails the header checksum and is `Corrupt` (fail closed).
  - Header valid but declared payload bytes missing (`offset.checked_add(84).and_then(|v|
    v.checked_add(u64::from(payload_len))) > Some(file_len)`; use checked arithmetic) ->
    **torn tail**: truncate to frame start, `sync_all`, return prior records with
    `torn_tail_bytes`; set `next_seq = expected_seq`, `valid_len = frame start`, `replayed =
    true`.
  - Read payload; verify `frame_checksum` (mismatch -> `Corrupt`), then `seq == expected_seq`
    (mismatch -> `Sequence`); `expected_seq = expected_seq.checked_add(1).ok_or(Corrupt
    "sequence overflow")`.
  - Each valid record -> `WalRecord { seq, payload }`.
  - `WalReplay { records: Vec<WalRecord>, torn_tail_bytes: u64 }`. Replay is idempotent
    (resets expected sequence to `first_seq`). Torn-tail truncation is recovery and may modify
    the file before the caller's semantic validation; corruption (checksum/sequence/format)
    never modifies the file.
- `Wal::append(&mut self, payload: &[u8]) -> Result<u64, StoreError>`:
  - Requires `replayed` (else `WalNotReplayed`), not `poisoned`, `payload.len() <=
    max_record_bytes` (else `TooLarge`), `next_seq` not `u64::MAX` (else `Corrupt` "sequence
    overflow"), and checked `valid_len + 84 + payload.len() <= max_total_bytes` (else
    `TooLarge`; callers compact before this). `max_total_bytes` includes frame headers.
  - Build frame with `seq = next_seq`; seek to `valid_len`; `write_all`; `sync_all`.
  - On write/sync error: attempt `set_len(valid_len)` + `sync_all`; if rollback succeeds return
    the original `Io` error and leave `valid_len`/`next_seq` unchanged; if rollback fails set
    `poisoned = true` and return `Poisoned`/`Io`. On success update `valid_len`, `next_seq += 1`,
    return `seq`.
- `Wal::next_seq(&self) -> u64`, `Wal::path(&self) -> &Path`, `Wal::valid_len(&self) -> u64`.

### 1.5 Store tests

- `open_creates_private_dir_and_locks_exclusively`: new dir mode `0700`; second `Store::open`
  same dir -> `Locked`; drop first -> second succeeds; lock file mode `0600`; symlink-to-dir
  and dangling symlink rejected.
- `rejects_insecure_dirs_files_symlinks_and_non_regular`: dir mode `0755`/`0777` rejected;
  lock/WAL/snapshot mode `0644` rejected; symlink lock/WAL/snapshot rejected; directory at
  snapshot path fails write; FIFO (created via `mkfifo` command, fallback `UnixListener::bind`
  socket file) rejected without blocking; foreign-owner test gated to `euid == 0` (or omitted
  as non-root).
- `snapshot_roundtrip_tamper_and_commit_point`: write/read generation/last_seq/payload; tamper
  magic/version/reserved/generation/last_seq/length/checksum/payload/trailing byte -> error;
  oversized payload/file -> `TooLarge`; missing -> `None`; atomic overwrite leaves no temp
  files; error before rename (target is a directory) leaves previous snapshot intact; private
  helper test with failing directory sync returns `PublishedUnsynced` and target contains new
  snapshot.
- `wal_append_replay_sequence_and_limits`: append 3 records, replay returns exact seq/payload;
  reopen and replay; wrong `first_seq` -> `Sequence`; append before replay -> `WalNotReplayed`;
  payload over cap -> `TooLarge`; total WAL over cap -> `TooLarge`; `create_wal` existing empty
  accepted, non-empty rejected; sequence `u64::MAX` overflow -> `Corrupt`.
- `wal_torn_tail_is_truncated_but_corruption_fails_closed`: truncate header/payload at every
  boundary -> replay returns prior records, truncates file, reports `torn_tail_bytes`, next
  append continues at next seq; flip every byte of a **middle** frame header (especially
  `payload_len`) and payload/checksum -> `Corrupt`/`UnsupportedVersion`/`TooLarge` and file
  unchanged; bad magic/version/oversized length -> error; sequence gap -> `Sequence`.
- `failed_write_with_successful_rollback_preserves_wal` and
  `failed_write_with_failed_rollback_poisons_wal` (test-only fault hook or closed handle):
  append failure with successful rollback leaves the file at previous valid length and next
  append works; failed rollback poisons the WAL so further appends are refused.
- `claims_and_file_listing`: `Store::claim` same name twice -> `AlreadyClaimed`; dropping guard
  releases; `list_files`/`file_len` skip temp/lock, report sizes, include unrelated files and a
  directory named `ledger.1.wal` (whose `file_len` fails closed); names validated (empty, `.`,
  `..`, slash, backslash, NUL, >128 bytes rejected).

## 2. Durable ledger (`tensornet-ledger`)

Add dependency `tensornet-store` (workspace path) and `serde` (workspace) to
`tensornet-ledger`; `JournalEntry` and `Account` derive `Serialize, Deserialize` (keep existing
derives/ordering). `Ledger` gains `persistence: Option<LedgerPersistence>`; `Default` may be
derived (all fields default to empty/`None`) and `Debug` is implemented manually (`Debug` shows
account count, journal length, slashed total, and `persistent: bool`; no secrets).

### 2.1 Persistence format and limits

- Snapshot file `ledger.snapshot`; WAL files `ledger.<generation>.wal`.
- `LEDGER_SNAPSHOT_SCHEMA_V1 = 1`, `LEDGER_WAL_SCHEMA_V1 = 1`.
- `MAX_LEDGER_SNAPSHOT_BYTES = 256 * 1024 * 1024`, `MAX_LEDGER_WAL_RECORD_BYTES = 4 * 1024 *
  1024` (caps the encoded `LedgerWalRecord`, not raw entries), `MAX_LEDGER_WAL_BYTES = 16 *
  1024 * 1024` (total WAL cap passed to `Store::open_wal`/`create_wal`).
- `LEDGER_COMPACT_RECORDS_THRESHOLD = 128`, `LEDGER_COMPACT_BYTES_THRESHOLD = 64 * 1024`
  (64 KiB of WAL payload bytes since the last snapshot).
- `LedgerSnapshot { schema: u16, journal: Vec<JournalEntry>, slashed_total: u64 }` encoded with
  `tensornet_core::codec::encode`; snapshot envelope `last_seq` = last WAL sequence included.
- `LedgerWalRecord { schema: u16, entries: Vec<JournalEntry> }` encoded with `codec::encode`;
  one WAL record per public mutation (single entry for grant/earn/spend/lock/unlock/slash; two
  entries `[Spend, Earn]` for `settle_work`; `[Spend(total), Earn...]` for
  `settle_work_batch`). `entries` must be non-empty.
- Generation rule: snapshot generation `G` with `last_seq = S` pairs with WAL
  `ledger.G.wal` whose first sequence is `S + 1` (checked add; `S == u64::MAX` -> `Corrupt`).
  No snapshot -> generation 0, `last_seq = 0`, WAL `ledger.0.wal` first sequence 1.

### 2.2 API and semantics

- `Ledger::open(store: Arc<Store>) -> Result<Ledger, LedgerError>`:
  - Claim `"ledger.snapshot"` via `store.claim` (`AlreadyClaimed` -> `Persistence`); hold the
    guard in persistence so two ledgers on one `Arc<Store>` cannot write the same WAL.
  - Read `ledger.snapshot` (`MAX_LEDGER_SNAPSHOT_BYTES`); if present decode/validate schema and
    replay `journal` into a fresh in-memory ledger using checked entry application; verify
    `slashed_total` equals the replayed value; otherwise `LedgerError::Corrupt`.
  - Missing snapshot: inspect `store.list_files()` for exact decimal `ledger.<gen>.wal` names
    (unrelated files ignored; decimal overflow -> `Corrupt`; `file_len` errors fail closed); if
    any non-empty WAL with generation > 0 exists -> `LedgerError::Corrupt("snapshot missing but
    higher-generation WAL exists")` (fail closed, no silent rollback); empty higher-generation
    orphan WALs are tolerated/ignored. If `ledger.0.wal` exists, replay it.
  - Snapshot present generation `G`: if any non-empty `ledger.<gen>.wal` with `gen > G` exists
    -> `Corrupt` (orphan empty higher-gen WAL tolerated/ignored).
  - Open `ledger.<generation>.wal` with `first_seq = last_seq.checked_add(1).ok_or(Corrupt)`,
    `max_record_bytes = MAX_LEDGER_WAL_RECORD_BYTES`, `max_total_bytes = MAX_LEDGER_WAL_BYTES`,
    `replay()`; decode each record (`schema`, non-empty `entries`), apply entries with checked
    validation; any decode/semantic error -> `LedgerError::Corrupt`; store errors map via
    `StoreError::is_corruption()` -> `Corrupt`, else `Persistence`.
  - Attach `LedgerPersistence { store, wal, generation, wal_records, wal_bytes }`; counters
    include replayed records/bytes since the snapshot. If counters meet/exceed compaction
    thresholds, call `compact()` before returning; compaction failure fails open.
  - `journal()` returns snapshot journal + WAL entries in order.
- `Ledger::compact(&mut self) -> Result<(), LedgerError>`:
  - No persistence -> `Ok(())`.
  - `last_seq = wal.next_seq().checked_sub(1).ok_or(Corrupt)`; `new_gen =
    generation.checked_add(1).ok_or(Corrupt)`; create new WAL `ledger.<new_gen>.wal` with
    `first_seq = last_seq.checked_add(1).ok_or(Corrupt)` (empty/orphan-empty accepted); encode
    `LedgerSnapshot` from current journal + `slashed_total` (encode error -> `Persistence`);
    `write_snapshot` with `new_gen`, `last_seq`:
    - `Err` before rename -> remove new WAL best-effort, return mapped error; old WAL/generation
      unchanged;
    - `Ok(Durable)` or `Ok(PublishedUnsynced)` -> snapshot is committed; swap `wal`/`generation`,
      reset counters, remove old WAL best-effort.
- `Ledger::is_persistent(&self) -> bool`.
- Every public mutation (`grant_starter`, `earn`, `spend`, `settle_work`,
  `settle_work_batch`, `lock_stake`, `unlock_stake`, `slash`) validates all preconditions
  first, then if persistent:
  - if `wal_records >= LEDGER_COMPACT_RECORDS_THRESHOLD` or `wal_bytes + encoded_len >
    LEDGER_COMPACT_BYTES_THRESHOLD`, call `compact()` first; failure returns error with no
    in-memory mutation;
  - encode one `LedgerWalRecord` and append it (fsync) **before** applying entries in memory;
    if append fails, no in-memory mutation and the existing `LedgerError` is returned. After a
    successful append, applying validated entries cannot fail; update counters.
  - Failed operations (zero amount, insufficient credits, overflow, self-settlement, duplicate
    starter, over-unlock/over-slash) append nothing and leave memory/disk unchanged.
- `settle_work`/`settle_work_batch` remain atomic: one WAL record contains all entries; a torn
  record is truncated on recovery, so either all entries apply or none.
- `LedgerError` gains:
  - `Persistence(String)` — store I/O/lock/permission/name/poisoned errors and encode failures;
  - `Corrupt(String)` — snapshot/WAL decode, schema, sequence, size, or semantic replay failure.
  Existing variants/order/messages unchanged. `NodeError::Ledger` already wraps `LedgerError`.
- `Ledger::new()`/`Default` remain in-memory (no persistence); existing tests unchanged.
- `Ledger` remains `Send`; `Coordinator` continues to hold `Mutex<Ledger>` and requires no
  signature change.

### 2.3 Ledger tests

- `persistent_ledger_roundtrips_accounts_journal_and_slash`: grant, earn, spend, lock, slash,
  unlock, settle, batch settle; drop; reopen same store; accounts/journal/slashed_total equal;
  starter grant again -> `StarterAlreadyGranted`; reopen again unchanged.
- `failed_mutations_are_not_persisted`: insufficient credits, overflow, zero, self-settlement,
  over-unlock, over-slash, duplicate starter; reopen shows no extra journal entries/accounts.
- `batch_settlement_is_one_atomic_wal_record`: append batch; reopen; exact journal order;
  simulate torn tail by truncating the last WAL record -> reopen shows state before batch (no
  half-applied Spend/Earn).
- `compact_rotates_generation_and_reopen_matches`: mutate, compact, mutate more, reopen; state
  matches; old WAL removed; snapshot generation/last_seq advanced; crash simulation: snapshot
  written but old WAL still present -> loader uses new generation and ignores old; orphan empty
  new WAL before snapshot -> loader uses old generation and next compact reuses orphan;
  post-rename `PublishedUnsynced` treated as committed (store helper test + caller logic).
- `automatic_compaction_bounds_wal`: perform `LEDGER_COMPACT_RECORDS_THRESHOLD + 1` mutations;
  snapshot exists, WAL generation advanced, WAL size bounded, reopen matches; also test byte
  threshold with large batch records.
- `corrupt_snapshot_and_wal_fail_closed`: tamper snapshot checksum/version/payload; tamper WAL
  header/frame checksum/magic/sequence; invalid schema/empty entries/semantic invalid entries
  (e.g. Spend without credits) -> `Corrupt`/`Persistence`, never silently reset; corruption
  leaves file unchanged; missing snapshot with non-empty higher-gen WAL -> `Corrupt`; sequence
  `u64::MAX`/`last_seq = u64::MAX` -> `Corrupt` without panic.
- `locked_store_is_rejected`: second `Store::open` same dir -> `Locked`; `Ledger::open` on a
  store whose lock is held fails at `Store::open` (CLI-level).
- `coordinator_settlement_persists_across_restart` (in `tensornet-node` tests): run a mock chat
  with `Ledger::open`, drop coordinator, reopen ledger, balances/journal reflect settlement;
  starter grant not duplicated; audit slash persists.

## 3. Durable audit record store (`tensornet-audit`)

Add dependency `tensornet-store` and `hex` (workspace) to `tensornet-audit`. New module
`store.rs`, re-exported from crate root.

### 3.1 Config and errors

```rust
pub const AUDIT_STORE_SCHEMA_V1: u16 = 1;
pub const DEFAULT_AUDIT_STORE_MAX_RECORDS: usize = 256;
pub const DEFAULT_AUDIT_STORE_MAX_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_AUDIT_STORE_RECORDS: usize = 4096;
pub const MAX_AUDIT_STORE_BYTES: usize = 256 * 1024 * 1024 - 64; // leaves snapshot envelope overhead
pub const MAX_AUDIT_STORE_RECORD_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_AUDIT_WAL_RECORD_BYTES: usize = MAX_AUDIT_STORE_RECORD_BYTES + 64;
pub const MAX_AUDIT_WAL_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_AUDIT_COMPACT_RECORDS: usize = 64;
pub const DEFAULT_AUDIT_COMPACT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditStoreConfig {
    pub max_records: usize,
    pub max_bytes: usize,
    pub compact_records: usize,
    pub compact_bytes: usize,
}
impl Default for AuditStoreConfig { /* 256, 64 MiB, 64, 16 MiB */ }
impl AuditStoreConfig {
    pub fn validate(&self) -> Result<(), AuditStoreError>;
    // max_records 1..=MAX_AUDIT_STORE_RECORDS; max_bytes 1..=MAX_AUDIT_STORE_BYTES;
    // compact_records 1..=MAX_AUDIT_STORE_RECORDS; compact_bytes 1..=MAX_AUDIT_WAL_BYTES
    //   - MAX_AUDIT_WAL_RECORD_BYTES - WAL_HEADER_BYTES
}

#[derive(Debug, thiserror::Error)]
pub enum AuditStoreError {
    Config(String),
    Store(#[from] StoreError),
    Audit(#[from] AuditError),
    Encode(String),
    RecordTooLarge { size: usize, limit: usize },
    Corrupt(String),
    NotFound(Digest),
}
```

### 3.2 Format and semantics

- Files: `audit.snapshot`, `audit.<generation>.wal`; snapshot payload
  `AuditSnapshot { schema: u16, records: Vec<AuditRecord> }` in insertion order (oldest first);
  WAL payload `AuditWalRecord { schema: u16, record: AuditRecord }`; generation rule identical
  to ledger (snapshot `G`/`last_seq = S` pairs with WAL `G` first sequence `S + 1`; no snapshot
  -> gen 0/last_seq 0/WAL 0 first seq 1; checked adds).
- `AuditStore::open(store: Arc<Store>, config: AuditStoreConfig) -> Result<AuditStore,
  AuditStoreError>`:
  - Validate config. Claim `"audit.snapshot"` via `store.claim` (`AlreadyClaimed` ->
    `AuditStoreError::Store`); hold the guard in persistence. Read `audit.snapshot` with the
    **global** cap `MAX_SNAPSHOT_PAYLOAD_BYTES`
    independent of the current `config.max_bytes` (so shrinking config can load and evict);
    decode/validate schema; for
    each record: `record.validate()`, compute `audit_id()`, encode size `<= min(config.max_bytes,
    MAX_AUDIT_STORE_RECORD_BYTES)` (a stored record larger than current `max_bytes` ->
    `Corrupt("stored audit record exceeds configured max_bytes")`), unique id (duplicate in
    snapshot -> `Corrupt`), insert in order, track `total_bytes`.
  - Missing snapshot: inspect `store.list_files()` for exact decimal `audit.<gen>.wal` names
    (unrelated files ignored; decimal overflow -> `Corrupt`; `file_len` errors fail closed);
    any non-empty WAL with generation > 0 -> `Corrupt("snapshot missing but higher-generation
    WAL exists")`; empty higher-gen orphans tolerated; `audit.0.wal` replayed if present.
    Snapshot gen `G`: non-empty higher-gen WAL -> `Corrupt`; empty orphan tolerated.
  - Open/replay WAL with `first_seq = last_seq.checked_add(1).ok_or(Corrupt)`,
    `max_record_bytes = MAX_AUDIT_WAL_RECORD_BYTES`, `max_total_bytes = MAX_AUDIT_WAL_BYTES`;
    decode/validate each `AuditWalRecord`; duplicate id with identical record -> skip the value
    but refresh its FIFO position (move to back) so re-appended records match live order;
    different record with same id -> `Corrupt`; insert; track bytes; count WAL records/bytes.
  - Enforce retention cap deterministically: while `len > max_records` or `total_bytes >
    max_bytes`, evict oldest (front) records. If eviction occurred during load, or replayed WAL
    records/bytes meet/exceed `compact_records`/`compact_bytes`, compact to persist the capped
    state; compaction failure fails open.
  - `AuditStore` fields: `store: Arc<Store>`, `config`, `generation`, `wal`, `records:
    BTreeMap<Digest, AuditRecord>`, `order: VecDeque<Digest>`, `total_bytes`, `wal_records`,
    `wal_bytes`. `Debug` shows count/bytes/generation only.
- `AuditStore::append(&mut self, record: &AuditRecord) -> Result<Digest, AuditStoreError>`:
  - `record.validate()?`; `id = record.audit_id()?`; `encoded = codec::encode(record)` (encode
    error -> `Encode`); if `encoded.len() > min(config.max_bytes, MAX_AUDIT_STORE_RECORD_BYTES)`
    -> `RecordTooLarge`.
  - If `id` exists: identical record -> `Ok(id)` (dedupe, no WAL write); different record ->
    `Corrupt("audit id collision")`.
  - Encode `AuditWalRecord` (encode error -> `Encode`); let `wal_payload_len = encoded.len()`.
    **Compact before appending** if `wal_records >= config.compact_records` or `wal_bytes +
    wal_payload_len > config.compact_bytes` or `wal_bytes + wal_payload_len >
    MAX_AUDIT_WAL_BYTES`; if compaction fails return the error with no memory/WAL change.
    Append to WAL (fsync) before mutating memory; on append error no memory change. Insert
    map/order, add `encoded.len()` to `total_bytes`, increment `wal_records`/`wal_bytes` by
    `wal_payload_len`; evict oldest while over `max_records`/`max_bytes` (the new record fits
    because its size `<= max_bytes`; if `max_bytes` is smaller than a record, `RecordTooLarge`
    already rejected). **Do not compact on every eviction**: evicted records remain in WAL until
    the next threshold/load compaction; load replay deterministically re-evicts them.
- `AuditStore::compact(&mut self) -> Result<(), AuditStoreError>`: same generation rotation as
  ledger: `last_seq = wal.next_seq().checked_sub(1).ok_or(Corrupt)`, new gen checked add, create
  new WAL first seq `last_seq + 1`, encode/write `AuditSnapshot` with current records in order
  (`SnapshotWrite` both `Ok` variants committed; `Err` before rename removes new WAL and keeps
  old generation), swap, reset `wal_records`/`wal_bytes`, remove old WAL best-effort.
- Query/export:
  - `len()`, `is_empty()`, `total_bytes()`, `config()`, `generation()`.
  - `get(&self, id: &Digest) -> Option<&AuditRecord>`.
  - `ids(&self) -> Vec<Digest>` (insertion order), `records(&self) -> impl Iterator<Item =
    &AuditRecord>` (insertion order), `export(&self) -> Vec<AuditRecord>` (clone, insertion
    order).
  - `async fn verify_record(&self, id: &Digest, verifier: &dyn ReplayVerifier) ->
    Result<ReplayReport, AuditStoreError>` (`NotFound` if absent; verifier error ->
    `AuditStoreError::Audit`).
  - `async fn verify_all(&self, verifier: &dyn ReplayVerifier) -> Vec<(Digest,
    Result<ReplayReport, AuditError>)>` in insertion order.
- Load validates envelopes + canonical ids only; it does not replay compute (mismatch records
  are evidence and replay can be expensive). `verify_record`/`verify_all` are explicit.

### 3.3 Coordinator integration

- `Coordinator` gains `audit_store: Option<Mutex<AuditStore>>` (default `None`) and
  `pub fn with_audit_store(mut self, store: AuditStore) -> Self`.
- In `audit_completion`, after `record.validate()` and **before** `self.replay.verify(&record)`:
  if a store is configured, lock it and `append(&record)`; lock poison or append error ->
  `NodeError::AuditStore(String)` (no replay, no slash, no settlement). This persists evidence
  for verified, unavailable, and mismatch records; invalid records/seed/selection failures are
  not persisted; unselected completions build no record and store nothing. Forced canary probes
  go through the same path and append records when a store is configured.
- `NodeError` gains `AuditStore(String)`; gateway maps it to HTTP 500 `audit_store_error` with
  a fixed sanitized message (no local paths); CLI help points at `--state-dir` permissions/
  disk space/corruption. Existing `NodeError::Audit` mapping unchanged. Gateway also sanitizes
  `NodeError::Ledger(LedgerError::Persistence(_) | LedgerError::Corrupt(_))` to fixed messages
  so state paths are not disclosed over HTTP.
- Streaming guard behavior unchanged: if the consumer disconnects before audit completes, the
  future is dropped and no settlement occurs; a record appended before cancellation may remain
  as evidence.

### 3.4 Audit store tests

- `audit_store_roundtrips_dedupes_and_queries`: append valid mock record; `len/get/ids/records/
  export`; duplicate append returns same id and does not grow WAL/snapshot; reopen same store
  returns identical record/order; `verify_record` returns `WholeMock`; `verify_all` reports
  per-record results.
- `audit_store_enforces_record_and_byte_caps_with_fifo_eviction`: small config (e.g. 2 records
  or byte cap fitting 2 records, compact thresholds high); append 3; oldest evicted, newest
  retained; reopen matches; oversized record -> `RecordTooLarge`; invalid config -> `Config`;
  snapshot generation unchanged until compaction threshold.
- `audit_store_compacts_on_threshold_not_every_eviction`: config `max_records = 2`,
  `compact_records = 4`; append 4 records (generation unchanged, evictions happen in memory);
  the 5th append compacts before writing (generation advances); snapshot contains retained
  records; WAL bounded; reopen matches.
- `audit_store_config_shrink_evicts_and_compacts`: write with large config, reopen with small
  `max_bytes`/`max_records`; snapshot read with global cap succeeds, oldest evicted, snapshot
  compacted; a single stored record larger than new `max_bytes` -> `Corrupt`.
- `audit_store_persists_mismatch_evidence_and_reports_verify_error`: store a record whose
  output/receipt is tampered (valid envelope, replay mismatch); reopen succeeds; `verify_record`
  returns `AuditError::Mismatch`/`ReplayMismatch`; `verify_all` reports it without failing load.
- `audit_store_corruption_torn_tail_and_overflow`: truncate last WAL record -> reopen recovers
  prior records; tamper header/frame checksum/magic/sequence/snapshot payload/schema/duplicate
  id -> `Corrupt`/`Store`; invalid stored record envelope -> `Corrupt`; unsupported schema ->
  `Corrupt`; missing snapshot with non-empty higher-gen WAL -> `Corrupt`; `last_seq = u64::MAX`
  / `seq = u64::MAX` -> `Corrupt` without panic.
- `audit_store_compaction_generation_rotation`: append, compact, append, reopen; old WAL
  removed; crash simulation (new snapshot + old WAL; orphan empty new WAL) matches ledger rules;
  post-rename `PublishedUnsynced` treated as committed.
- `coordinator_persists_audit_records_before_settlement` (node tests): selected mock chat with
  `AuditStore` stores record and settles; reopen store after dropping coordinator; record
  present and verifies; unselected (bps 0) stores nothing; `AuditStore` failure path returns
  `NodeError::AuditStore` and does not settle (config `max_records = 1`, `compact_records = 1`;
  after opening store create a directory at `audit.snapshot` path, then append a second record
  -> eviction triggers compaction -> snapshot write fails -> error; no settlement).
- `audit_store_and_ledger_persistence_errors_are_sanitized`: 500 `audit_store_error` with fixed
  message not containing a state path; ledger `Persistence`/`Corrupt` sanitized (other ledger
  errors unchanged); existing audit 502 tests unchanged.

## 4. Durable directory and mesh anti-rollback state (`tensornet-net`, `tensornet-iroh`)

Add dependency `tensornet-store` to `tensornet-net`; `tensornet-iroh` adds `tensornet-store`
(workspace path) for `Arc<Store>` in new constructors. Re-export new types/constants from
`tensornet-net/src/lib.rs`: `DirectoryCacheState`, `DirectoryCacheError`,
`DIRECTORY_CACHE_SCHEMA_V1`, `MAX_DIRECTORY_SNAPSHOT_BYTES`, `MeshDirectoryCacheState`,
`MESH_CACHE_SCHEMA_V1`, `MAX_MESH_SNAPSHOT_BYTES`. Re-export `DirectoryCacheHandle` from
`tensornet-iroh` root next to `MeshCacheHandle`.

### 4.1 Manifest/revocation signature helpers

- Add `SignedNodeManifest::verify_signature(&self) -> Result<(), ManifestError>`: validates
  manifest fields and Ed25519 signature without time checks (existing `verify_at` keeps its
  current order/time behavior).
- Add `MeshMember::verify_signature(&self, expected_mesh: MeshId) -> Result<(), MeshError>`:
  `validate_structure(expected_mesh)`, `invite.verify_signature()`,
  `manifest.verify_signature()` (no time checks).
- Add `ManifestError::Persistence(String)`, `RevocationError::Persistence(String)`,
  `MeshError::Persistence(String)`, `MeshError::InvalidState(String)`; add
  `is_persistence(&self) -> bool` helpers on `ManifestError`, `RevocationError`, `MeshError`.
  Existing variants/messages unchanged.

### 4.2 `DirectoryCache` persistence

- `DirectoryCacheState { schema: u16, pinned_node: Option<NodeId>, manifests:
  Vec<SignedNodeManifest>, revocations: Vec<SignedRevocation> }` (serde, Clone, Debug,
  PartialEq, Eq); `DIRECTORY_CACHE_SCHEMA_V1 = 1`; `MAX_DIRECTORY_SNAPSHOT_BYTES = 32 * 1024 *
  1024`; snapshot file `directory.snapshot` (generation 0, last_seq 0).
- `DirectoryCache` gains `store: Option<Arc<Store>>` and `claim: Option<Arc<ClaimGuard>>`;
  `Default` manual (both None); `Clone` is manual and produces a **detached in-memory
  snapshot** (`store: None`, `claim: None`) so clones cannot bypass `Store::claim`; internal
  rollback uses a private `clone_attached` preserving store/claim. `Debug` is manual and
  includes store presence/path; `ClaimGuard` has redacted `Debug`.
- `DirectoryCacheError`:
  `Store(#[from] StoreError)`, `Manifest(#[from] ManifestError)`, `Revocation(#[from]
  RevocationError)`, `InvalidState(String)`, `Encode(String)`.
- `DirectoryCache::snapshot_state(&self) -> DirectoryCacheState` (maps sorted by node id).
- `DirectoryCache::from_state(state: DirectoryCacheState, now_unix_ms: u64) ->
  Result<DirectoryCache, DirectoryCacheError>`:
  - schema check; counts `manifests <= MAX_DIRECTORY_MANIFESTS + 1`, `revocations <=
    MAX_DIRECTORY_REVOCATIONS + 1`; unique node ids per map.
  - each manifest: `verify_signature()`, reject `issued_unix_ms > now.saturating_add(
    MAX_MANIFEST_CLOCK_SKEW_MS)` (`NotYetValid`); **expired manifests are allowed and retained
    as freshness floor**.
  - each revocation: `verify_at(now)` (future skew rejected; permanent).
  - reject any manifest whose node id is revoked; reject duplicate/conflicting entries.
  - pinned-node accounting: if `pinned_node` is `Some` and present in a map, that entry is the
    pinned slot; remote counts must be `<= MAX_DIRECTORY_MANIFESTS` / `<=
    MAX_DIRECTORY_REVOCATIONS`; if pinned node absent, all entries are remote and must fit.
  - return cache with `store: None`, `claim: None`.
- `DirectoryCache::load(store: Arc<Store>, now_unix_ms: u64) -> Result<DirectoryCache,
  DirectoryCacheError>`: claim `directory.snapshot` first, read it once
  (`MAX_DIRECTORY_SNAPSHOT_BYTES`), then decode/`from_state`; missing -> empty cache attached;
  present -> validated cache attached (no overwrite). Claim/read/invalid-state errors drop the
  claim. Claim conflict in `load` returns `DirectoryCacheError::Store(StoreError::AlreadyClaimed)`;
  `attach_store` maps it to `InvalidState`. Corrupt/decode/validation errors fail closed.
- `DirectoryCache::attach_store(&mut self, store: Arc<Store>) -> Result<(), DirectoryCacheError>`:
  - if already attached to the same `Arc<Store>` (`Arc::ptr_eq`) -> `Ok`; different store ->
    `InvalidState`;
  - claim `"directory.snapshot"` via `store.claim` (already claimed -> `InvalidState`);
  - if snapshot exists: read/validate it; if its state differs from `self.snapshot_state()` ->
    `InvalidState("directory snapshot already exists; load it instead of attaching an
    in-memory cache")` (never overwrite); if equal -> attach claim/store, `Ok`;
  - if snapshot missing: attach; if cache state is non-empty, persist current state; if empty,
    attach without writing (first mutation persists);
  - on **any** error after `store.claim` (snapshot read/compare or persist), drop the claim
    guard and leave `store`/`claim` unset.
- `DirectoryCache::persist(&self) -> Result<(), DirectoryCacheError>`: encode `snapshot_state`
  with `codec::encode` (error -> `Encode`); reject `bytes.len() > MAX_DIRECTORY_SNAPSHOT_BYTES`
  with `Encode` before `write_snapshot` (an attached cache can never persist state that
  `load`/`attach_store` reject); `store.write_snapshot("directory.snapshot", 0, 0, &bytes)`;
  both `SnapshotWrite` `Ok` variants are committed (no rollback); `Err` before rename -> `Store`;
  no store -> `Ok(())`.
- `DirectoryCache::pinned_node(&self) -> Option<NodeId>`.
- `DirectoryCache::cached_manifest(&self, node_id: NodeId) -> Option<&SignedNodeManifest>`.
- Mutations:
  - `pin_node(&mut self, node_id: NodeId) -> Result<(), DirectoryCacheError>`: first-wins as
    before; if changed and persistent, persist; on failure rollback and return error.
  - `observe_manifest`/`observe_revocation` keep their existing error types; add
    `ManifestError::Persistence`/`RevocationError::Persistence`. Clone state before mutation;
    if state changed, persist; on failure restore previous state and return `Persistence`.
    No persist on `Unchanged`/`Stale`/`Revoked`/`CapacityReached` unless state actually changed
    (revocation capacity can remove a manifest). `DirectoryCacheError::Store`/`Encode` map to
    `Persistence`; `SnapshotWrite::PublishedUnsynced` is committed (no rollback).
  - `merge_records(&mut self, view, now) -> Result<(), DirectoryCacheError>`: apply
    revocations-before-manifests using internal non-persisting helpers (per-record errors still
    ignored); if state changed, persist once; on failure rollback and return error. Existing
    callers/tests update to handle the `Result` (including `directory.rs` tests and
    `server.rs`/`client.rs`).
- `DirectoryCache` internal helpers `observe_manifest_inner`/`observe_revocation_inner` avoid
  nested persistence.

### 4.3 `MeshDirectoryCache` persistence

- `MeshDirectoryCacheState { schema: u16, mesh_id: MeshId, members: Vec<MeshMember>,
  revocations: Vec<SignedMeshRevocation>, tombstones: Vec<MeshRevocationSubject>,
  pinned_node: Option<NodeId>, pinned_invite: Option<[u8; 16]> }`; `MESH_CACHE_SCHEMA_V1 = 1`;
  `MAX_MESH_SNAPSHOT_BYTES = 32 * 1024 * 1024`; snapshot file `mesh.snapshot` (generation 0,
  last_seq 0).
- `MeshDirectoryCache` gains `store: Option<Arc<Store>>` and `claim: Option<Arc<ClaimGuard>>`;
  `new` sets None; `Clone` is manual and produces a detached in-memory snapshot (store/claim
  None; internal rollback uses private `clone_attached`); `Debug` is manual and includes store
  presence/path.
- `MeshDirectoryCache::snapshot_state`, `from_state(state, mesh_id, now) -> Result<Self,
  MeshError>`, `load(store, mesh_id, now) -> Result<Self, MeshError>` (claim first, read once,
  drop claim on errors), `attach_store(&mut self, store) -> Result<(), MeshError>`,
  `persist(&self) -> Result<(), MeshError>` analogous to directory, including rejecting encoded
  payloads larger than `MAX_MESH_SNAPSHOT_BYTES` with `Persistence` before `write_snapshot`:
  - schema + `mesh_id` match (`MeshIdMismatch`/`InvalidState`); pinned pair both Some or both
    None; pinned invite nonce non-zero; members `<= MAX_MESH_MEMBERS + 1`; **remote** full
    revocations (subjects not `Member(pinned_node)` and not `Invite(pinned_invite)`) `<=
    MAX_MESH_REVOCATIONS` (total may be `MAX_MESH_REVOCATIONS + 2`); tombstones `<=
    MAX_MESH_REVOCATION_TOMBSTONES`; unique member node ids, revocation subjects, tombstones.
  - each member: `verify_signature(mesh_id)`, reject future-dated invite/manifest beyond skew
    (`now.saturating_add(...)`, `NotYetValid`); **expired members allowed as floor**; pinned
    member must carry pinned invite nonce (`PinnedInviteMismatch`); reject members revoked by
    stored revocation or tombstone.
  - each revocation: check `revocation.revocation.mesh_id == mesh_id` (`MeshIdMismatch`) before
    `verify_at(now)` (future skew rejected; permanent); each tombstone: reject zero-nonce
    `Invite([0; 16])`; duplicates rejected; tombstones may coexist with a full revocation for
    the same subject and may target pinned subjects (still revoked); no duplicate subjects.
  - remote counts exclude pinned member/pinned subjects; enforce caps.
- `pin_self(&mut self, node_id, invite_nonce) -> Result<(), MeshError>`: reject an all-zero
  nonce with `MeshError::InvalidNonce` before mutation; first-wins as before; persist if changed;
  rollback on failure; map store error to `MeshError::Persistence`.
- `rotate_pinned_invite(&mut self, node_id, invite_nonce) -> Result<(), MeshError>`:
  - reject an all-zero nonce with `MeshError::InvalidNonce` before mutation;
  - if pinned_node is None -> `pin_self`; if pinned_node is Some(other) -> `PinnedInviteMismatch`;
  - if pinned_invite == Some(invite_nonce) -> `Ok(())`;
  - if pinned_node == Some(node_id) and new nonce differs: remove cached own member for
    `node_id` if its invite nonce differs; update `pinned_invite`; keep all revocations and
    tombstones; the cap check counts only **full revocations** (tombstones for the old nonce
    become ordinary tombstones and are not remote-capped); if the old invite revocation exists
    and rotating makes remote full revocations exceed `MAX_MESH_REVOCATIONS` -> rollback and
    return `MeshError::InvalidState("cannot rotate invite: remote revocation cache is full")`;
    persist once; rollback on failure.
  - `pin_self` remains first-wins for existing callers; `rotate_pinned_invite` is the explicit
    renewal path for the same node id.
- `observe_member`/`observe_revocation`: clone before; use internal non-persisting helpers;
  persist if changed; rollback on failure; map store error to `Persistence`.
- `merge_view`: wrong mesh -> `MeshIdMismatch` without mutation; apply revocations then members
  via internal helpers; persist once if changed; rollback on failure; return
  `MeshMergeOutcome`.
- `MeshDirectoryCache::member(&self, node_id: NodeId) -> Option<&MeshMember>` getter for
  own-member refresh checks.
- `MeshDirectoryCache::load` with snapshot for a different mesh id fails closed; missing
  snapshot -> empty cache with store attached/claimed. Claim conflict in `load` returns
  `MeshError::Persistence("mesh snapshot already attached")`; `attach_store` maps it to
  `InvalidState`. `attach_store` reads/validates an existing snapshot and rejects a differing
  state (never overwrite); drops claim on any error after claiming.

### 4.4 Iroh integration

- `IrohError::State(String)` for state load/persist/identity-mismatch errors; CLI help added.
- Add `DirectoryCacheHandle` (like `MeshCacheHandle`): `Clone`, `Debug`, wraps
  `Arc<Mutex<DirectoryCache>>`, `pub(crate) fn from_arc`, `pub(crate) fn lock`. `IrohNode`
  stores `directory_cache: DirectoryCacheHandle` and exposes
  `pub fn directory_cache_handle(&self) -> DirectoryCacheHandle`; `NodeState.directory` uses
  the same `Arc<Mutex<DirectoryCache>>`. `IrohClient` stores
  `directory: Arc<Mutex<DirectoryCache>>` (or handle) and `lock_directory` takes the handle.
- `IrohNode` additive constructors (existing `start`, `start_with_revocations`, `start_mesh`
  unchanged, in-memory):
  - `start_with_state(secret_key, config, service, manifests, state: Arc<Store>)` (public mode,
    no initial revocations);
  - `start_with_revocations_and_state(secret_key, config, service, manifests, revocations,
    state: Arc<Store>)`;
  - `start_mesh_with_state(secret_key, config, service, manifests, mesh, state: Arc<Store>)`.
  - Public startup: fetch/validate manifests, load `DirectoryCache::load(store, now)` read-only
    (claims snapshot; no file mutation), check pinned node: `Some(other)` != endpoint node id ->
    `IrohError::State`; `None` -> pin own node; apply initial revocations/manifests via cache
    methods **after** manifest validation and endpoint bind succeed (persistence errors ->
    `State`; capacity/invalid errors keep existing `Revocation`/`Manifest` mapping); own
    revoked/own manifest checks unchanged. Any error after `bind_endpoint*` must
    `endpoint.close().await` before returning (same as existing `start_with_revocations`).
    Directory handlers handle `ManifestError::Persistence`/`DirectoryCacheError::Store` by
    returning sanitized fixed-string `RemoteError::Internal` (never ignore persistence
    failures); other per-record errors keep existing ignore behavior.
  - Own-manifest refresh amplification fix: in `directory_v1_response`/`directory_v2_response`
    and `observe_own_mesh_members`, skip observing the source's own manifest/member when the
    cache already has a valid own manifest/member at `now` (not revoked) with the same body
    fields: equality of `schema`, `node_id`, `device`, `models`, `engine_digest` (exclude
    `issued_unix_ms`/`expires_unix_ms`); for mesh compare full `SignedMeshInvite` equality.
    Only update/persist when missing, expired, or body/invite changed; a source changing only
    expiry/TTL is ignored until the cached record expires (documented). Apply only to
    `manifest.node_id == self.node_id`; still observe other source manifests. Keep
    `fresh_source_manifests().await` outside the cache lock (existing order). This avoids a
    full snapshot write per directory request from a fresh-`issued_unix_ms` manifest source.
  - Mesh startup: fetch/validate manifests, load `MeshDirectoryCache::load(store, mesh_id, now)`
    read-only; if pinned self is `Some((other, _))` -> `State`; if `Some((node_id, old_nonce))`
    with `old_nonce != invite.nonce()` -> `rotate_pinned_invite` after validation/bind; if None
    -> `pin_self`; apply initial revocations and own member observation after validation/bind;
    persistence errors -> `State`; any error after `bind_endpoint*` closes the endpoint before
    returning; mesh directory merge persistence errors -> fixed-string `RemoteError::Internal`;
    mesh-id mismatch remains `InvalidRequest`; `observe_own_mesh_members` maps
    `MeshError::Persistence`/`IrohError::State` to `RemoteError::Internal` explicitly (not
    `HandlerFailed/MESH_MEMBERSHIP_INVALID`).
- `IrohClient` additive constructors:
  - `bind_with_state(secret_key, config, bootstraps, state: Arc<Store>)` (standalone client
    owns `directory.snapshot`; loads cache read-only before endpoint bind);
  - `bind_with_cache_and_state(secret_key, config, bootstraps, cache: DirectoryCacheHandle,
    state: Arc<Store>)` (shared cache, e.g. CLI public P2P with node's handle; attaches same
    store or claims if unattached; existing snapshot mismatch fails closed);
  - `bind_mesh_with_state(secret_key, config, bootstraps, mesh, state: Arc<Store>)` (fresh
    cache loaded from `mesh.snapshot` for the delegation mesh id, then pin/rotate/revocations);
  - `bind_mesh_with_cache_and_state(secret_key, config, bootstraps, mesh, cache:
    MeshCacheHandle, state: Arc<Store>)` (shared cache: attach same store; if cache already
    attached to a different store -> `State`; fresh cache attaches only if no snapshot exists,
    otherwise `InvalidState`; existing snapshot mismatch fails closed).
  - Client directory/mesh mutations map persistence errors to `IrohError::State`; other
    behavior (revocation capacity, protocol errors, fallback) unchanged. `sync_v2_exchange`
    `merge_records` errors -> `State`; `sync_v1_from` manifest persistence errors -> `State`;
    `fetch_directory_from` must propagate `IrohError::State` unchanged (do not wrap it in
    `Connect("... v1 fallback")`); `mesh_directory_exchange` merge persistence errors -> `State`.
    Bind-time `attach_store` errors (`DirectoryCacheError::InvalidState`/`Store(AlreadyClaimed)`,
    `MeshError::InvalidState`/`Persistence`) map to `IrohError::State`; any error after
    `bind_endpoint*` closes the endpoint before returning.
- Shared caches: CLI public P2P uses `iroh_node.directory_cache_handle()` with
  `IrohClient::bind_with_cache_and_state`; CLI mesh uses `mesh_cache_handle()` with
  `bind_mesh_with_cache_and_state`. `Store::claim` prevents two independent caches in one
  process from attaching the same snapshot; across processes `Store::open` lock prevents
  concurrent writers. Embedders must share one `Arc<Store>` and the node's cache handle when
  running node + client in one process; standalone clients use `bind_with_state`/
  `bind_mesh_with_state`.
- Error messages returned over the network (`RemoteError::Internal`) are fixed strings without
  local paths.

### 4.5 Directory/mesh tests

- `directory_cache_snapshot_roundtrips_and_preserves_floor`: pin, manifests (including an
  expired one), revocations; save/load; state equal; expired manifest still blocks older issue
  rollback; revoked node remains blocked; `pinned_node` restored.
- `directory_cache_restore_rejects_invalid_states`: wrong schema, over-cap, duplicate node,
  revoked+manifest, future-dated manifest/revocation, bad signature, pinned/remote count
  overflow, `now = u64::MAX` no panic -> errors; corrupt snapshot checksum/decode -> error;
  missing snapshot -> empty.
- `directory_cache_persistence_failure_rolls_back`: force snapshot write failure before rename
  (directory at `directory.snapshot` path); `observe_manifest`/`observe_revocation`/
  `merge_records`/`pin_node` return persistence error and leave in-memory state unchanged;
  after removing obstruction, next mutation persists.
- `directory_cache_attach_store_never_overwrites`: existing snapshot with different state ->
  `InvalidState`; corrupt snapshot -> error; same state -> attach; two caches claiming same
  snapshot in one Store -> `load` yields `Store(AlreadyClaimed)`, `attach_store` yields
  `InvalidState`; missing snapshot + non-empty cache persists; empty cache attaches without
  writing; same-store attach is idempotent, a different store is rejected; attach persist
  failure drops the claim so a retry succeeds; restore rejects duplicate/over-cap revocations
  and pinned-revocation overflow while allowing pinned + full remote cap; public `Clone` detaches
  store/claim (mutating clone does not write disk).
- `directory_cache_persist_refuses_oversized_snapshot`: an encoded state over
  `MAX_DIRECTORY_SNAPSHOT_BYTES` fails explicit `persist` with `Encode` and
  manifest/revocation observations with `Persistence`, rolls back, and leaves the previous
  on-disk snapshot intact/loadable.
- `mesh_cache_snapshot_roundtrips_tombstones_and_pinned_self`: pin self, members (including
  expired), revocations, tombstones; save/load; state equal; revoked member/invite remains
  blocked; tombstone floor preserved; pinned self restored.
- `mesh_cache_pinned_member_and_invite_revocations_roundtrip_at_capacity`: 64 remote
  revocations + pinned member revocation + pinned invite revocation (total `MAX + 2`) persist/
  load successfully and equal; remote cap still enforced.
- `mesh_cache_restore_rejects_invalid_states`: wrong mesh id/schema, over-cap, duplicate
  member/revocation/tombstone, pinned mismatch, revoked member present, future-dated
  invite/manifest/revocation, bad invite/manifest/revocation signatures, zero-nonce tombstone,
  wrong-mesh revocation -> errors; corrupt snapshot -> error; missing -> empty; pinned-subject
  tombstone allowed; zero-nonce `pin_self`/`rotate_pinned_invite` rejected with
  `InvalidNonce` and no mutation.
- `mesh_cache_persistence_failure_rolls_back`: forced snapshot failure on `pin_self`,
  `rotate_pinned_invite`, `observe_member`, `observe_revocation`, `merge_view`; state unchanged
  (including pinned member restoration for rotation); retry works.
- `mesh_cache_persist_refuses_oversized_snapshot`: `persist` fails with `Persistence` and
  observations roll back, leaving the previous on-disk snapshot intact/loadable.
- `mesh_cache_invite_rotation_preserves_floors`: pin self invite A, add member/revocations/
  tombstones, rotate to invite B same node id -> succeeds, old own member removed, new nonce
  pinned, revocations/tombstones retained, old invite revocation still blocks; rotation with
  full remote revocations + old invite revocation fails closed on a store-attached cache and
  reload proves no pin/member mutation was persisted; client-only `bind_mesh_with_state` rotation
  test (snapshot pins `(invitee, nonce)`) succeeds with renewed invite and preserves floors.
- `mesh_cache_attach_store_never_overwrites`: existing/foreign-mesh/corrupt snapshot +
  attach_store/load fails closed; shared handle same store succeeds (idempotent same-store
  attach, different store rejected); claim conflict fails.
- `client_directory_revocation_survives_restart` (integration): bind client with state
  dir, add a signed revocation for a bootstrap node, drop client, rebind with same state dir;
  directory query refuses the revoked bootstrap / excludes it (proves persisted revocation).
- `node_and_client_share_directory_state` (integration): start public node with state dir
  and shared directory handle; client adds revocation/new manifest; node persists a different
  state; drop both; reopen store/cache and assert both survived (H1 regression).
- `node_directory_state_survives_restart` (integration): start public node with state dir,
  seed a revocation for a remote node, shutdown, restart with same state dir, query directory
  v2 and observe the revocation still present; restart with a different node identity using
  the same state dir fails closed (`State`); repeated directory requests with fresh-issued own
  manifest do not rewrite `directory.snapshot` (H7 regression).
- `mesh_state_survives_restart_and_invite_rotation` (integration): start mesh node with state dir, apply a
  mesh revocation/tombstone via sync or initial revocation, shutdown, restart same identity/
  invite/state dir; revoked member/invite remains blocked; wrong mesh id with same state dir
  fails closed; restart same node id with renewed invite nonce succeeds and preserves floors
  (H9 regression); repeated mesh directory requests do not rewrite `mesh.snapshot`.
- Error-mapping tests (unit/integration): directory/mesh bind claim conflicts, shared-handle
  different store, existing-snapshot mismatch and pinned identity/mesh mismatch return
  `IrohError::State`; server mesh snapshot semantic errors (future-dated, rotation over remote
  cap) and all state-backed mesh attach/load errors return `State`; remote directory/mesh
  persistence failures return fixed-string `RemoteError::Internal` without local paths; v1
  directory fallback propagates `IrohError::State` unchanged; mesh state persists full invite
  revocation + tombstone at remote capacity across restart.
- Existing iroh tests (no state) unchanged.

## 5. Node and CLI integration

### 5.1 Node builders

- `Coordinator::with_audit_store(AuditStore)` as above.
- `tensornet-node::local`:
  - `LocalSwarmConfig { engine: Arc<dyn Engine>, worker_identity: Arc<Identity>,
    client_identity: Arc<Identity>, device: DeviceProfile, ledger: Ledger, starter_credit: u64,
    audit_bps: u16, audit_store: Option<AuditStore> }`.
  - `build_swarm_with_config(config: LocalSwarmConfig) -> Result<LocalSwarm, NodeError>`:
    existing validation/registration/refresher; `Coordinator::new(..., ledger, audit, starter)`;
    if `audit_store` Some, attach via `with_audit_store`; wrap in `Arc`.
  - Existing `build_swarm_with_engine`, `build_swarm_with_worker_identity`,
    `build_swarm_with_identities` delegate with `Ledger::new()` and `audit_store: None`.
  - `build_coordinator_with_ledger(client_identity, directory, transport, ledger,
    starter_credit, audit_bps) -> Result<Coordinator, NodeError>` and
    `build_coordinator_from_with_ledger<T>(client, client_identity, ledger, starter_credit,
    audit_bps)`; existing `build_coordinator`/`build_coordinator_from` delegate with
    `Ledger::new()`.
- `NodeError::AuditStore(String)`; gateway/CLI mappings as above.

### 5.2 CLI `--state-dir`

- Add `--state-dir <path>` to `demo` and `serve` (local and P2P); help: persistent local state
  directory (0700, single writer) for ledger, audit records, identities, and P2P
  directory/mesh caches. Absent -> existing in-memory/ephemeral behavior unchanged. Add
  `tensornet-store`, `tensornet-ledger`, `tensornet-audit` to `tensornet-cli/Cargo.toml`.
- When present:
  - `Store::open(state_dir)` once per process; keep `Arc<Store>` alive for the whole command;
    lock failure/corrupt/insecure permissions produce actionable `CliError` help.
  - Worker identity: effective key = `--identity-key` if given, else `state_dir/worker.key`
    (load or create; mesh mode still requires an existing key, so `state_dir/worker.key` must
    exist for mesh; `preflight_mesh_serve` uses the effective key).
  - Client identity: `state_dir/client.key` (load or create as a `NodeKey`; separate from
    worker so self-settlement is impossible). When `--state-dir` is set, `client.key` supplies
    both the coordinator client identity and the P2P client endpoint `SecretKey` (mesh
    delegation `delegate` binds to that node id); without state dir, client endpoint/identity
    stay ephemeral as today.
  - Ledger: `Ledger::open(Arc::clone(&store))`; starter credit granted once per persistent
    client identity (restart does not re-grant); automatic compaction bounds WAL.
  - Audit store: `AuditStore::open(Arc::clone(&store), AuditStoreConfig::default())`; attached
    to coordinator for `demo` and `serve`.
  - P2P public: server uses `IrohNode::start_with_revocations_and_state`; client uses
    `IrohClient::bind_with_cache_and_state` with `iroh_node.directory_cache_handle()` and the
    same `Arc<Store>` (single writer for `directory.snapshot`). P2P mesh: server uses
    `IrohNode::start_mesh_with_state`; client uses `IrohClient::bind_mesh_with_cache_and_state`
    with `iroh_node.mesh_cache_handle()` and the same `Arc<Store>`.
  - Local `serve`/`demo`: `build_swarm_with_config` with persistent identities/ledger/audit.
  - Human output may print a `state` line when enabled; JSON demo output keeps existing fields
    (no breaking changes).
- State directory files: `LOCK`, `worker.key`, `client.key`, `ledger.snapshot` (after
  compaction), `ledger.<gen>.wal`, `audit.snapshot` (after compaction), `audit.<gen>.wal`,
  `directory.snapshot`, `mesh.snapshot`; all `0600` inside `0700` dir (identity keys created by
  `tensornet-identity`).
- Error help:
  - `StoreError::Locked` -> another process uses `--state-dir`; stop it or choose another.
  - `StoreError::AlreadyClaimed` -> snapshot already open by another in-process cache; share
    the cache handle.
  - `InsecureDirectory`/`InsecurePermissions`/`WrongOwner`/`NotRegularFile` -> private dir
    (`chmod 700`) and regular files owned by you.
  - `Corrupt`/`UnsupportedVersion`/`Sequence`/`TooLarge` -> state is corrupt/incompatible or
    exceeds size limits; restore from backup or use a fresh `--state-dir` (never auto-reset).
  - `LedgerError::Persistence`/`Corrupt`, `AuditStoreError`, `IrohError::State` -> check
    state-dir permissions/disk space; corrupt state is not silently reset.
  - `Io`/`AlreadyExists`/`WalNotReplayed`/`Poisoned`/`InvalidName`/`UnsupportedPlatform` ->
    check state-dir writability, disk space, and platform support; do not delete state files
    unless intentionally resetting.
- CLI tests (integration test file `crates/tensornet-cli/tests/state_dir.rs` spawning the
  binary, plus unit tests for arg parsing/help):
  - `state_dir_demo_persists_identities_ledger_and_audit`: run `demo --state-dir <tmp> --json`
    twice with mock engine and `--max-tokens 4`; first run grants starter 1000 and spends cost;
    second run same worker/client ids, client available = 1000 - 2*cost (starter not
    re-granted), worker earned = 2*cost; state files `LOCK`, `worker.key` (unless
    `--identity-key` supplied), `client.key`, `ledger.0.wal`, `audit.0.wal` exist with
    `0600`/dir `0700`; do not require snapshots after one run; reopen ledger with
    `Store::open`/`Ledger::open` after the child exits to assert persisted balances.
  - `state_dir_lock_rejects_second_process`: hold the `Arc<Store>` from `Store::open` in the
    test process until the child exits (or start `serve --state-dir`) and run `demo --state-dir`
    -> fails with actionable lock error; no state corruption.
  - `state_dir_corrupt_state_fails_closed`: corrupt `ledger.0.wal`/snapshot; run `demo
    --state-dir` -> non-zero exit, error mentions corrupt/state, file unchanged (not reset).
  - `state_dir_flag_parses_for_demo_and_serve` + `state_and_ledger_errors_map_to_actionable_help`:
    `--state-dir` parses for `demo`/`serve`, error help covers store/ledger/audit/iroh state
    errors; existing CLI tests without `--state-dir` unchanged; `ServeArgs` literals updated
    with `state_dir: None`.
  - P2P two-process restart smoke (manual evidence in Task 6; optional automated test):
    state dirs, revocation/ledger persists across restart, no leftover llama-server.

## 6. Documentation and verification

- Update `README.md` status/quick start (state dir usage, files, residuals), `docs/architecture.md`
  (store crate, durable ledger/audit/directory/mesh, iroh state constructors, extension table),
  `docs/protocol.md` (local persistence formats/state dir, no wire change), `docs/threat-model.md`
  (new mitigations for torn/corrupt state, rollback/revocation persistence, audit evidence;
  explicit residuals: local single-writer, no replication/disk-loss protection, no rate/abort
  persistence, no global starter pool, no audit wire RPC, client.key deletion resets starter),
  `docs/roadmap.md` M6-B delivered record.
- Gates per commit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D
  warnings`, `cargo test --workspace --locked`, `RUSTDOCFLAGS="-D warnings" cargo doc
  --workspace --no-deps`.
- Env-gated real tests (llama 5/5, iroh `real_llama` 2/2) rerun after integration; CLI evidence:
  `demo --state-dir` twice (same ids, persisted balances, audit WAL), lock rejection, corrupt
  state fail-closed, P2P two-process restart with state dirs (revocation/ledger persists), no
  leftover llama-server.
- Fresh subagent review before every commit; fix/re-review to No findings.
- Push `origin/main`, monitor CI green, fill CI placeholders in roadmap/spec/plan, commit CI
  record, push and monitor green.

## 7. Test matrix summary

| Layer | Tests |
|---|---|
| `tensornet-store` | dir/lock/permissions/symlink/non-regular, snapshot roundtrip/tamper/oversize/atomic/commit-point, WAL append/replay/sequence/limits/header+frame checksum/torn-tail/corruption/poison, claims/listing, name validation |
| `tensornet-ledger` | persistent roundtrip, failed ops not persisted, atomic batch WAL, compaction/generation/crash simulation, automatic compaction thresholds, corrupt snapshot/WAL/missing-snapshot fail closed, overflow |
| `tensornet-audit` | store roundtrip/dedupe/query/export/verify, caps/FIFO eviction/threshold compaction/config shrink, mismatch evidence, corruption/torn tail/overflow, generation rotation |
| `tensornet-net` | directory/mesh snapshot roundtrip/floor/tombstone/pinned, restore validation matrix, persistence failure rollback, attach-store no-overwrite/claims, mesh +2 pinned revocations, invite rotation |
| `tensornet-node` | coordinator settlement + audit persistence across restart, audit store failure no settlement, local swarm config builders, canary store note |
| `tensornet-iroh` | client revocation persistence, shared node+client directory state, node directory state restart, mesh state restart, invite rotation, identity/mesh mismatch fail-closed, no per-request own-manifest snapshot rewrite |
| `tensornet-gateway` | `AuditStore` error mapping 500 `audit_store_error` sanitized; ledger persistence sanitized; existing audit mapping unchanged |
| `tensornet-cli` | `--state-dir` demo persistence, lock rejection, corrupt state fail-closed, help/parse, P2P restart smoke |

## 8. Delivered record (2026-12-26)

- Feature commits: `a5ed056` (`tensornet-store`), `9f906e2` (durable ledger), `04ff97d` (bounded
  audit store), `e9c593e` (node/gateway wiring + sanitized errors), `0c0f34e` (directory/mesh
  snapshot persistence), `0b9114d` (iroh state integration), `4c88c63` (CLI `--state-dir`),
  plus docs/verification commits.
- Reviews: builder-check 2 rounds -> No High/Medium (21 Lows folded); fresh subagent review
  before every commit with fixes re-reviewed to No findings (store 7+2 Lows; ledger 1 Medium +
  3 Lows + claim; audit 1 Medium + 4 Lows; node/gateway 5 Lows; net 2 Medium + 3 Lows; iroh
  3 Medium + 4 Lows; CLI 4 Lows, with 1 follow-up Low).
- Gates: fmt, clippy `--workspace --all-targets -D warnings`, workspace tests
  (**655 passed + 7 ignored**), rustdoc `-D warnings` clean; env-gated 5/5 llama + 2/2 iroh
  `real_llama`.
- CLI/P2P evidence: `demo --state-dir` twice (same worker/client ids, cost 48 each, client
  available 99952 → 99904, worker earned 48 → 96, files `LOCK`/keys/`ledger.0.wal`/
  `audit.0.wal`); lock rejection while local `serve` held the dir (exit 1, locked +
  `--state-dir` help); corrupt `ledger.snapshot` fail-closed with unchanged bytes; two-process
  mock P2P restart with `--state-dir` on both nodes and seeded third-party revocation (both
  runs returned `"warm credit quiet quiet"`; restarted node retained `LOCK`/keys/`ledger.0.wal`
  [430 B]/`audit.0.wal`/`directory.snapshot` [589 B]); no leftover processes/llama-server.
- CI: docs commit `33c9d3f` (covering feature commits `a5ed056`, `9f906e2`, `04ff97d`,
  `e9c593e`, `0c0f34e`, `0b9114d`, `4c88c63`) pushed to `origin/main`; GitHub Actions run
  `51983975950` (`main CI`: fmt, clippy, test, docs) completed **success** in 2m24s; this
  follow-up `docs: record M6-B CI verification` commit records the run.
