# Architecture (M6-B)

## Scope of M6-B

M6-B adds crash-safe **local** persistence and restart safety without changing wire v2, shard
wire v1, directory/mesh frames, `NodeManifest`/receipt/audit/mesh schemas, ALPNs, gateway routes,
existing CLI flags/commands, or in-memory behavior when no store/state directory is attached:

- **Local state store (`tensornet-store`, new workspace crate)**: private `0700` state
  directory (checked owner/private mode; reject symlinks/non-regular state files), single-writer
  `LOCK` via `File::try_lock`, per-snapshot `ClaimGuard` from `Store::claim` (prevents two
  in-process caches attaching/writing the same snapshot), `Store::read_snapshot`/`write_snapshot`
  with generation + last-seq envelope, atomic temp-file + fsync + rename + dir-fsync commit point
  (`SnapshotWrite::{Durable, PublishedUnsynced}`; `PublishedUnsynced` is committed),
  generation/last-seq envelope fields (generation rotation is a consumer compaction step),
  private open flags (`O_NOFOLLOW`/`O_NONBLOCK`, owner/0600/`fstat` dev/ino checks), payload/name
  validation, sorted UTF-8 listing (non-UTF-8 fails closed; no entry-count cap; state dir is
  operator-controlled; `LOCK`/temp files skipped), `remove_file`/`file_exists`/`file_len`/
  `list_files`.
  Checked WAL with an 84-byte header (magic/version/flags/sequence/lengths + BLAKE3 header and
  frame checksums), record/total caps, checked sequence/arithmetic; torn-tail truncation vs
  fail-closed corruption (`StoreError`).
- **Durable ledger (`tensornet-ledger`)**: `Ledger::open(Arc<Store>)` claims `ledger.snapshot`,
  loads/validates snapshot + WAL, fails closed on missing/stale snapshots with non-empty
  higher-generation WALs, validates journal and `slashed_total`, persists each mutation as one
  WAL record **before** applying it in memory, compacts automatically before append at 128
  records / 64 KiB (writes a new snapshot generation, creates/swaps a new-generation WAL, removes
  the old WAL best-effort; 16 MiB WAL cap), exposes `compact()`/`is_persistent()`; batch settlement
  remains one record/atomic; `Ledger::new()` remains in-memory. `LedgerError::{Persistence,
  Corrupt}` map to sanitized errors.
- **Bounded audit evidence store (`tensornet-audit`)**: `AuditStore::open(Arc<Store>,
  AuditStoreConfig)` with snapshot+WAL, deduped bounded records (defaults 256 records/64 MiB;
  max 4096/256 MiB; hard 8 MiB record cap), FIFO eviction (retained duplicate append is a no-op;
  duplicate WAL re-append after eviction refreshes FIFO order on replay), threshold pre-append
  compaction with generation rotation (default 64 records/16 MiB), global-cap snapshot read
  for config shrink, `ClaimGuard`, `AuditStoreError`, query/export and explicit
  `verify_record`/`verify_all`. `Coordinator::with_audit_store` appends validated records
  **before** replay verification (verified, unavailable, mismatch evidence, forced canaries);
  store failure returns `NodeError::AuditStore` without replay, slash, or settlement.
  `LocalSwarmConfig`/`build_swarm_with_config` and `build_coordinator*_with_ledger` builders
  wire durable ledger/audit store.
- **Directory/mesh anti-rollback persistence (`tensornet-net`)**: `DirectoryCacheState`/
  `MeshDirectoryCacheState` snapshot schemas, `verify_signature` helpers, `from_state`/`load`/
  `attach_store`/`persist`/`snapshot_state`. `load` claims first and reads once; `attach_store`
  never overwrites an existing snapshot and drops the claim on any error; a missing snapshot
  attaches empty (first mutation persists) or persists a non-empty in-memory state. Validation
  enforces signatures, future-skew (saturating), expired floors retained, revoked invariants,
  pinned identity/mesh mismatch fail-closed, tombstones (zero nonce rejected; pinned subjects
  allowed), remote caps (directory 64/64; mesh 64 remote members, 64 remote full revocations
  plus pinned member/invite revocations = up to 66), per-revocation mesh-id checks, and rejects
  encoded snapshots over `MAX_*_SNAPSHOT_BYTES` (32 MiB) before writing so restart can always
  load. Public `Clone` detaches store/claim while internal rollback preserves them; mutations
  roll back on pre-rename failure; `PublishedUnsynced` is committed; `rotate_pinned_invite`
  renews the same pinned node id, preserves revocation/tombstone floors, and fails closed if the
  old invite revocation would exceed the remote cap; zero-nonce `pin_self`/rotation rejected
  with `InvalidNonce`.
- **Iroh integration (`tensornet-iroh`)**: `IrohError::State`; `DirectoryCacheHandle` +
  `IrohNode::directory_cache_handle`; state constructors `IrohNode::{start_with_state,
  start_with_revocations_and_state, start_mesh_with_state}` and `IrohClient::{bind_with_state,
  bind_with_cache_and_state, bind_mesh_with_state, bind_mesh_with_cache_and_state}`. Node and
  client share one directory cache handle in CLI public P2P (and mesh handle in mesh mode);
  node and standalone state loads validate cached state read-only before bind; shared-handle
  client attach runs after bind and closes the endpoint on error; pinned identity/mesh mismatch
  fails closed; node startup rotates own invite/pins after validation/bind, applies initial
  records, and closes the endpoint on any post-bind error; persistence errors map to
  `IrohError::State`/sanitized fixed-string
  `RemoteError::Internal`; own manifest/member refresh skips observing a cached valid same-body
  manifest/invite (prevents per-request snapshot rewrites); `fetch_directory_from` propagates
  `State`.
- **Node/gateway/CLI**: `NodeError::AuditStore(String)`; gateway maps ledger/audit store
  persistence/corrupt errors to sanitized HTTP 500 (`ledger_error`/`audit_store_error`, no local
  paths) while keeping existing mappings. CLI adds additive `--state-dir` on `demo`/`serve`
  (local/P2P/mesh): opens one `Store` per process, persists `worker.key` (unless
  `--identity-key`) and `client.key` (its `NodeKey` also supplies the P2P endpoint secret),
  durable `Ledger`, `AuditStore`, and P2P directory/mesh snapshots; lock/claimed/insecure/
  corrupt errors produce actionable help and never auto-reset state.
- **Honest residuals**: local single-writer, non-replicated state; no protection against disk
  loss, whole-directory rollback, same-user attackers or host compromise; deleting
  `client.key`/state dir resets the starter grant; no global starter pool or ledger
  journal pruning; audit store load validates envelopes/IDs only (full replay explicit and can
  cost a generation); no rate/abort/connection/metrics persistence; no multi-mesh state;
  rotation fails closed if old invite revocation would exceed remote cap; backward clock steps
  can fail closed; remote peers offering genuinely newer valid records can still trigger
  snapshot writes (bounded by directory rate limits); M6-A/M5-B residuals unchanged.

## Scope of M6-A

M6-A closes the M5-A compute-verification foundation without changing wire v2, shard wire v1,
directory/mesh frames, manifest/receipt schema 1, whole-model engines, ALPNs, CLI flags or HTTP
routes. It adds:

- **Audit seed source + signed local demo beacon (`tensornet-trust`)**: `AuditSeed { value,
  beacon? }`, `AuditSeedSource`, `DemoAuditSeedSource`, `LocalBeacon` (`tensornet.beacon.v1`
  domain + postcard `BeaconEntry {schema, round, seed, issued_unix_ms}`, Ed25519 self-signature;
  rounds start 0 and advance only on successful publish; lock poison/round overflow/OS RNG/clock
  errors map to `InvalidBeacon`), `AuditSeed::validate` binding proof seed == value, and
  `AuditSelector::selects` (empty → `EmptyChain`; one receipt → single domain; >1 → chain
  domain). `LocalBeacon` is single-operator signed OS randomness, not a public beacon; no
  freshness/round trust anchor.
- **Audit records + deterministic replay (`tensornet-audit`, new workspace crate)**:
  `AuditRecord` schema 1 with universal envelope validation (schema/id/messages/context/max
  tokens/output cap/completion≤max; contiguous non-empty stages ≤64 covering model layers; stage
  cost = `completion_tokens * layers` and total cost; seed validation mapped to `InvalidRecord`;
  whole trace one stage; ring trace token count == completion tokens, ops ≤8192 and ≤2*max_tokens,
  batches 1..=17 ids, rollback 1..=16, forwarded rows ≤69,632 and ≤max_tokens*17, all overflow-safe)
  plus canonical `audit_id` digest (`tensornet.audit-record.v1`). `DeterministicReplay`:
  universal validate → `verify_chain` → stage signer/range/chunk → reserved-id family check
  (`mock-tiny` / `shard-ref-tiny` full canonical profile equality; altered reserved profile is an
  attributed `Mismatch`; only unknown ids are `Unsupported`) → replay-profile bounds before any
  engine call (mock max_tokens≤256; reference tokenize + max_tokens≤4096 and prompt+max≤4096;
  ring op token vocab) → whole mock/reference replay or ring forward/rollback replay (exact
  worker transcript rules, row/col/role/prompt_tokens checks, bounded simulation tokens,
  pending/rollback expectation state machine, single ascending stage input-then-output digest
  loop, acceptance/greedy/output comparisons). Errors carry exact static reasons; `culprit()`
  returns stage/node only for `Mismatch`.
- **Coordinator gate, trace capture and slashing (`tensornet-node`)**: `Coordinator` holds
  `AuditSeedSource` + `ReplayVerifier` (default demo + `DeterministicReplay`; builders
  `with_audit_seed_source`/`with_replay_verifier`). `audit_completion` skips seed/record/verifier
  at `audit_bps=0` unless forced, otherwise gets+validates seed (`NodeError::Trust`), selects,
  skips unselected, builds+validates record, calls verifier: `Verified` / non-forced
  `Unsupported → Unavailable` (still settles) / other errors reject; only `Mismatch` culprit
  slashes `min(cost, locked stake)` under one ledger lock; no audit error settles. Whole and ring
  records store effective `infer_context_tokens`; whole rejects output >2 MiB before audit; ring
  records exact `RingTraceOp::{Tokens,Rollback}` ops and emitted tokens; `guard_stream_audit`
  races audit against `deltas.closed()` and rechecks before settlement for whole and ring.
  `ChatOutcome` adds `audit_replay` + `audit_record`; `NodeError::Audit(AuditError)`.
  `prepare_chat` validates context hints 1..=MAX for all models. Reserved ids are pinned to
  exact canonical profiles: `models()` omits non-canonical reserved entries (preserving
  `ConflictingModelDigest` on conflicting digests); model resolution/`prepare_chat` ignores
  same-digest altered entries and rejects only-altered reserved profiles with `InvalidRequest`
  (differing digests keep `ConflictingModelDigest`); candidate filtering requires exact canonical
  profiles. `canary_probe(model)` runs a fixed 11-token/8-completion/64-context prompt
  forcing replay regardless of audit rate and returns `CanaryReport { model, audit_id, outcome }`.
- **Gateway/CLI**: `x_tensornet.audit_replay` always alongside `audit_selected` (no audit
  record/id exposed); `NodeError::Audit` → 502 `verification_failed`; CLI demo JSON adds
  `audit_replay` + `audit_id`, pure `audit_status_label` drives the receipt line, dedicated
  Audit error help. `verified: true` remains receipt-chain/binding verification.
- **Honest residuals**: no llama.cpp/quantized replay (selected llama settles `unavailable`);
  no public beacon/VRF/freshness anchor; no audit wire RPC/persistence/auditor pool/bonds/
  two-auditor rule; slashing is coordinator-local attributed `Mismatch` only (audit trace is
  coordinator-recorded, not worker-attested); untrusted record decoding needs caller size caps and
  replay work can match a generation; zero-token selected mock completions reject without slash;
  no speedup/WAN/LLM-quality/privacy claims.

## Scope of M5-A

M5-A adds the complete layer-sharded **contract and runtime** for a deterministic reference ring,
without changing wire v2, directory/mesh frames, manifest/receipt schema 1, whole-model engines
(MockEngine/llama.cpp), legacy ALPN handlers, or CLI commands:

- **Activation + transcript (`tensornet-core`, `tensornet-crypto`)**: private-field validating
  `ActivationTensor` (finite-only F32Le/F16Le, safe-Rust RNE F16, shape/element/byte caps,
  validating `Deserialize`), shared `ShardForwardInput`/`ShardForwardOutput` wire-shape validation
  and `ShardTranscript` (`tensornet.shard.transcript.v1`, `u64_be(len) || postcard(tensor)`).
- **Reference shard engine (`tensornet-engine::shard`)**: generic `ShardEngine`/`DraftProposer`
  traits plus `ReferenceShardEngine` (`shard-ref-tiny`: 8 layers, hidden 8, vocab 16, 120 MiB
  weights, 1 KiB/token KV, max sequence 4096, 256 sessions/300 s engine TTL). Exact fixed-order
  f32 toy math with no FMA/transcendentals (deterministic rational attention weights), per-layer
  local KV, atomic forward/rollback, bit-exact whole-vs-split equivalence, whole `Engine`
  generate/stream, tokenizer/detokenizer/argmax and `ReferenceDraftProposer` oracle. It is a
  protocol test engine, not an LLM or speedup claim.
- **Placement (`tensornet-sched`)**: whole-model best-fit ranking unchanged; when no candidate
  fits whole, `plan_ring`/`choose_placement(_excluding)` build a contiguous fit-first ring with
  checked u128 MiB formula (`ceil(weights*k/layers) + ceil(kv*ctx*k/(1024*layers))`), largest
  usable memory first then `NodeId`, dedup by max usable, excluded set for hot-spare replanning,
  and `InsufficientShardedMemory`.

### M5-A worker sessions, ring coordinator and receipts

- **Shard wire (`tensornet-net::shard`)**: `[u32 BE len][u16 BE version=1][postcard]` frames with
  `len` in `2..=5 MiB` checked before allocation; messages
  `ShardOpen/Forward/Rollback/Finalize/Close` and `ShardReply::Ok(Opened|Forward|RolledBack|
  Finalized|Closed)` / `Error(RemoteError)`; validation on encode and decode (ids, model, ranges,
  context 1..=16,777,216, tokens 1..=128, finalize accepted 1..=1,048,576, output text <=2 MiB,
  tensor invariants, reply output exactly one tensor, receipt schema/range/token bounds); trait
  defaults (`NodeService::shard` Handler "shard RPC is not supported", `shard_from` delegates to
  `shard`, `NodeTransport::shard` Transport unsupported) and frame-roundtripped
  `LocalNetwork::shard`.
- **Worker sessions (`tensornet-node::shard`)**: `Worker::with_shard_engine` validates digest and
  model equality with the whole engine. Sessions are keyed `(request_id, chunk)`, owned by the
  authenticated caller (`shard_from(remote_node)` from QUIC; trusted local `None` from
  LocalNetwork), capped 128 global / 16 per peer and pruned call-driven after 120 s. Phase mutex
  `Opening/Active/Closed` serializes lifecycle; map std-mutex is never held across awaits; TTL
  prune uses `try_lock` + same-Arc double-check; Closed entries/tombstones stay in the map until
  `engine.close_shard` completes (RAII `SessionMapGuard`, including cancellation) so a trailing
  close cannot delete a concurrently reopened engine session; Open recovers orphan
  `SessionExists` once via close+retry. Input role validation leaves sessions active; engine,
  digest, transcript or output-shape/role errors fail closed (remove + close). Outputs are
  validated by stage role (`hidden` non-final, `logits` final), rows, cols and `prompt_tokens`.
  Finalize is always terminal and signs `ReceiptBody` (schema 1, chunk, layer range, model/engine
  digest, messages/transcript/output digests, accepted tokens, OS nonce, unix ms) before closing
  the engine; repeated Finalize is unknown; Close is idempotent and calls `close_shard`
  unconditionally for absent keys. Open enforces exactly one offered model profile per id.
- **Coordinator (`tensornet-node::ring`, `lib`)**: `PreparedChat` has private
  `PreparedPlacement::{Whole{ranking}, Ring{candidates, context_tokens}}` and
  `infer_context_tokens`. Reference-model requests preflight prompt tokenization and
  `prompt + max_tokens <= 4096`, validate `context_tokens` 1..=MAX, plan with
  `context_tokens.max(needed).min(4096)`, and use whole ranking first. Non-reference models keep
  the existing whole-model `InsufficientMemory` error when no whole node fits (ring runtime is
  reference-only; `ShardEngine`/wire are generic M5-B extension points).
- **Ring execution**: each attempt opens only contacted stages (recorded before Open), chains
  prompt then token forwards, verifies per-stage output roles/rows/widths/prompt_tokens and
  attributes failures to the producing stage. Speculative loop uses input `[pending] + drafts`
  with `k_round = min(k, remaining - 1)` (k 1..=16 via `with_speculation`), verifies logit rows
  `0..=K`, accepts prefix drafts, replaces at first mismatch, issues ordered `Rollback` of
  `K - j` tokens to every stage and keeps pending as the last replacement; full acceptance adds a
  bonus token from row K and requires no rollback. Token0 is emitted before the loop (so
  `max_tokens == 1` streams), later text deltas are detokenized suffix growth; every shard/draft
  await is raced against `deltas.closed()` when streaming and bounded by `RING_CALL_TIMEOUT`
  (150 s), draft timeout is fatal `NodeError::Draft`, and consumer disconnect is fatal
  `Transport("stream consumer disconnected")` after awaited cleanup with no settlement.
- **Finalize/verification/settlement/audit**: each stage Finalize returns a signed receipt;
  `verify_chain` (signatures, request, chunk order, contiguous ranges, digest links, coverage)
  plus signer == stage node, layer range == plan, model/engine digest == manifest, first input
  digest == messages digest, last output digest == output text digest and all accepted tokens ==
  emitted completion tokens. Wire-invalid receipts are rejected by `ShardReply::validate` earlier
  (Stage retryable); wire-valid tampering is fatal Trust/ReceiptMismatch. Verified receipts settle
  in one atomic `Ledger::settle_work_batch` (cost = tokens * stage layers, one Spend total +
  first-seen Earns); audit uses `AuditSelector::is_selected_chain` for >1 stages else
  `is_selected`. `ChatOutcome.stages` carries ordered `StageOutcome {node, layer_lo, layer_hi,
  cost, receipt}` for whole (single stage) and ring.
- **Hot spare/cleanup/cancellation**: stage errors before any streaming delta exclude the failed
  node plus contacted stages whose cleanup Close failed/timed out (2 s each), then replan up to
  `max_attempts = 3` with fresh prompt prefill; failures after an emitted delta end with
  `NoHealthyNode` without retry/settlement. `RingCleanupGuard` tracks contacted stages and on
  future drop spawns best-effort sequential Close calls via `Handle::try_current()` with 2 s
  timeouts. Timeout/drop/Close behavior is bounded; no KV checkpoint migration.
- **Public iroh transport (`tensornet-iroh`)**: public-only `ALPN_SHARD_MUX` (8 public ALPNs = 4
  mux + 4 legacy; mesh 6 unchanged) handled by `ShardHandler`/`MuxProtocol::Shard` on the public
  router only. Server reads `ShardRequest` under `io_timeout` with stream-scoped malformed churn
  helper (8-strike), checks own-revocation denial, shares `begin_inference` admission
  (global/per-peer/per-IP concurrency, token buckets, abort budget, request_timeout,
  `InferenceAccounting`, `SendResetGuard`, shared inference metrics), calls
  `service.shard_from(remote_node, request)` cancellable on closed/stopped/timeout, validates
  replies (invalid → sanitized Internal "shard response validation failed"), and writes guarded
  replies without closing the sibling connection on stream failure. Client `IrohClient::shard`
  is public-only (mesh returns "shard RPC is unavailable in mesh mode"), checks revocation,
  validates request, acquires pooled `(node, ALPN_SHARD_MUX)` connection (no legacy fallback),
  retries open once on stale reused lease, bounds open/write/finish/read with `infer_timeout`,
  resets/stop on timeout/error via `ClientStreamGuard`, maps clean EOF to Transport and wire
  errors to Wire. 8 public ALPNs and shared admission apply; docs/config note 4 public mux
  connections per pooled client under per-IP default 32. Multi-stage/multi-round rings must tune
  shared inference defaults (`inference_rate` key burst 16 @ 0.5 s / IP 32 @ 0.25 s; abort budget
  key 8 @ 10 s / IP 16 @ 5 s; per-peer in-flight default 2) or hit `Overloaded`/rate limits.
- **Gateway**: `x_tensornet.ring` array only when `stages.len() > 1` in non-stream and SSE finish
  metadata; single-node JSON unchanged. New `NodeError::ShardConfig`/`Draft` map to 500
  `internal_error`.
- **Local evidence/residuals**: localhost QUIC/LocalNetwork tests only; no speedup/WAN/LLM-quality
  claims. M5-B defers native llama.cpp layer-shard adapter (stock 1.1.0 lacks API; workspace
  forbids unsafe), mesh sharding, generic non-reference tokenizer contract, cross-token overlap/
  direct-return routing, KV checkpoint migration, llama.cpp/quantized calibrated replay
  tolerance; TTL prune is call-driven (bounded slots/KV until next shard call); final-stage
  worker signs coordinator-supplied output_text (M6-A replay verifies reference/mock final
  output/tokens, while llama/quantized tolerance and worker-attested traces remain future work).

## Scope of M4-E-2

M4-E-2 adds connection multiplexing, a bounded client pool, a network benchmark CLI, gateway
`stream_options`/`n` handling and explicit stream reset/cancellation semantics while keeping
wire v2, directory v1/v2, mesh frames, `NodeManifest`/receipt schemas and legacy ALPN handlers
unchanged.

### ALPN capability negotiation and legacy preservation

- Six mux ALPNs are added: `tensornet.directory.v2.mux`, `tensornet.infer.v2.mux`,
  `tensornet.infer.stream.v1.mux`, `tensornet.directory.mesh.v1.mux`,
  `tensornet.infer.mesh.v1.mux`, `tensornet.infer.stream.mesh.v1.mux`. They carry the exact
  same wire frames as their legacy counterparts (directory v2 frames, wire v2 inference
  frames, mesh `MeshAuth` preamble + wire/mesh directory frames); the ALPN is the capability
  signal. Public servers advertise the mux public set + legacy `ALPN_INFERENCE`,
  `ALPN_INFERENCE_STREAM`, `ALPN_DIRECTORY`, `ALPN_DIRECTORY_V2` (directory v1 is legacy
  only); mesh servers advertise only mesh mux + legacy mesh sets (never public ALPNs).
- **Legacy handlers are preserved exactly (M4-E-1 behavior)**: single stream per connection,
  mesh pre-auth gate before `accept_bi`, `io_timeout` reads, read/write failures close the
  connection with existing codes, wrong/malformed application frames get the same terminal or
  close behavior, `finish_connection` waits `close_grace` then closes. The only addition is
  `StreamActivityGuard` accounting (`streams_accepted_total`/`streams_active`).
- The server binds with a `QuicTransportConfig` built from `IrohServerConfig`:
  `max_concurrent_bidi_streams = max_concurrent_streams` (default
  `DEFAULT_MAX_CONCURRENT_STREAMS = 16`, validated `1..=1024`) and
  `max_concurrent_uni_streams = 0` (servers never need client-initiated uni streams). The
  QUIC stream limit is the first backpressure layer; clients block in `open_bi` when at cap.

### Server multiplex loop, stream scope and accounting

- Handler structs carry a `multiplex: bool`; legacy ALPNs dispatch to the M4-E-1 handlers, mux
  ALPNs dispatch to `serve_mux_connection` (public: directory v2/infer/stream; mesh: mesh
  directory/infer/stream).
- `serve_mux_connection` holds one connection permit (`admit_connection`) for the connection
  lifetime, keeps a `JoinSet` of per-stream tasks capped by `max_concurrent_streams`
  (defense in depth on top of the QUIC limit), drains completed tasks with `try_join_next`,
  and runs a `connection_idle_timeout` timer (default 30 s) **only when the task set is empty**
  (the timer restarts after the last stream completes). Idle close is immediate
  `connection.close(0, "idle")` + `connections_idle_closed_total` (no post-local-close grace
  wait). A task panic (`JoinError::is_panic`) closes the connection with app code 5
  `APP_CLOSE_INTERNAL` `"internal error"`; all join sites inspect panics and `accept_bi`/`join`
  `None`/error paths break. On non-idle exit the loop drains tasks up to `close_grace` (a panic
  during drain closes code 5 and breaks), calls `tasks.shutdown().await` for stragglers, then
  closes `0/"done"` only if still open. Per-stream IP is captured from `connection_ip` at
  stream accept (so relay→direct upgrade is picked up by later streams).
- Each mux stream gets a `StreamActivityGuard` (increments `streams_accepted_total` +
  `streams_active`; drop decrements active even on abort/panic). Malformed/truncated/reset/read
  timeout streams are stream-scoped: no terminal frame, `send.reset(0)` + `recv.stop(0)`, and
  a shared per-connection consecutive-malformed counter increments; any successfully decoded
  frame resets it to 0; reaching `MAX_MUX_MALFORMED_STREAMS = 8` closes the connection with
  `APP_CLOSE_PROTOCOL_ERROR` (siblings settle via accounting guards). Application terminal
  results (invalid request, denials, overload/rate/abort, service errors, timeouts, write
  failures) finish only that stream; the connection closes only on admission-cap failure, peer
  close, task panic code 5, malformed churn limit, or idle close.
- Mux mesh pre-auth gate (`mux_mesh_auth_gate`) runs per stream before reading auth: on
  concurrency/rate denial it writes one structured terminal `Overloaded` error for that stream
  (`"too many in-flight mesh auth requests"` / `"mesh auth rate limit exceeded"`;
  `MeshDirectoryMessage::Error` for directory mesh, `WireBody::Error` with `request_id: None`
  for inference/stream), increments the existing metrics, stops recv without reading
  auth/request, and leaves the pooled connection/siblings alive. Legacy mesh pre-auth keeps
  pre-stream connection close codes 3/4.
- **Inference accounting guard**: every started mux inference wraps its `AbortReservation` in
  `InferenceAccounting` with explicit exactly-once settlements (`settle_response`,
  `settle_client_aborted`, `settle_writer_failed`/`settle_write_failed`) and a latched
  `mark_timeout`. Unsettled `Drop` (task abort, panic, loop shutdown) marks the reservation
  unpaid and counts `inference_aborted_by_client_total` (or `inference_write_failed_total` if a
  timeout was already latched), so the quiescent partition invariant
  `started == responses + aborted_by_client + write_failed` holds under arbitrary task aborts
  and the abort budget is consumed deterministically. Delivered timeout terminals still count
  as `responses` + `timed_out` and consume budget.
- **Typed writer/terminal outcomes and resets**: streaming writer outcomes are
  `Send(SendStream) | Stopped | Failed | ConnectionClosed`; terminal/directory writes return
  `Written | Stopped | Failed`. `send.stopped()` races `io_timeout` writes using biased
  selects; stop/failure/timeout explicitly reset the send stream (`SendResetGuard` also resets
  on task abort/panic mid-write; helper resets on failure; normal finish is disarmed before
  drop) so abandoned streams never fall back to `SendStream` drop (`finish`) and retain QUIC
  credit. The writer task has a panic-notify guard and an `AbortOnDrop` handle kept armed
  across awaits; a writer panic wakes the handler and maps to `write_failed`. Non-stream mux
  selects biased `connection.closed()`, `send.stopped()`, `timeout_at(request_timeout,
  service)`; client stop/close drops the service future and settles aborted. Streaming main
  selects biased connection close, writer-stopped notify, writer-failed notify, and timeout/
  service; done branches await the writer outcome and route deterministically (a late stop or
  close still settles abort, a failed writer settles write-failed, a successful drain writes
  the terminal).

### Client pool and RPC routing

- `pool.rs`: `ConnectionPoolConfig { idle_timeout: 20 s, max_connections: 64 }` (validated;
  `IrohClientConfig.pool`), `ConnectionPoolStats { connections_open,
  connections_opened_total, connections_reused_total, connections_replaced_total,
  connections_evicted_total, pool_full_errors_total }` via
  `IrohClient::pool_stats()`. Entries are keyed by `(NodeId, &'static [u8] mux ALPN)`; each has
  a `tokio::sync::Mutex` connect lock (single-flight connect/replacement) and a short
  `std::sync::Mutex<EntryState { connection, generation, leases, last_used }>`.
  `acquire` reuses a healthy connection when `leases > 0 || last_used.elapsed() < idle_timeout`
  (bumping reused), otherwise takes/closes the existing connection with `"pool replace"` and
  bumps replaced only if one was actually taken, then connects under `connect_timeout`. At
  capacity it evicts the LRU sole-Arc entry with `leases == 0`, unlocked state and a
  connection (`"pool evict"`, bumps evicted), purging empty entries orphaned by cancelled
  connects; if all entries are active it bumps `pool_full_errors_total` and fails closed with
  `IrohError::Io("connection pool is full of active connections")`. Failed connects remove
  their empty entry when nothing else holds it (cleanup adds no replaced/evicted bumps; an old
  connection already taken and replaced before the failed connect stays counted; returns a
  closed error if `close_all` raced). Store-after-connect re-checks `closed` and that the entry is still mapped under the
  entries lock, closing any late connection, so `close_all` and connects cannot orphan an open
  entry. `PoolLease` Drop decrements leases and only updates `last_used`/clears a closed
  connection when its generation still matches (stale lease drops never disturb a replacement);
  `invalidate` takes/closes only on generation match; `close_all` sets closed, drains entries
  and closes current connections; `connect_unpooled` checks closed before/after connect.
- `IrohClient` routes directory v2, mesh directory, non-stream and streaming RPCs through mux
  ALPNs with the pool. Initial acquire uses `connect_timeout`; everything after (open_bi,
  stale-retry, request write, exchange) runs inside the existing `manifest_timeout` /
  `infer_timeout`, so queued `open_bi` at the server stream cap is bounded and cancellable.
  `open_mux_stream` retries once only when the lease was reused and `open_bi` failed (invalidates
  + drops + re-acquires inside the same RPC budget, opens once more); a fresh lease open failure
  invalidates and returns `IrohError::Io(context: err)` without reconnecting; all retry/reacquire
  errors are mapped to `Io` (never raw `Connect`). `ClientStreamGuard` resets the request send
  half and stops recv unless a terminal frame completed, so timeouts/cancellation/protocol
  errors do not leave truncated requests or hold credit on pooled connections; normal terminal
  paths disarm it. Deltas channel/disconnect handling and all existing error strings are
  preserved.
- **Uniform fallback predicate**: only an initial mux `pool.acquire` returning
  `IrohError::Connect` triggers unpooled legacy fallback. `Timeout`, pool-full/closed `Io`, and
  any post-connect/open/exchange error never downgrade.
  - Directory: mux v2 connect rejection → legacy v2 unpooled; legacy v2 initial Connect
    rejection → legacy v1 unpooled; legacy v2 timeout/exchange errors propagate (no v1).
  - Mesh directory/inference/stream: mux ALPN Connect rejection → matching legacy mesh ALPN
    (directory: `ALPN_DIRECTORY_MESH`; inference/stream: `ALPN_INFERENCE_MESH`/
    `ALPN_INFERENCE_STREAM_MESH`); other errors propagate.
  - Public inference/stream: mux Connect rejection → `ALPN_INFERENCE`/`ALPN_INFERENCE_STREAM`.
  - Legacy connections are one-shot, closed after the exchange/timeout, not pooled; legacy
    v1 directory keeps its `manifest request timed out` message; RPC timeout messages unchanged.

### Metrics, configuration and tuning

- `ServerMetricsSnapshot` now has 26 fields: adds `streams_active` (gauge accepted streams
  executing handlers, legacy + mux), `streams_accepted_total` (every accepted stream), and
  `connections_idle_closed_total` (server mux idle closes only). `mesh_auth_attempts_total` is
  per legacy connection / per mux stream; `inference_aborted_by_client_total` includes stream
  cancellation and accounting-guard fallback for aborted/panicked tasks;
  `inference_write_failed_total` includes writer-task panic/failure and unsettled timeout
  guards.
- `App close codes`: 1 protocol error (also malformed churn limit), 2 io timeout, 3 overloaded
  (legacy connection cap/pre-auth concurrency), 4 rate limited (legacy pre-auth mesh rate),
  5 internal task failure (mux stream task panic).
- Defaults: `IrohServerConfig.max_concurrent_streams = 16`,
  `connection_idle_timeout = 30 s`, `AbuseConfig.max_connections_per_ip = 32` (raised from 16
  to fit up to ~8 pooled clients × 4 public mux ALPN connections (infer/stream/directory/shard) behind one NAT/host while
  using half the global 64 cap; tunable for larger NAT/CI hosts); client
  `ConnectionPoolConfig::default() = { 20 s, 64 }`. Pool idle 20 s < server mux idle 30 s;
  legacy `close_grace` remains 2 s; QUIC keepalive/path defaults are preserved by the transport
  config builder.

### Gateway streaming options and `bench-net`

- Gateway `ChatCompletionRequest` accepts `stream_options: { include_usage: bool? }`
  (deserialization validates the shape; both true/false/absent accepted) and `n: i64?`.
  `n` absent or 1 is accepted; any other integer (0, 2, >u32, negative) returns HTTP 400
  `invalid_request_error` with exact message
  `n must be 1 (multi-choice n>1 is not supported), got {n}`. Malformed JSON types (number
  `stream_options`, string `include_usage`, string/float `n`) are JSON rejections mapped to
  400. The verified SSE finish chunk always emits `usage` + `x_tensornet` regardless of
  `include_usage`.
- CLI `bench-net` validates peer ticket, prompt, model id, max tokens (1..=256), requests
  (1..=10000), concurrency (1..=256, ≤ requests), warmup (0..=100) before binding; binds an
  ephemeral `IrohClient` (offline direct or online relay/n0, optional bind, default pool/
  timeouts); times one directory query; requires the peer's own manifest (`node_id == peer`,
  `verify_at(now)`) and selects `--model` or the first model; runs sequential warmup then
  `concurrency` JoinSet workers pulling indices from an `AtomicU32` (first error stops issuing,
  `abort_all`, drain remaining, return first error; `client.close()` always runs). Each attempt
  builds a fresh `InferRequest`; streaming uses a bounded(64) channel drained by a task whose
  delta count is awaited even on error. Only `NetError::Remote(Overloaded)` with message
  `"inference rate limit exceeded"` or `"too many in-flight requests"` is retried with
  50 ms→500 ms backoff inside a 150 s `DEFAULT_INFER_TIMEOUT` per-request deadline; other
  errors abort. Every response is verified before counting: request id, exactly one receipt
  via `verify_chain(request_id, &[receipt], Some(model.layers))`, signer == peer, manifest
  `verify_at(now)`, receipt model digest == manifest model digest, engine digest == manifest
  engine digest, input digest == `messages_digest(request.messages)`, output digest ==
  `digest(output bytes)`, `response.completion_tokens == receipt.body.accepted_tokens <=
  max_tokens`. Latency stats (nearest-rank percentiles, 3 decimals) use only the final
  successful attempt; tokens counted are signed `accepted_tokens`. Output fields: peer, model,
  mode, prompt, max_tokens, requests, warmup, concurrency, wall_ms, throughput_rps,
  latency_ms {min,p50,p95,p99,max}, retries_total, overload_rejections_total,
  completion_tokens_total, output_tokens_per_second, stream_deltas_total, directory_ms, pool.

### Multi-mesh research note (deferred)

Single mesh per process remains a deliberate invariant (ALPN sets are fixed per endpoint,
`MeshDirectoryCache` is bound to one `MeshId`, pool keys have no mesh dimension, and
server/client handlers hold one mesh invite/delegation). Supporting multiple memberships would
need per-mesh endpoint handles or mesh-tagged ALPNs, per-mesh caches/schedulers/revocation
isolation in `NodeState`/`IrohClient`, mesh-scoped connection-pool keys, and an operator model
for which mesh a request may use. Deferred to future work/M6; documented so embedders do not
assume multi-mesh routing.

### M4-E-2 simplifications and residuals (explicit)

- **Lazy pool idle**: there is no background reaper; idle entries are replaced lazily on
  acquire (or by server idle close/`close_all`). `connections_open` is a healthy gauge; closed
  entries are cleared on acquire/lease drop/`close_all`. Bounded by `max_connections`; active
  full pools fail closed.
- **Legacy fallback**: probes the mux ALPN first on initial Connect rejection, has no
  capability cache, and always uses unpooled one-shot legacy connections; old peers never get
  multiplexing; old clients keep hitting legacy server handlers unchanged (v1 directory is
  legacy only). Post-connect mux protocol errors do not downgrade.
- **Mux failure scope**: malformed/truncated/reset/cancelled read streams are stream-scoped
  (unlike legacy close-on-protocol-error) and bounded by the per-connection 8-strike churn
  limit, stream cap, QUIC windows, `io_timeout`, rate/concurrency gates and idle timeout;
  malformed streams are not charged to directory/inference token buckets directly. Structured
  mux mesh pre-auth errors are written without reading auth/request; validated requests fit
  the 1.25 MB QUIC stream window, but a hypothetical raw frame up to the 4 MiB wire cap could
  still be mid-write when the server stops recv, surfacing a transport error instead of the
  structured denial (normal clients unaffected).
- **Abort/classification**: stream stop (`send.stopped`) is classified client-abort before
  service completion; write errors/timeouts are write-failed; late stops/terminal stops follow
  typed outcomes; task abort/panic settles via the accounting guard. There is still no partial
  billing or hard llama-server cancellation (M6), and the abort-budget/limiter tables remain
  in-memory/process-local.
- **Backpressure**: bounded channels, QUIC stream/window defaults, server stream cap, pool cap
  and `--concurrency` are the knobs; no custom flow-control tuning UI.
- **Per-IP connection cap**: default 32 fits pooled clients behind NAT but is not a Sybil
  defense; pre-handshake filtering and relay-only per-IP controls remain out of scope (M6).
- **Benchmarks/gateway**: `bench-net` retries only rate/in-flight Overloaded responses; other
  failures abort; per-attempt latency excludes retry backoff. Local loopback numbers are local
  evidence only (unoptimized dev build); no WAN results claimed. `n>1` multi-choice streaming
  is rejected, and gateway HTTP rate limits are not implemented (M6).

## Scope of M4-E-1

M4-E-1 builds on M4-D-2, which adds opt-in private meshes while keeping public M4-D-1
ALPNs/frames/caches, manifest schema 1, wire v2, streaming and the M2–M4-C trust loop
unchanged:

1. **Mesh records and cache (`tensornet-net::mesh`)**: `MeshId` is the mesh authority's
   Ed25519 node id. Authority-signed `MeshInvite`/`SignedMeshInvite`
   (`tensornet.mesh.invite.v1`: schema 1, `mesh_id`, `invitee`, `issued_unix_ms`,
   `expires_unix_ms`, 16-byte non-zero `nonce`; TTL <= 30 days, 5 min future-skew, expiry)
   and `MeshRevocation`/`SignedMeshRevocation` (`tensornet.mesh.revocation.v1`: schema 1,
   `subject` = `Member(NodeId)` or `Invite([u8; 16])`, `issued_unix_ms`, `reason`; permanent,
   frozen variant/field order) define membership and authority revocation.
   `MeshDelegation` (`tensornet.mesh.delegate.v1`) is an invitee-signed proof binding an
   ephemeral delegate endpoint id to the authority-signed invite. `MeshMember` pairs a signed
   invite with the member's signed manifest (`invite.mesh_id == expected`, `invite.invitee ==
   manifest.node_id`, both valid at `now`); `MeshDirectoryView` carries bounded members and
   revocations with structural validation and `verified_members_at`/`verified_manifests_at`.
   `canonicalize_mesh_revocations` verifies inputs, keeps the smallest `(issued_unix_ms,
   signature)` per subject, accepts duplicates/canonical losers, rejects >64 distinct subjects,
   and returns subject-sorted records.
2. **Single-mesh bounded cache**: `MeshDirectoryCache` is constructed for one `MeshId` and
   never mixes meshes (`merge_view` returns `MeshIdMismatch` without mutation).
   `pin_self(node_id, invite_nonce)` (first-wins) reserves the local member slot, pins the
   accepted invite nonce for that node (`PinnedInviteMismatch` rejects other nonces), and makes
   `Member(node_id)`/`Invite(nonce)` self-subject revocations bypass capacity. Bounds:
   64 remote members + 1 pinned own member; 64 remote full revocation records + pinned
   self-subject records (max 66 stored) + up to 64 local revocation-subject tombstones for
   valid remote revocations that could not be stored at capacity. Tombstones are local
   enforcement only (not gossiped, no full record). `observe_member` applies deterministic
   manifest freshness/tie-break (`(manifest.signature, invite.signature)`), drops revoked
   nodes/invites, prunes expired remote members at capacity, and never prunes the pinned
   member. `observe_revocation` keeps canonical earliest records per subject, removes the
   matching member (by node or invite nonce) even at capacity, tombstones when room remains,
   and returns `CapacityReached` when a remote full record cannot be stored.
   `merge_view` applies revocations before members, skips every per-record rejection
   (including pinned mismatch), returns `MeshMergeOutcome.revoked_subjects` containing every
   valid revocation subject observed in the view (including capacity-rejected ones), and
   skips members revoked by the outcome/cache/tombstones. `members_at`/`manifests_at` filter
   valid non-revoked records sorted by `NodeId`; `revocations()` sorts by subject;
   `directory_view_at` builds a `MeshDirectoryView`; `is_revoked` checks stored records +
   tombstones; `is_active_member` and `pinned_member_active` support admission/serving.
3. **Mesh wire protocol (`tensornet-iroh::mesh`)**: dedicated ALPNs
   `tensornet.directory.mesh.v1`, `tensornet.infer.mesh.v1`,
   `tensornet.infer.stream.mesh.v1` (at M4-D-2 public nodes advertised four public ALPNs; M5-A expands the public set to eight incl. mux + shard; mesh
   nodes advertise only the three mesh ALPNs). Version-1 frames reuse the shared internal
   versioned framing helpers with a parameterized max size: auth frame `MeshAuth { delegation }`
   maximum 8 KiB; directory frame `MeshDirectoryMessage::{SyncRequest(MeshSyncRequest {
   delegation, offers }), SyncResponse(MeshDirectoryView), Error(RemoteError)}` maximum
   256 KiB, caps 64 members/64 revocations. Validation uses `MeshDirectoryView::validate_structure`
   plus delegation structural checks (invite structure, 64-byte invite signature, 64-byte
   proof) for auth and sync messages and requires `delegation.invite.mesh_id() ==
   offers.mesh_id`; time/signature verification runs in handlers/cache. `pack_mesh_view(view,
   required_member, fits)` preserves mesh id, inserts the first member matching
   `required_member` first (errors propagate), then revocations, then remaining members,
   trimming optional records by exact encoder validation/frame budget.
4. **Mesh runtime + shared cache (`tensornet-iroh::server`, `client`, `endpoint`)**:
   `IrohNode::start_mesh` binds mesh-only ALPNs, validates invite (`invitee == node id`,
   signed/unexpired), canonicalizes/seeds initial mesh revocations after `pin_self`, rejects
   own revoked membership, observes its own `MeshMember` from `ManifestSource`, and serves
   mesh directory + inference handlers. `MeshServerConfig`, `MeshClientConfig`,
   `MeshCacheHandle` are public; `IrohNode::mesh_cache_handle()` returns an opaque shared cache
   handle, and `IrohClient::bind_mesh_with_cache` binds a mesh client against it (CLI uses
   this so node + coordinator client share observations); `bind_mesh` uses a private pinned
   cache. Directory handler reads one request under `io_timeout`, checks own membership,
   rejects foreign offers mesh id (`InvalidRequest, "mesh id mismatch"` before admission),
   admits caller delegation (`delegate == connection.remote_id()`, invite valid/unexpired,
   mesh match, caller member/invite not revoked; else `HandlerFailed, "mesh admission denied"`),
   merges offers, denies callers revoked by the merge outcome/cache, re-checks own membership
   with the outcome/cache, refreshes own source manifests (filters own node), observes own
   member with pinned invite, requires `pinned_member_active`, packs with required own member,
   and returns `SyncResponse` (source/packing failures `Internal`). Inference handlers (shared
   with public mode) read a `MeshAuth` frame then one bounded wire-v2 request under
   `io_timeout`; frame read/decode/timeout failures close like the public path; after a
   decoded request, delegation/own-membership failures write one terminal wire-v2 Error with
   the request id (`mesh admission denied` / `mesh membership is revoked or expired`) before
   limiter/service; own membership is re-checked before service in mesh mode. Mesh limiter
   keys on invitee node id (delegates for one invitee share the per-peer cap). Mesh client
   directory queries use only `ALPN_DIRECTORY_MESH`, offer cache + delegation, require a
   mesh-matching response containing the bootstrap's own valid active member, merge, re-check
   own membership, and return active manifests + empty public revocations; mesh inference
   requires own membership valid and target `is_active_member`, writes `MeshAuth` then the
   unchanged wire-v2 request on mesh ALPNs (no public fallback). `add_mesh_revocation` seeds
   a mesh client cache (public mode returns `IrohError::Mesh`).
5. **Mesh tokens + CLI**: `tensornet-mesh-invite-v1:` / `tensornet-mesh-revoke-v1:` tokens
   (lowercase hex postcard, max 4 KiB, structure/signature-length validation on decode,
   crypto/time at use). CLI adds `tensornet id --identity-key <path>` (load/create worker key,
   print full node id), `tensornet mesh init --mesh-key <path>` (load/create authority key,
   print mesh id), `tensornet mesh invite --mesh-key <path> --invitee <node-id> [--ttl-hours
   1..=720]` (existing authority key only, random non-zero nonce, prints token/mesh/invitee/
   invite id/expiry/old-invite rotation hint), `tensornet mesh revoke --mesh-key <path>
   (--member <node-id>|--invite-id <32-hex>) [--reason ...]` (existing key only; canonical
   earliest reason), and `serve --p2p --mesh-invite <token>` (requires `--p2p`; manual
   preflight requires existing `--identity-key` with dedicated help) plus repeatable
   `--mesh-revocation <token>` (requires `--mesh-invite`). Preflight runs before bind/engine:
   reject public `--revocation` mix, decode/verify invite + mesh revocations same mesh,
   canonicalize/cap 64 distinct, reject own revoked member/invite, load existing worker key
   only, require invitee match; then start mesh node and bind client with ephemeral key +
   worker-signed delegation sharing the node cache; banner shows private-mesh tier, mesh id,
   mesh revocation count; Ctrl-C cleanup unchanged.

## Scope of M4-D-1 (delivered; public mode unchanged)

M4-D-1 hardens directory discovery while keeping `NodeManifest` schema 1, directory protocol
v1, wire v2, streaming, receipt schema, and ledger unchanged:

1. **Revocation records**: `tensornet-net::revocation` defines `Revocation`/`SignedRevocation`
   (schema 1, `tensornet.revocation.v1`, self-signed only, reasons retired/compromised/
   superseded, permanent, 5 min future-skew rejection, 64-byte Ed25519 signature) and
   `RevocationError`; `tensornet-revoke-v1:` tokens (max 4 KiB) are encoded/decoded in
   `tensornet-iroh::ticket` and verified at use sites.
2. **Freshness + bounded cache**: `tensornet-net::directory` adds `DirectoryView`,
   `ObserveOutcome`, and a bounded `DirectoryCache` (64 remote manifests + 64 remote
   revocations, plus an optional pinned local node id whose own valid manifest and revocation
   are retained outside the remote caps so a running node can never be crowded out of
   refreshing its manifest or observing its own revocation). Signed
   `issued_unix_ms` is the per-node monotonic sequence: older manifests are `Stale`, identical
   records `Unchanged`, newer `Updated`, and equal-issue conflicts keep the lexicographically
   smaller signature so merge order is deterministic. Valid revocations remove cached
   manifests and block re-observation; one canonical revocation per node is kept (smallest
   `(issued_unix_ms, signature)`); expired manifests are pruned for capacity before
   `CapacityReached`; revocations apply before manifests in `merge_records`, which also blocks
   same-merge manifest resurrection for valid revocations that could not be stored at
   capacity. `DirectoryView::verified_manifests_at(now)` filters invalid records and revoked
   nodes. `Directory` gains a default `directory_view()`; `LocalNetwork` implements
   `revoke()`/`revocations()`, hides revoked nodes from directory views, and rejects direct
   inference to them.
3. **Directory protocol v2 gossip**: `tensornet-iroh` adds ALPN
   `tensornet.directory.v2` with `DirectoryMessageV2::{SyncRequest(DirectoryView),
   SyncResponse(DirectoryView), Error}` (same 256 KiB frame cap, version 2, 64/64 record caps,
   shared `pack_directory_view` frame-budget packing with required own record first,
   revocations before manifests, deterministic `NodeId` ordering). `IrohNode` keeps a
   `Mutex<DirectoryCache>`: v2 sync merges offers, refreshes own manifests from
   `ManifestSource`, serves a packed snapshot that always includes its own valid manifest or
   own valid revocation, and fails closed once its own identity is revoked (drops its own
   manifest and serves its own revocation first in v2 snapshots while still relaying other
   cached non-revoked manifests; v1 errors; inference returns
   `HandlerFailed("node identity is revoked")`).
   Startup (`start_with_revocations`) validates initial revocations and rejects invalid/future/
   >64/own-identity entries. The legacy v1 handler remains for old peers and serves bounded
   cached non-revoked manifests. `IrohClient` keeps a `DirectoryCache` across queries, offers
   its packed cache in v2 sync, applies response revocations then manifests, requires the
   responder's own valid manifest or revocation, falls back to v1 only when the v2 connect
   fails, seeds revocations with `add_revocation`, and refuses known-revoked inference targets.
4. **Coordinator + CLI**: `Coordinator::models`/`prepare_chat` consume
   `Directory::directory_view()` and `verified_manifests_at(now)`, excluding revoked nodes
   before model lookup/conflict/placement/preauth. CLI adds `tensornet revoke --identity-key
   <path> [--reason retired|compromised|superseded]` (loads an existing key, prints token) and
   `serve --p2p --revocation <token>` (repeatable, verified before binding, seeded on both
   `IrohNode` and `IrohClient`).

## M4-C streaming scope (delivered)

M4-C made token streaming real end-to-end while keeping the M2–M4-A trust loop, wire v2 /
directory v1 schemas, receipt schema, manifest protocol, and ledger unchanged:

1. **Streaming engines**: `Engine::generate_stream` forwards bounded text deltas
   (`tokio::sync::mpsc::Sender<String>`, capacity 64) and returns the same final `Generation`
   (complete text + token counts). `MockEngine` streams per word; `LlamaServerEngine` requests
   `stream: true` + `stream_options: {"include_usage": true}` from llama-server and parses the
   chunked SSE response incrementally. Retry-once and timeout rules match non-streaming but
   never retry after any delta was forwarded.
2. **Streaming worker and transports**: `Worker::handle_infer_stream` shares validation and
   receipt logic and signs the same receipt over the complete assembled output;
   `NodeService::infer_stream` / `NodeTransport::infer_stream` gain default full-output
   fallbacks split into legal `<= 64 KiB` chunks; `LocalNetwork` round-trips each chunk through
   wire `StreamChunk` frames; `tensornet-iroh` adds ALPN `tensornet.infer.stream.v1` while
   keeping non-streaming `tensornet.infer.v2` unchanged.
3. **Coordinator streaming**: `prepare_chat` runs all validation/manifest/placement/credit
   preflight without any worker RPC; `chat_prepared_stream` forwards deltas tentatively, may
   fall back to another candidate only while zero deltas were emitted, verifies the final
   receipt/settles/audits only at completion, and suppresses settlement on verification
   failure or consumer disconnect.
4. **Incremental gateway SSE**: preflight errors keep their HTTP status codes before SSE
   starts; content chunks are delivered as produced; the final chunk with `finish_reason:
   "stop"`, `usage`, and `x_tensornet` (`verified: true`) plus `[DONE]` is emitted only after
   verification and settlement. A failure after streaming started emits one SSE error event
   and ends without a finish chunk or `[DONE]`.

M4-B delivered the real iroh/QUIC P2P transport (same Ed25519 key for `NodeId` and endpoint,
signed manifest directory bootstrap on `tensornet.directory.v1`, wire v2 inference on
`tensornet.infer.v2`, timeouts/limiter, peer tickets, `serve --p2p`). M4-A's
transport-independent foundations remain in place and are used by both `LocalNetwork` and
`tensornet-iroh`:

1. **Persistent node identity** (`tensornet-identity`): Ed25519 key files with atomic `0600`
   creation and strict private-directory/symlink/owner/TOCTOU checks; the CLI opts in with
   `--identity-key`.
2. **Signed node manifests** (`tensornet-net::manifest`): schema-versioned body with issue /
   expiry times, signed under `tensornet.manifest.v1`; `LocalNetwork::register` verifies
   before insert and the coordinator filters invalid entries returned by any `Directory`.
3. **Framed wire contract v2** (`tensornet-net::wire`): length-prefixed, versioned frames with
   request/response/remote-error/stream-chunk bodies, hard size limits checked before
   allocation, bounded message/content validation shared from `tensornet-core`, and async
   `read_frame`/`write_frame` over any `AsyncRead`/`AsyncWrite` (used by loopback and iroh).
4. `LocalNetwork` now round-trips request, response, **and error** frames through this exact
   contract locally; `RequestId` is validated on deserialization.

The M2/M3 local trust loop and the real llama.cpp worker are unchanged in behavior:

- a worker generates text with a supervised `llama-server` child process serving a GGUF model
  over a private Unix domain socket, or with the deterministic mock engine;
- the worker pins the model before launch: bounded GGUF metadata scan + streaming BLAKE3
  digest -> content-addressed `ModelManifest` -> `ModelProfile`;
- the worker signs a receipt binding request messages, output, model digest (GGUF BLAKE3),
  and engine digest (binary BLAKE3 + context/thread configuration);
- the coordinator, ledger, audit lottery, CLI, and gateway work as before; the CLI adds
  `demo`/`serve --identity-key` (`bench` is unchanged from M3). M4-C adds streaming through
  the gateway and coordinator while leaving non-streaming behavior unchanged.

Still local/in-memory: ledger, audit lottery, public directory freshness/revocation state,
private-mesh member/revocation/tombstone state and M4-E-1/E-2 rate/abort/connection/pool state
(lost on restart), public tier only for the gateway (private meshes are separate
access-controlled groups, not TEE tiers); no multi-mesh membership per process, no TEE/crypto tiers or OS sandbox (M6). M5-A delivers a
reference shard ring/speculative coordinator/multi-stage receipts (M5-B native llama.cpp shard
adapter and mesh sharding deferred); M4-E-2 delivered mux multiplexing and
client connection pooling; legacy peers and legacy fallback connections remain unpooled
one-shot, and WAN/scale benchmark evidence remains future/M6.
M4-E-1 adds bounded in-process abuse controls, prompt inference cancellation and server
metrics at the iroh protocol boundary (see the M4-E-1 section below).

## Crate graph

```
tensornet-core          types, activation tensors/F16, shard I/O, postcard codec, receipt body, shared limits (no I/O)
tensornet-crypto        Ed25519 identities, BLAKE3 digests, SignedReceipt
tensornet-identity      TNID key files, atomic 0600 creation, NodeKey/TransportSecret (M4-A/B)
tensornet-trust         verify_chain, AuditSelector (single + chain), seed/beacon types, LocalBeacon
tensornet-store         private local state dir, single-writer lock/claim, checksummed WAL + atomic snapshots (new in M6-B)
tensornet-ledger        credits + stake + append-only journal, atomic batch settlement, optional durable snapshot+WAL ledger
tensornet-sched         fit-first whole-model ranking + ring placement
tensornet-engine        Engine trait + MockEngine + ShardEngine/DraftProposer + deterministic ReferenceShardEngine
tensornet-audit         AuditRecord universal validation/audit_id, DeterministicReplay (mock whole + reference whole/ring), bounded AuditStore snapshot+WAL
tensornet-llama         GGUF scanner, ModelManifest, Unix HTTP client (incl. incremental streaming), SSE engine, LlamaServerEngine
tensornet-net           transport/service traits, directory/mesh/revocations (+validated snapshot state), manifests, wire v2, shard RPC/frame codec, LocalNetwork
tensornet-iroh          iroh/QUIC transport: IrohNode/IrohClient, legacy+mux ALPNs incl. public-only shard, pool, directory/mesh (+state constructors/handles), tickets/revocation/mesh tokens
tensornet-node          Worker shard sessions + receipts, ring coordinator (speculation/streaming/hot-spare/trace), audit gate + audit store append + scoped slash + canary, LocalSwarm/ledger builders
tensornet-gateway       axum router: /health, /v1/models, /v1/chat/completions (JSON + incremental SSE)
tensornet-cli           `tensornet` binary: demo (audit_replay/audit_id), serve, bench-net, id, revoke, mesh init|invite|revoke, bench, --identity-key, --state-dir
```

Rules:

- `tensornet-core` is pure data: it has no workspace dependencies and performs no I/O.
- Dependencies point downward in the list above (plus crypto/trust/store are leaves of node).
  `tensornet-identity` depends only on `tensornet-crypto` (plus small syscall/file helpers);
  `tensornet-store` depends only on blake3/libc/rustix/thiserror (no workspace crates, no transport/node deps); `tensornet-ledger` and
  `tensornet-audit` depend on `tensornet-store`; `tensornet-net` owns transport-agnostic signed
  manifests, traits, the inference wire contract, and validated directory/mesh cache snapshot
  state (depends on `tensornet-store`); `tensornet-iroh` depends on `tensornet-net` +
  `tensornet-store` + iroh and implements the traits; `tensornet-audit` depends on
  core/crypto/trust/engine/store only; `tensornet-node` depends on traits + audit + store, not
  on iroh; `tensornet-cli` wires iroh/store/ledger/audit into `serve`/`demo`.
- `unsafe_code = "forbid"` workspace-wide; every crate also has `#![forbid(unsafe_code)]`.
  `tensornet-llama` currently requires Unix (Unix domain sockets); other platforms fail at
  compile time with an explicit message.
- `postcard` is the only wire/signed encoding: deterministic field order, explicit schema
  version fields, trailing bytes rejected on decode. Wire frames add a fixed big-endian
  length prefix and version header around the postcard body.
- Only `tensornet-llama` performs process supervision; the rest of the workspace depends on
  the `Engine` trait, not on llama.cpp.

## Request lifecycle

```
client ──► gateway: validate model id + messages + max_tokens (1..=256), estimate context tokens
              │
              ▼
Coordinator::prepare_chat (no worker RPC)
  1. validate request
  2. read signed manifests from Directory; verify signature + validity at now and discard
     invalid/tampered/expired/future-dated entries
  3. find the model by id; reject conflicting digests among verified manifests
  4. filter candidate nodes that host the model (id + digest) into a node→manifest map
  5. pre-authorize credits: max_cost = max_tokens * model.layers
  6. choose_whole_model: best fit by smallest sufficient usable memory
  7. rank candidates (max 3 attempts) and allocate the RequestId
              │
              ├── non-streaming: chat_prepared / Coordinator::chat
              │     send InferRequest via NodeTransport::infer (one connection per RPC);
              │     on error try next fitting node; then finish_request
              └── streaming: chat_prepared_stream / Coordinator::chat_stream
                    per attempt: forwarder task moves non-empty deltas from an attempt
                    channel to the caller channel while tracking `emitted`;
                    transport.infer_stream(node, request) streams deltas;
                    on error: fall back only if `emitted == false`; once any delta was
                    forwarded return NoHealthyNode without retry; caller disconnect returns
                    Transport("stream consumer disconnected") without settlement;
                    on Ok(response): finish_request once
Worker (streaming): Engine::generate_stream forwards deltas to the transport while
  building the final Generation; Worker signs the same ReceiptBody over the complete
  output/token counts and returns InferResponse
finish_request (no further I/O):
       - response.request_id matches
       - receipt signer == selected node
       - verify_chain(receipt, Some(layers))
       - model/engine/messages/output digests match
       - accepted_tokens == completion_tokens <= max_tokens
       - settle_work atomically (client available -> worker earned)
       - AuditSelector::is_selected(seed, receipt)
return ChatOutcome
```

On transport/handler error the coordinator tries the next fitting node (max 3 attempts) and
reports `NoHealthyNode { attempts, last }` if all fail. A failed request never moves credits.
Streaming follows the same settlement rule: verification and settlement happen only after the
terminal response arrives, and chunks forwarded before that are tentative.

## M4-D-1 directory freshness, revocation and bounded gossip

### Revocation records and directory cache (`tensornet-net`)

`Revocation { schema: 1, node_id, issued_unix_ms, reason }` with
`RevocationReason { Retired, Compromised, Superseded }` is signed only by `node_id` under
`tensornet.revocation.v1` (`domain || postcard(revocation)`); `SignedRevocation::sign`
rejects a foreign subject and `verify_at(now)` checks schema/issued, rejects
`issued > now + 5 min`, requires a 64-byte Ed25519 signature, and never expires.
`DirectoryView { manifests, revocations }` is the transport-independent snapshot;
`verified_manifests_at(now)` verifies revocations then manifests and drops manifests whose
node is validly revoked.

`DirectoryCache` is a bounded in-memory state machine (`MAX_DIRECTORY_MANIFESTS = 64` remote
manifests, `MAX_DIRECTORY_REVOCATIONS = 64` remote revocations, BTreeMaps ordered by
`NodeId`). A cache can pin one local node id via `pin_node(node_id)` (first pin wins;
`IrohNode` pins its own endpoint id): that node's own valid manifest and revocation are
retained outside the remote caps, so filling the remote caches cannot evict an expired own
manifest before refresh or defeat runtime self-revocation; wire messages still carry at most
64 manifests/revocations via `pack_directory_view` with the pinned own record required. Rules:
- `observe_manifest` verifies at `now`; revoked nodes return `Revoked`; identical records
  `Unchanged`; lower `issued_unix_ms` `Stale`; equal issue with a different signature keeps
  the lexicographically smaller signature (`Updated` if it wins, else `Stale`); higher issue
  `Updated`; a new remote node prunes expired remote manifests (`expires_unix_ms < now`) when
  the 64-remote cap is full before returning `CapacityReached` (the pinned own slot is never
  pruned or counted against the remote cap).
- `observe_revocation` verifies at `now`; keeps one canonical record per node (smallest
  `(issued_unix_ms, signature)`); accepting/updating removes the cached manifest for that
  node; a new remote subject at the 64-remote cap returns `CapacityReached` after removing any
  cached manifest for the subject, without storing the revocation (the pinned own slot is
  never counted against the remote cap).
- `merge_records(view, now)` applies revocations before manifests, ignoring per-record
  errors/stale/capacity, and skips manifests for subjects whose valid revocation could not be
  stored at capacity during that merge (same-merge anti-resurrection; long-term resurrection
  after capacity drops is a documented bounded-cache residual).
- Snapshots (`manifests_at`, `revocations`, `directory_view_at`) are sorted by `NodeId` and
  exclude expired/revoked manifests.

`Directory` keeps `manifests()` and adds a default `directory_view()` (manifests + empty
revocations). `LocalNetwork` stores revocations in an `RwLock<BTreeMap>`, adds `revoke()` and
`revocations()`, filters revoked entries from `manifests()`/`directory_view()`, and rejects
direct `infer`/`infer_stream` to revoked nodes with `Handler("node identity is revoked")`.
`NetError::InvalidRevocation(RevocationError)` reports invalid revocation inputs.

### Directory protocol v2 and gossip (`tensornet-iroh`)

`tensornet.directory.v2` frames (`DIRECTORY_V2_VERSION = 2`, same 4-byte length prefix and
256 KiB cap as v1) carry `DirectoryMessageV2::{SyncRequest(DirectoryView),
SyncResponse(DirectoryView), Error}`. Validation caps manifests and revocations at 64 each
and checks structure + 64-byte signature lengths; signature/time checks happen in handlers.
Framing uses shared internal `encode_versioned`/`decode_versioned` helpers, keeping v1
messages/codecs unchanged and version-isolated. `pack_directory_view(view, required, fits)`
builds a frame-fitting snapshot: the required node's manifest/revocation is inserted first
and must fit; remaining revocations are considered before remaining manifests; optional
records that don't fit are skipped. Client and server both use it with the exact v2 message
encoder as the `fits` predicate.

`NodeState` owns `directory: Mutex<DirectoryCache>` with short critical sections (poison
recovered, never held across awaits) and `own_identity_revoked()`. `IrohNode::start` delegates
to `start_with_revocations(..., revocations)`. Startup fetches and validates initial source
manifests (fetch errors → `IrohError::Manifest`, invalid/mismatched source manifests or
timeout → `IrohError::Config`), validates initial revocations (invalid/future, >64/capacity,
or own identity → `IrohError::Revocation`), and seeds the cache after pinning its own node id.
Router accepts v2 alongside v1 inference/streaming/directory handlers:

- v2 `handle_directory_v2`: accept stream/read one `SyncRequest` under `io_timeout`; wrong
  kind → `Error(InvalidRequest)`; decode/IO failure closes connection. `directory_v2_response`
  locks the cache briefly to merge offers, refreshes source manifests via
  `fresh_source_manifests` under `io_timeout`, observes them, snapshots the view, requires
  own manifest (not revoked) or own revocation (revoked), packs with `Some(own_id)` and writes
  the packed `SyncResponse` under `io_timeout` then closes with `close_grace`.
- v1 `handle_directory`: same framing/error behavior; `directory_v1_response` refreshes source
  manifests, updates the cache, returns `Error(Internal, "node identity is revoked")` if own
  identity is revoked, otherwise packs cached non-revoked manifests with required own manifest
  into `ManifestResponse` under the v1 frame cap.
- Inference handlers check `own_identity_revoked()` after reading a `Request`: revoked nodes
  return terminal `Error(HandlerFailed, "node identity is revoked")` without invoking the
  service (streaming sends no chunks; permit not acquired).

`IrohClient` keeps `directory: Mutex<DirectoryCache>` across queries. `add_revocation`
verifies/observes at now (invalid/future/capacity → `IrohError::Revocation`). Directory query
per peer (`fetch_directory_from`) tries v2 connect; on v2 connect failure it falls back to
`sync_v1_from`; a v2 connect that succeeds but yields a protocol/remote error does not
downgrade. `sync_v2_on_connection` packs the client cache snapshot as offers (no required
node), writes `SyncRequest`, reads `SyncResponse`, requires the responder's own valid
manifest or own valid revocation at now, then merges revocations before manifests. Invalid
extras/stale/revoked/capacity records are ignored per record. `sync_v1_from` keeps the legacy
`ManifestRequest` flow, requires the bootstrap's own valid manifest, fails if the bootstrap is
locally known revoked, and merges manifests via `observe_manifest`. `directory_view()` keeps
the existing concurrent query loop (straggler grace, overall timeout, error summary) and
returns `directory_view_at(now)`; `manifests()` returns its manifests. `infer`/`infer_stream`
return `Transport("node identity is revoked")` before dialing known-revoked targets.
`ticket` adds `tensornet-revoke-v1:` tokens (max 4 KiB) with structural decode and caller-side
`verify_at`.

### Coordinator and CLI (`tensornet-node`, `tensornet-cli`)

`Coordinator::models` and `prepare_chat` call `Directory::directory_view()` and
`verified_manifests_at(now)`; existing unique-model/conflict/dedupe/placement/preauth logic is
unchanged, so revoked hosts never become candidates. `tensornet revoke --identity-key <path>
[--reason retired|compromised|superseded]` loads an existing `NodeKey` (never creates one),
signs a self-revocation at current time, and prints the token plus node id/reason.
`serve --p2p --revocation <token>` (repeatable, clap-required `--p2p`) decodes and verifies
every token before binding, passes them to `IrohNode::start_with_revocations` and seeds
`IrohClient::add_revocation`, and shows the count in the banner. Errors map to
`CliError::from_iroh` with `IrohError::Revocation` help.

## M4-C streaming

### Engine streaming (`tensornet-engine`, `tensornet-llama`)

`Engine::generate_stream(&self, request, deltas: DeltaSender) -> Result<Generation, EngineError>`
is object-safe, uses a bounded `tokio::sync::mpsc` channel (`DELTA_CHANNEL_CAPACITY = 64`), and
returns the same final `Generation` as `generate`. The default trait implementation calls
`generate` and emits the full output as one delta. `MockEngine` streams the first word bare
and later words with a leading space (concatenation equals `generate` text) and fails with
`GenerationFailed("stream consumer closed")` if the receiver is dropped.

`LlamaServerEngine::generate_stream` uses the same validation helper and supervisor mutex as
`generate`, sending `stream: true` and `stream_options: {"include_usage": true}` (llama-server
omits usage from stream chunks without this). The HTTP client (`tensornet-llama::http`) adds
`open_json_stream` / `StreamingBody`: headers are read incrementally (64 KiB cap), and
`next_line(max)` incrementally decodes chunked (extensions ignored, CRLF checked, trailers
consumed, 1 KiB size-line cap), Content-Length, or close-delimited bodies (16 MiB decoded cap)
into UTF-8 lines trimmed of `\r`. Non-200 bodies are readable bounded for error extraction.

The engine's `SseParser`/`SseConsumer` parse `data:` events (comments and other fields
ignored; multiple `data:` lines joined with `\n`; EOF dispatches pending data; line/event cap
1 MiB; event data is accumulated in a single buffer so the 1 MiB event cap bounds memory).
Payload handling forwards each non-empty `choices[0].delta.content`, ignores null/empty
role/finish deltas, extracts `usage.prompt_tokens`/`completion_tokens`, treats JSON `error`
objects, invalid JSON, and output `> 2 MiB` as failures, stops reading at `[DONE]` (trailing
bytes are not read), and requires both usage and `[DONE]` before returning. The whole
streaming attempt runs under
`request_timeout`; transport errors/timeouts/HTTP 5xx retry once only on the first attempt and
only if **no delta was emitted** (dropping/relaunching the server); failures after a delta
never retry. Dropping the delta receiver is observed via `deltas.closed()` or a failed send:
the attempt errors, the HTTP stream is dropped (cancelling llama-server generation), and the
supervisor stays usable for the next request.

### Worker and transport streaming (`tensornet-net`, `tensornet-node`, `tensornet-iroh`)

`NodeService::infer_stream` and `NodeTransport::infer_stream` default to calling `infer` and
forwarding the full output split by `split_text_chunks(..., MAX_CHUNK_BYTES)` (UTF-8 boundary
safe, non-empty, `<= 64 KiB`), so custom services/transports and outputs up to 2 MiB produce
legal chunks. `Worker::handle_infer_stream` shares model/message/input-digest preparation and
receipt signing with `handle_infer`; the receipt binds the assembled `Generation` text and
final completion tokens. `LocalNetwork::infer_stream` routes the framed request, spawns a
forwarder that skips empty deltas, splits oversized deltas, accumulates forwarded bytes (capped
at `MAX_OUTPUT_BYTES`), round-trips every chunk through `encode_frame`/`decode_frame` as
`WireBody::StreamChunk`, and forwards it to the caller. The forwarder selects on caller
closure (`forward_deltas.closed()`) as well as the delta channel, and the service future is
raced against forwarder completion so a caller that disconnects before the first delta cancels
a pending service immediately instead of waiting for it. Caller disconnect (including an
already-closed receiver or zero-delta disconnect) yields
`NetError::Transport("stream consumer disconnected")`; if the service returns a response whose
`output` differs from the assembled chunks, `infer_stream` fails with
`NetError::Transport("streamed chunks do not match final output")`; handler errors map to the
same remote error codes as non-streaming.

`IrohNode` serves streaming on ALPN `tensornet.infer.stream.v1` (wire v2 schema unchanged;
non-streaming `tensornet.infer.v2` is untouched). The handler reads/validates one `Request`
under `io_timeout`, takes a global+per-peer limiter permit for the whole attempt (overload →
terminal `Overloaded` with no chunks), starts a writer task owning the send stream, and runs
`service.infer_stream` under `request_timeout`. The writer selects on `connection.closed()` and
the delta channel, splits oversized deltas, writes each chunk under `io_timeout`, and exits on
write error or connection close (dropping the receiver, cancelling the service). After the
service finishes or times out, the writer drains remaining deltas, and the handler writes
exactly one terminal `Response` or mapped `Error` (on `io_timeout`), finishes, and waits
`close_grace`. `IrohClient::infer_stream` connects on the streaming ALPN (ALPN rejection from an
M4-B peer is an ordinary failed attempt; there is no silent downgrade to non-streaming
`infer`), sends one validated `Request`, and reads under `infer_timeout`: each chunk must match
`request_id` and be non-empty, cumulative bytes stay `<= MAX_OUTPUT_BYTES` (2 MiB), each chunk
is forwarded to the caller channel as it arrives; terminal `Response` must match `request_id`
and its output must equal the concatenation of chunks (`"streamed chunks do not match final
output"`); `Error` maps to `NetError::Remote`; EOF/unexpected frames map to `Transport`.
`deltas.closed()` or a failed send returns `"stream consumer disconnected"` and closes the
connection.

### Coordinator streaming

`Coordinator::prepare_chat(ChatRequest) -> PreparedChat` performs validation, manifest fetch/
verification, unique-model check, candidate filtering into a `BTreeMap<NodeId, NodeManifest>`,
credit pre-authorization, scheduler no-fit check, ranking, and request-id allocation without
contacting workers; `PreparedChat::request_id()` exposes the id for the gateway. `chat` is
`prepare_chat` + `chat_prepared` (non-streaming loop), preserving behavior. `chat_stream` is
`prepare_chat` + `chat_prepared_stream`.

`chat_prepared_stream` tries ranked candidates up to `max_attempts`. Each attempt creates a
bounded attempt channel and a forwarder task that selects on caller closure
(`caller_deltas.closed()`) and the attempt channel, skips empty deltas, accumulates forwarded
bytes in a `String` capped at `MAX_OUTPUT_BYTES`, sets an `AtomicBool` `emitted` before
forwarding a non-empty delta to the caller channel, and fails on caller closure. While waiting
on `transport.infer_stream`, the coordinator races the attempt future against `deltas.closed()`
(biased) so a caller disconnect before the first token drops the pending attempt immediately
and waits only for the forwarder to exit. After the attempt future returns, the coordinator
awaits the forwarder (join failure → transport error); caller closure or a forwarder failure
returns `NodeError::Transport(NetError::Transport("stream consumer disconnected"))` without
settlement. On `Ok(response)` the assembled forwarded text must equal `response.output` (and
stay within the size cap), otherwise it returns
`NodeError::ReceiptMismatch("streamed chunks do not match final output")` (or
`"streamed output exceeds maximum size"`) without settlement; only then does it run
`finish_for` (same checks/settlement/audit as non-streaming). On `Err(err)`: if `emitted` is
true it returns `NoHealthyNode { attempts, last }` with no fallback; otherwise it records the
error and tries the next candidate. After unique-model conflict detection, duplicate
manifests for one node are deduplicated deterministically by newest `issued_unix_ms` (ties
keep the first; the iroh `DirectoryCache` separately resolves equal-issue equivocation by
the smaller signature); conflicting digests for the requested model still fail even from one
node because the conflict check runs before deduplication.
Empty-output zero-delta streams succeed normally (free if cost 0). There is no partial
settlement state.

### Gateway SSE (`tensornet-gateway`)

`chat_completions_inner` validates JSON/messages/model/max_tokens, then calls
`prepare_chat` before branching on `stream`, so 400/402/404/409/503 preflight failures return
their normal JSON HTTP error responses even for `stream: true`. Non-streaming uses
`chat_prepared` and the existing JSON body. Streaming spawns `chat_prepared_stream` on a
bounded channel (capacity 64) and returns an axum `Sse` stream driven by a small state machine:

- role chunk `{"role":"assistant","content":""}`;
- a content chunk per non-empty delta as it arrives from the coordinator;
- once the delta channel closes and the task resolves `Ok(outcome)`: one finish chunk
  (`delta: {}`, `finish_reason: "stop"`, `usage`, `x_tensornet {node, cost, verified: true,
  audit_selected}`) and then `data: [DONE]`;
- on `Err(error)`: one error event `data: {"error":{"message","type"}}` using the existing
  `NodeError` → `ApiError` mapping, then the stream ends with no finish chunk and no `[DONE]`;
- on a join error: an `internal_error` error event with no `[DONE]`.

The SSE stream holds the delta receiver and the task handle; dropping the response body drops
the receiver, so the coordinator's forwarder/send fails or `is_closed()` is observed, the
request errors with consumer-disconnected, and no settlement occurs. Content before the finish
chunk is tentative; `verified: true` appears only in the final chunk after verification and
settlement.

## M4-B P2P transport (iroh/QUIC)

### Identity binding and endpoints

`tensornet-identity::load_or_create_node_key` / `generate_node_key` return `NodeKey { identity,
transport_secret }`: the same 38-byte TNID v1 seed file backs both the signing identity and
the zeroizing `TransportSecret` handed to iroh (`iroh::SecretKey::from_bytes`). Because both
use Ed25519 with the same derivation, `EndpointId` bytes equal `NodeId` bytes (verified by
test). `IrohNode::start` validates the manifest source before serving: every manifest must
verify at current time and include a valid manifest whose `node_id` equals the endpoint id;
otherwise startup closes the endpoint and fails with `IrohError::Config`. A node can therefore
never advertise manifests signed by a different key than its QUIC identity.

`EndpointOptions` controls binding: `relay_mode` (default `RelayMode::Default`),
`use_n0_discovery` (default true → iroh `presets::N0` with relays + DNS/Pkarr lookup; false →
`presets::Minimal` with no address lookup), optional `bind_addr`, and `online_timeout`
(default 15 s). In any mode with relays enabled (`relay_mode != Disabled`), `bind_endpoint`
awaits `endpoint.online()` under `online_timeout` before returning; timeout closes the
endpoint and returns `IrohError::Timeout`. `EndpointOptions::offline_direct()` uses
`RelayMode::Disabled`, no discovery, and skips the online wait. When `bind_addr` is set,
`clear_ip_transports()` runs first so only the requested IP socket is bound (no implicit
IPv6 wildcard); CLI `--p2p-bind` applies only to the server endpoint, and in offline mode the
client reuses the same IP with an ephemeral port (so a loopback bind confines both sockets;
online mode keeps wildcard client sockets for relay access). At M4-B both server and client
endpoints offered ALPNs `tensornet.infer.v2` (non-streaming wire v2),
`tensornet.infer.stream.v1` (streaming wire v2 chunks), `tensornet.directory.v1` (legacy
manifest exchange), and `tensornet.directory.v2` (bounded manifest + revocation snapshot
sync); M4-E-2 added six mux ALPNs and M5-A adds public-only `ALPN_SHARD_MUX` on top (see the
M4-E-2 and M5-A sections above) while the legacy ALPNs remain. Tests bind offline endpoints to
`127.0.0.1:0` so no external network is touched.

### Directory protocol v1 (legacy compatibility, `tensornet-iroh::directory`, ALPN `tensornet.directory.v1`)

This legacy path is retained for M4-B/M4-C peers; new clients prefer
`tensornet.directory.v2` (see the M4-D-1 section above) and fall back to v1 only on v2
connect failure. Frame layout is `[u32 BE frame_len][u16 BE version = 1][postcard(DirectoryMessage)]`,
with `frame_len` (version + body) in `2..=256 KiB` checked before allocation; trailing bytes
rejected; `read_directory_frame` distinguishes clean EOF (`Ok(None)`) from partial
prefix/body (`UnexpectedEof`), and `encode_directory_frame`/`decode_directory_frame` reuse
`tensornet_net::WireError` variants. Messages:

- `ManifestRequest` (unit)
- `ManifestResponse(Vec<SignedNodeManifest>)` — at most 64 manifests, each structurally valid
  with a 64-byte signature; time/signature verification is done by handlers with current
  time
- `Error(RemoteError)` — sanitized/truncated error reused from wire v2

`ManifestSource::manifests()` (in `tensornet-net`, implemented for `Worker`) returns freshly
signed manifests at current time; startup seeds the server `DirectoryCache`, and both
directory handlers refresh source manifests into it (the v2 handler into its pinned own
slot). The v1 handler reads one `ManifestRequest` per bi-directional stream, calls
`fresh_source_manifests()` and observes the source manifests into the cache under current
time, then serves a frame-bounded `ManifestResponse` of cached valid non-revoked manifests
including its own manifest; it returns a sanitized `Error` when its own identity is revoked
or its own manifest is unavailable, finishes the stream, and waits up to `close_grace` for
the peer to close.

`IrohClient` keeps a single `RwLock<BTreeMap<NodeId, EndpointAddr>>` of peers, seeded from
`bind(..., bootstraps)`; `add_peer(addr)` atomically registers/replaces a peer as both
directory bootstrap and inference dial address. `Directory::manifests()`/`directory_view()`
snapshot peers and query all of them concurrently (`FuturesUnordered`); each query uses
`connect_timeout` for connect and `manifest_timeout` for the stream/frame exchange. After
the first successful response, it waits at most `straggler_grace` (default 1.5 s) for
stragglers, and the whole query is bounded by `directory_timeout` (default 6 s), so a stalled
bootstrap cannot delay every gateway request until its connect timeout and slower WAN peers
still have a WAN-safe window to answer. For each v1 response, manifests failing
`verify_at(now)` are dropped, the bootstrap's own valid manifest is required, and responses
with too many manifests or missing/remote-error frames fail that bootstrap. Successful v1
results merge into the same persistent `DirectoryCache` as v2 (revocations before manifests,
anti-rollback and deterministic equal-issue tie-break), and locally known revocations hide
the target. If no bootstrap succeeds, `NetError::Transport` summarizes errors; an
unreachable bootstrap does not block healthy ones.

### Non-streaming inference over QUIC (`ALPN tensornet.infer.v2`)

One RPC uses one QUIC connection and one bi-directional stream. `IrohClient::infer` validates
the request frame locally before dialing, connects with `connect_timeout`, opens a stream
under `infer_timeout`, writes `WireBody::Request`, finishes the send side, reads one frame,
requires `WireBody::Response` with matching `request_id` (or maps `WireBody::Error` to
`NetError::Remote`), closes the connection, and maps I/O/timeout failures plus
clean-EOF/request-id/unexpected-frame checks to `NetError::Transport` (timeouts include
"timed out"); local validation and non-I/O frame decode errors surface as `NetError::Wire`.

`IrohNode`'s inference handler accepts one bi stream under `io_timeout`, reads a frame with
`io_timeout`, and requires `WireBody::Request`. It tries to acquire a `Limiter` permit
(`max_in_flight_requests` globally, `max_in_flight_per_peer` per remote endpoint id); failure
returns `WireBody::Error(Overloaded)` immediately. With a permit (RAII drop releases both
counters on every path) it runs `tokio::time::timeout(request_timeout, service.infer(req))`:
success → `Response`, `NetError::Handler` → `HandlerFailed`, other errors → `Internal`,
timeout → `GenerationFailed("inference request timed out")`. It writes the response under
`io_timeout`, `finish()`es, waits up to `close_grace` for `connection.closed()`, then closes.
Wrong frame variants return a sanitized `InvalidRequest` error; decode/IO failures close the
connection with an application error code without panicking. Directory and inference
handlers share a small state object; `Router::shutdown` closes the endpoint.

### Peer tickets

`encode_peer_ticket(&EndpointAddr)` produces `tensornet-peer-v1:` + lowercase hex of
`postcard(EndpointAddr)` (endpoint id + direct IP/relay addresses), capped at 8 KiB.
`decode_peer_ticket` validates prefix/length/hex and uses `codec::decode` (trailing bytes
rejected; invalid Ed25519 ids rejected by `EndpointAddr` deserialization).

### CLI `serve --p2p`

`serve` adds `--p2p`, `--p2p-offline` (requires `--p2p`), `--p2p-bind <addr>` (requires
`--p2p`), repeatable `--peer <ticket>` (requires `--p2p`), and repeatable `--revocation
<token>` (requires `--p2p`, decoded and signature/time-verified before binding). In P2P mode:
parse tickets and decode/verify/canonicalize revocation tokens (rejecting >64 distinct
records); load/create a `NodeKey` (`--identity-key`) or generate an ephemeral one and reject
any token revoking that own identity; bind the TCP listener; start the engine and `Worker`;
start `IrohNode` with the worker as both `NodeService` and `ManifestSource` plus the initial
revocations (`start_with_revocations`); bind an `IrohClient` with an ephemeral iroh key and
bootstraps `[own node addr, peer tickets...]`, seeding each revocation via `add_revocation`;
build the coordinator with
`build_coordinator_from` (ephemeral TensorNet client identity, in-memory ledger, 250 bps
audit); print model, worker/endpoint id, ticket, peer count, gateway URL; serve the gateway.
Ctrl-C prints shutdown, drops the gateway coordinator, closes the client, shuts down the
router/endpoint, and drops the worker/engine (stopping llama-server). Setup failures after
the node starts explicitly shut down the node before returning; `CliError::from_iroh` maps
config/bind/connect/timeout/protocol/ticket errors to actionable help. Non-P2P `serve` and
`demo` are unchanged.

## M4-A foundations

### Persistent identity (`tensornet-identity`)

`load(path)`, `create(path)`, and `load_or_create(path)` operate on 38-byte `TNID` v1 key
files (`magic || u16 BE version || 32-byte Ed25519 seed`). The seed is generated directly in
`tensornet-identity` with `getrandom::fill` and handed to `Identity::from_seed`; the crypto
crate gains no seed-export API. On Unix:

- `load` rejects symlinks/non-regular files, requires the file owner to be the effective UID
  and no group/other permission bits (created `0600`), requires the parent directory to be owned by the
  effective UID and not group/other writable, opens with `O_NOFOLLOW | O_NONBLOCK`, and
  compares the opened descriptor's `dev`/`ino` against the `lstat` metadata to close
  swap/FIFO races.
- `create` refuses an existing target, creates missing parent directories with mode `0700`,
  writes the key to a unique same-directory temp file opened `create_new` with mode `0600`,
  `fsync`s it, and publishes it with `hard_link` (atomic, never overwrites). Temp files are
  removed on every path and the parent directory is `fsync`ed best-effort.
- `load_or_create` retries `load` if it loses a creation race, so concurrent callers converge
  on one identity.
- Errors never contain seed bytes; `Identity`'s `Debug` prints only the node id.

`create`/`load_or_create` require a private parent directory (`0700` recommended); pointing
`--identity-key` directly into a shared directory such as `/tmp` is rejected.

### Signed node manifests (`tensornet-net::manifest`)

`NodeManifest` (`schema = 1`) contains `node_id`, device profile, offered models, engine
digest, `issued_unix_ms`, and `expires_unix_ms`. `SignedNodeManifest::sign` requires the
identity to match `node_id` and signs `tensornet.manifest.v1 || postcard(manifest)` with
Ed25519. `verify_at(now)` checks schema, device/model invariants, TTL (`<= 7 days`, default
24 hours), clock skew (`issued <= now + 5 min`), expiry (`now <= expires`), and the 64-byte
signature.

`Worker::signed_manifest()` builds and signs the manifest at current time (with
`manifest_body_at(now)` / `signed_manifest_at(now)` helpers for deterministic tests).
`LocalNetwork::register` verifies the signed manifest at current time before inserting,
`LocalNetwork::refresh_manifest` verifies and replaces a registered node's manifest when it is
renewed (same `node_id`, handler preserved), and `Directory::manifests()` returns
`Vec<SignedNodeManifest>`. `Coordinator::models()` and
`Coordinator::chat()` re-verify at current time via `verified_manifests_at` and silently drop
invalid/tampered/expired/future entries before model lookup, placement, and digest-conflict
checks, so a malicious directory cannot inject nodes or cause bogus conflicts.

### Wire contract v2 (`tensornet-net::wire`)

A frame is `[u32 BE frame_len][u16 BE version = 2][postcard(WireBody)]`. `WireBody` carries
`Request(InferRequest)`, `Response(Box<InferResponse>)`, `Error(RemoteError)`, or
`StreamChunk { request_id, delta }`. `WireFrame::validate` checks version, embedded request
ids, request field bounds (shared model-id/message validation, `max_tokens`,
`context_tokens`), output/delta sizes, and remote-error message rules (non-blank, no control
characters, `<= 4096` bytes). `RemoteError::new` sanitizes and truncates; `RemoteErrorCode` is
an explicit enum (`invalid_request`, `model_not_offered`, `generation_failed`, `overloaded`,
`handler_failed`, `internal_error`).

`encode_frame`/`decode_frame` handle complete frames; `read_frame`/`write_frame` are async
over any `AsyncRead`/`AsyncWrite`. `decode_frame` validates prefix/length/version before
decoding the body and rejects trailing/mismatched bytes. `read_frame` distinguishes clean EOF
(`Ok(None)`) from partial prefixes/bodies (`UnexpectedEof`) and rejects zero/oversized
declared lengths before allocating. Per-operation timeouts are owned by the transport (M4-B).

`LocalNetwork::infer` encodes the request as a frame, decodes it, calls the handler, wraps the
result as `Response` or `Error` (handler `NetError::Handler` maps to `HandlerFailed`, other
handler errors to `Internal`, with the request id attached), round-trips that frame through the
codec, and returns `NetError::Remote(RemoteError)` on the error path. `NetError` also gains
`InvalidManifest` and `Wire`.

### Local swarm and CLI identity

`tensornet-node::local::build_swarm_with_identities(engine, worker_identity, client_identity,
device, starter_credit, audit_bps)` is the core builder;
`build_swarm_with_worker_identity` generates only a fresh client identity and uses the supplied
worker identity; `build_swarm_with_engine` generates both ephemerally. Registration signs a
fresh worker manifest, and a detached background task with only weak references re-signs and
refreshes it every `MANIFEST_REFRESH_INTERVAL` (12 hours, half the 24-hour TTL) via
`LocalNetwork::refresh_manifest` while the swarm lives; this keeps long-running `serve`
processes valid without restarting. `tensornet demo --identity-key <path>` and `tensornet
serve --identity-key <path>` load or create the worker identity at `<path>` (client identity
stays ephemeral), so the worker `NodeId` and receipt signer stay stable across restarts.
Without the flag behavior is unchanged.

## llama.cpp engine supervision (M3)

`LlamaServerEngine::start(LlamaConfig)` performs:

1. **Config validation** — `ctx_size` in `256..=1_048_576`, threads `1..=256`, positive
   timeouts, and `runtime_root` short enough for the Unix socket path (see below).
2. **Binary resolution** — explicit path (must be an executable file) or PATH lookup; the
   resolved path is canonicalized and BLAKE3-hashed for the engine digest.
3. **Model pinning** — `gguf::scan_gguf` parses the GGUF v2/v3 metadata region with hard
   bounds and hashes the same open file; `ModelManifest::from_scan` validates the model id and
   base file name and derives `weights_mb = ceil(size / 1 MiB)` and
   `kv_kb_per_token = ceil(sum_layers(kv_heads * (key_len + value_len) * 2 bytes) / 1024)`.
4. **Engine digest** — `BLAKE3("tensornet.engine.llama.v1" || "llama-server|<binary blake3 hex>|ctx=<ctx>|threads=<threads>")`.
5. **Launch** — creates a fresh runtime directory `<runtime_root>/tensornet-llama-<uuid>`
   with mode `0700` (atomic `DirBuilder` mode, then enforced), and spawns
   `llama-server --model <gguf> --host <runtime>/llama.sock --no-webui --alias <model-id>
   --ctx-size <ctx> --threads <threads> --parallel 1` with:
   - `env_clear()`; only `HOME` and `TMPDIR` set to the runtime directory;
   - `current_dir(runtime_dir)`; stdin null; stdout/stderr redirected to a private log file;
   - `kill_on_drop(true)`.
   `--host` with a path creates a Unix domain socket; no TCP listener is opened. The log
   file is only read for error tails (last 20 lines / 4000 chars).
6. **Readiness** — polls `GET /health` over the Unix socket (800 ms per probe, 100 ms
   interval) until `{"status":"ok"}` or `startup_timeout` (default 120 s). If the child exits
   early or the timeout expires, startup fails with the exit status and log tail, and the
   runtime directory is removed.
7. **Watchdog** — right after spawn a `/bin/sh` watchdog is started with a pipe on stdin.
   `RunningServer` holds the write end. Normal `Drop` kills the child, kills and reaps the
   watchdog while the pipe is still open, then removes the runtime directory. If the parent
   dies without unwinding (SIGKILL / crash / abrupt SIGINT), the kernel closes the pipe; the
   watchdog then checks `ps -p <pid> -o comm=` contains the expected binary name before
   sending `kill -9`, and removes the runtime directory. The name check prevents killing an
   unrelated process if the pid was recycled.
8. **Socket path budget** — macOS `SUN_LEN` is 104 bytes and `TMPDIR` under `/var/folders` is
   long, so the default runtime root falls back to `/tmp` when
   `len(root) + 1 + len("tensornet-llama-<36>/llama.sock") > 100`. An explicit overlong
   `runtime_root` is rejected as a config error before any I/O.

### Generation path

`LlamaServerEngine::generate` validates the model id, messages, and `max_tokens <= ctx_size`,
then builds a deterministic OpenAI-compatible chat body:
`temperature: 0`, `top_k: 1`, `top_p: 1.0`, `min_p: 0.0`, `repeat_penalty: 1.0`, `seed: 0`,
`stream: false`, `cache_prompt: false`. An async mutex serializes ensure-running + request
because the child runs with `--parallel 1`. The HTTP/1.1 client (`tensornet-llama::http`)
connects to the Unix socket, sends `Connection: close`, bounds headers to 64 KiB and the whole
response to 16 MiB, parses `Content-Length` or chunked bodies, and enforces a per-request
timeout (default 120 s). The response must contain `choices[0].message.content` and
`usage.prompt_tokens` / `usage.completion_tokens` (both `u32`).

On a transport error, timeout, or HTTP 5xx, the engine drops the current server (killing it
and removing the runtime directory), relaunches once, and retries; a second failure is
returned as `EngineError::GenerationFailed`. HTTP 4xx and malformed 200 bodies are not
retried. Engine start failures are mapped to `GenerationFailed` for the worker. The streaming
path (`generate_stream`) reuses the same supervisor, validation, and retry policy but uses
`stream: true` + `stream_options.include_usage`, incremental HTTP/SSE parsing, and never
retries after a delta was forwarded (details in "M4-C streaming" above).

### Trust boundary and limits (explicit)

- Process isolation is **not** a syscall sandbox. `llama-server` runs as the same OS user with
  the same filesystem view minus a scrubbed environment and a private cwd/HOME/TMPDIR. OS
  sandboxing (seccomp/Landlock/sandbox-exec) and resource limits are M6.
- The socket lives in a `0700` directory owned by the process user; other OS users cannot
  traverse it. Same-user processes can connect; the local operator is trusted in this local protocol version.
- `llama-server` itself is third-party native code; the workspace `forbid(unsafe_code)` rule
  applies to TensorNet crates, not to this supervised child.
- The GGUF scanner is a bounded metadata parser, not a full tensor validator or malware
  scanner. It checks magic/version/counts/lengths/required fields and rejects overlong or
  malformed inputs; `llama-server` is the final loader and rejects unsupported models.
- The manifest digest pins the file at scan time. A local writer could still change the file
  between scan and llama-server's read (TOCTOU); M6's verified model/artifact fetch must verify digests on
  fetch, and M6 adds sandboxing/provenance.
- `llama-server`'s `usage` token counts are trusted by the worker when signing receipts and are
  not replay-verified: selected llama.cpp completions report `audit_replay: unavailable` and
  settle without a compute-replay claim. Mock whole and reference whole/ring completions are
  replay-verified by M6-A's deterministic verifier (selected llama/quantized tolerance remains
  future work).

## Threading and state

- `Coordinator` is `Send + Sync`: immutable `Arc` dependencies plus `Mutex<Ledger>`.
- The ledger lock is never held across an `.await`; `finish_request` is synchronous and runs
  after the worker response has been fully received. Streaming only calls it after the
  forwarder task finished and the terminal response arrived.
- `LocalNetwork` keeps `RwLock<BTreeMap<NodeId, RegisteredNode>>` plus
  `RwLock<BTreeMap<NodeId, SignedRevocation>>`; guards are dropped before awaiting handlers,
  so a slow handler never blocks registration or listing. Its streaming forwarder is a
  detached task joined before returning; it holds no locks.
- `Worker::handle_infer` / `handle_infer_stream` are stateless apart from identity, engine, and
  device profile; both sign the same receipt shape.
- `LlamaServerEngine` is `Clone + Send + Sync`: `Arc<Inner>` with an async supervisor mutex.
  Generation is serialized per engine instance; restart happens under the same lock. The
  streaming path holds the supervisor mutex for the whole stream (including waiting on the
  delta sink), so only one generation runs per engine. `consume_sse_stream` selects on
  `deltas.closed()` to notice consumer cancellation promptly.
- Bounded delta channels (capacity 64) exist between engine→worker/transport,
  `LocalNetwork` forwarder→caller, coordinator attempt→caller, iroh server writer→service, and
  gateway coordinator→SSE stream; slow consumers exert backpressure through every `send().await`.
- `LocalSwarm` is built with `build_local_swarm` (mock), `build_swarm_with_engine` (any
  `Arc<dyn Engine>`, fresh identities), or `build_swarm_with_identities` /
  `build_swarm_with_worker_identity` when a persistent worker key is supplied; the CLI uses
  `detected_device_profile()` for real models. `build_coordinator` /
  `build_coordinator_from` construct coordinators over arbitrary `Directory`/`NodeTransport`
  (used by CLI P2P mode).
- `IrohNode` handlers share `Arc<NodeState>`; `AbuseState` owns `Arc` connection/inference/
  directory/mesh-auth limiters, token-bucket/abort-budget stores and `ServerMetrics`. All
  limiters use short-lived `std::sync::Mutex` guards around integer counters/maps with RAII
  permits/reservations; the directory cache uses another short-lived
  `std::sync::Mutex<DirectoryCache>` (no lock held across `.await`, poison recovered). Each
  legacy connection is handled by its own Router task (one request, then close after
  `close_grace`). Each mux connection is handled by a Router task that owns a `JoinSet` of
  stream tasks (capped by `max_concurrent_streams`, idle timer only while empty, bounded drain
  then `shutdown` on exit); legacy streaming spawns the same writer task shape and mux
  streaming selects on `connection.closed()`, writer-stopped/writer-failed `Notify`,
  `send.stopped()` and `timeout_at`; handlers drop the service future on abort/writer failure,
  release class permits and abort reservations immediately after terminal I/O, and mux tasks
  use `InferenceAccounting` so task abort/panic (e.g. connection-loop shutdown) settles
  exactly once. Connection permits are held for connection lifetime (legacy `close_grace` only
  waits for the peer close after I/O; mux `close_grace` bounds stream-task drain).
- `IrohClient` snapshots its `RwLock<BTreeMap<NodeId, EndpointAddr>>` peer map before awaiting
  network I/O; `add_peer` is a brief synchronous write, and its `Mutex<DirectoryCache>` /
  shared `MeshCacheHandle` mutex are held only for synchronous cache reads/merges, never across
  `.await`. Its `Arc<ConnectionPool>` stores entries under a short `std::sync::Mutex` map whose
  per-entry `tokio::sync::Mutex` serializes connects; entry state uses a short
  `std::sync::Mutex` and is never locked across `.await`. In-flight RPC futures hold a
  `PoolLease` (RAII) and a `ClientStreamGuard` (reset/stop on early drop).
- `MeshNodeState.cache` and `MeshClientState.cache` wrap `MeshDirectoryCache` in a short-lived
  `std::sync::Mutex` (poison recovered); `MeshCacheHandle` is an opaque `Arc` clone shared by
  the CLI mesh node and its delegated client so revocation/member observations apply to both
  immediately. Mesh admission checks cache state before mutation, then re-checks caller/own
  membership after merging offers; no cache lock is held across `.await` (source-manifest
  refresh runs between short lock scopes).
- `tensornet-gateway` streaming state owns the coordinator `JoinHandle` and delta receiver;
  dropping the SSE response drops the receiver, which cancels the coordinator request; the
  detached task exits after reporting consumer-disconnected without settling.
  `ChatCompletionRequest` deserializes optional `stream_options`/`n`; validation rejects
  `n != 1` before preparation; the finish chunk always includes usage + `x_tensornet`.

## M6-B local persistence and restart safety

M6-B is local durability, not replication. Nothing on the wire changes; all state files are
private local files under a single-writer state directory (CLI `--state-dir`).

### Store (`tensornet-store`)

- `Store::open(path)` creates/validates a private `0700` directory owned by the effective user,
  acquires a non-blocking exclusive `LOCK` (`File::try_lock`; second process → `StoreError::Locked`),
  and exposes checked file/snapshot/WAL operations. Private file opens use
  `O_NOFOLLOW | O_NONBLOCK`, owner/0600 checks, and `fstat` dev/ino comparison against lstat;
  names are validated (no separators/traversal), symlinks and non-regular files fail closed,
  and `list_files` returns sorted UTF-8 entries (non-UTF-8 fails closed; no entry-count cap;
  state dir is operator-controlled; `LOCK`/temp files are skipped).
- Snapshots (`read_snapshot`/`write_snapshot(name, generation, last_seq, payload)`) use a
  versioned envelope; writing goes to a same-directory unique temp file (create_new, 0600,
  fsync), then `rename` is the commit point, then directory fsync. Both `Durable` and
  `PublishedUnsynced` are committed; errors before rename leave any previous snapshot intact.
  `Store::claim(name)` returns a `ClaimGuard` stored by the in-process owner (see each cache/ledger)
  so two independent in-process caches cannot attach/write the same snapshot name; claims are
  released on drop/rollback. Cross-process exclusivity is the directory `LOCK`.
- WAL (`Wal`): 84-byte header (magic/version/sequence/record/total metadata + BLAKE3 header
  checksum), length-framed records with sequence numbers and BLAKE3 frame checksums, record/total
  caps, checked arithmetic. Replay stops at a torn/corrupt tail only for an incomplete final
  frame (truncated tolerant case); checksum/sequence/size corruption fails closed with
  `StoreError::Corrupt`/`Sequence`/`TooLarge`. Writes append one frame and fsync.
- `StoreError` covers lock, insecure directory/permissions/owner, non-regular path, corrupt,
  unsupported version, sequence, too-large, I/O, already-exists, WAL-not-replayed, poisoned,
  invalid name, and unsupported platform.

### Durable ledger and audit store

- `Ledger::open(Arc<Store>)` claims `ledger.snapshot` (missing snapshot + non-empty higher-generation
  WAL fails closed), reads snapshot + WAL, re-validates snapshot/journal/`slashed_total`, and
  replays journal entries. Each mutation (single settlement, batch settlement as one record,
  stake lock, slash, starter grant) is encoded and appended+fsynced as one WAL record before the
  in-memory map/journal is updated; store failures return `LedgerError::Persistence` and
  oversize WAL records return `LedgerError::Corrupt`, with no state change. Before append,
  compaction triggers at 128 records or 64 KiB WAL (create new-generation WAL, commit snapshot,
  swap active WAL/generation, remove old WAL best-effort; no active-WAL truncation; WAL cap
  16 MiB). `compact()` and `is_persistent()` are public;
  `Ledger::new()` remains in-memory and has no files.
- `AuditStore::open(Arc<Store>, AuditStoreConfig)` claims `audit.snapshot`, loads snapshot+WAL,
  enforces configured bounds (`max_records`, `max_bytes`, `compact_records`, `compact_bytes`;
  defaults 256/64 MiB, 64/16 MiB; max 4096/256 MiB; hard record cap 8 MiB), deduplicates by
  `audit_id` with FIFO eviction (retained duplicate append is a no-op; duplicate WAL re-append
  after eviction refreshes FIFO order on replay), compacts before append at thresholds with
  generation rotation, reads global-cap snapshots when config shrinks, and exposes
  `len`/`is_empty`/`records`/`ids`/`get`/`export`/`verify_record`/`verify_all`; persistence
  failures return `AuditStoreError` and leave in-memory state unchanged.
- Coordinator: when an `AuditStore` is attached, `audit_completion` validates the record then
  appends it (persist before in-memory mutate) **before** replay verification. Store failure
  returns `NodeError::AuditStore` with no replay call, no slash, no settlement; verified,
  unavailable, mismatch evidence and forced canaries are all stored. Gateway maps
  `NodeError::Ledger` persistence/corrupt to sanitized `ledger_error` 500,
  `NodeError::AuditStore` to `audit_store_error` 500, and keeps existing mappings for other
  ledger/audit errors.

### Directory/mesh persistence and iroh state constructors

- `DirectoryCache` and `MeshDirectoryCache` own optional `Arc<Store>` + `ClaimGuard`.
  `snapshot_state()` produces deterministic sorted state; `from_state` validates every signature
  and timestamp at explicit `now` (future skew rejected with saturating arithmetic; expired
  manifests/members retained as anti-rollback floors; revoked/duplicate invariants; pinned
  slot/caps; mesh per-revocation mesh-id, tombstone zero-nonce rejection and pinned-subject
  tombstones; remote caps with pinned slots excluded, mesh total ≤ `MAX_MESH_REVOCATIONS + 2`).
  `load` claims first and reads once (claim released on any error); `attach_store` attaches an
  empty cache without writing, persists a non-empty cache once if no snapshot exists, and never
  overwrites an existing snapshot (must validate and equal this cache's state, else
  `InvalidState`; claim conflicts map to `InvalidState`). `persist` encodes and checks
  `MAX_*_SNAPSHOT_BYTES` (32 MiB) before writing. Mutations clone attached state, persist once if
  changed, and restore on failure; `PublishedUnsynced` stays committed. Public `Clone` yields a
  detached in-memory cache (store/claim `None`). `rotate_pinned_invite(node, nonce)` keeps the
  same pinned node id, drops a differing own member, retains revocations/tombstones, and fails
  closed with `InvalidState` if moving the old invite revocation to the remote set would exceed
  `MAX_MESH_REVOCATIONS`; zero nonces are rejected with `InvalidNonce`.
- `IrohNode`: state constructors load state (public `directory.snapshot` or mesh `mesh.snapshot`)
  before bind/after manifest fetch; pinned identity/mesh mismatch fails closed (`IrohError::State`);
  first startup pins self, renewed invite rotates pinned invite after validation/bind; initial
  revocations/own records apply after bind; any error after `bind_endpoint*` closes the endpoint.
  Directory/mesh handlers map persistence failures to fixed-string `RemoteError::Internal`
  (never ignored or path-leaking); own-manifest/member observation skips cached valid same-body
  records to avoid per-request snapshot rewrites. `IrohNode::directory_cache_handle()` exposes
  the shared `DirectoryCacheHandle` (alongside `MeshCacheHandle`).
- `IrohClient`: `bind_with_state` (standalone owns directory cache), `bind_with_cache_and_state`
  (shared node handle + same store attach/claim), `bind_mesh_with_state`,
  `bind_mesh_with_cache_and_state`; bind-time cache errors → `IrohError::State`; persistence
  failures during sync/merge/v1 fetch propagate as `State` (not wrapped in fallback connect
  errors); endpoint closed on post-bind bind errors.

### CLI `--state-dir`

- Additive on `demo`/`serve` (local/P2P/mesh). Opens one `Store` per process (`LOCK`), loads or
  creates `worker.key` (unless `--identity-key`; mesh mode requires an existing worker key and
  never creates it), `client.key`, local `Ledger` and `AuditStore`;
  P2P `serve` shares the node's directory handle with the client and mesh shares `MeshCacheHandle`,
  with the client `NodeKey` also supplying the P2P endpoint secret. Node/standalone state loads
  validate read-only before bind (shared-handle client attach runs after bind with endpoint
  close on error); lock/claimed/insecure/corrupt/state-help errors carry actionable help and
  never auto-reset. Without `--state-dir` behavior is unchanged in-memory/ephemeral.

### M6-B threading and residuals

- Store/cache locks are short-lived; no cache/ledger/audit mutex is held across `.await`.
  `IrohNode`/`IrohClient` share `Arc<Mutex<DirectoryCache>>` via `DirectoryCacheHandle` in the
  CLI so both observe the same mutations/claim; standalone users must share the handle or use
  separate state dirs. `Store::claim` rejects a second in-process owner; `Store::open`'s lock
  rejects a second process.
- **Residuals (explicit)**: local single-writer non-replicated state; no protection against disk
  loss, whole-directory rollback, same-user attackers or host compromise; deleting
  `client.key`/state dir resets the starter grant; no global starter pool or journal pruning;
  audit load validates envelopes/IDs only (full replay explicit and can cost a generation); no
  rate/abort/connection/metrics persistence; no multi-mesh state; rotation can fail closed if old
  invite revocation would exceed the remote cap; backward clock steps can fail closed; remote
  peers offering genuinely newer valid records can still trigger snapshot writes (bounded by
  directory rate limits); M6-A/M5-B residuals remain (llama replay unavailable, single-operator
  local beacon, local slashing, no auditor pool/wire audit RPC, no native llama sharding).

## Extension points (why this is reusable)

| Trait / type | Current state (M6-B) | Next implementation |
|---|---|---|
| `Engine`/`ShardEngine` (`tensornet-engine`) | `MockEngine`, `LlamaServerEngine` + `generate_stream`; generic `ShardEngine`/`DraftProposer` + deterministic `ReferenceShardEngine` (whole + shard) | native llama.cpp shard adapter; mesh sharding; generic non-reference tokenizer contract (M5-B) |
| `Directory`, `DirectoryView`, `DirectoryCache` (`tensornet-net`) | `LocalNetwork` (loopback + revocations) and `IrohClient`/`IrohNode` (QUIC v2 gossip + v1 fallback, bounded freshness/revocation cache); optional validated `directory.snapshot` persistence (`from_state`/`load`/`attach_store`/`persist`, shared `DirectoryCacheHandle`) | multi-mesh routing; larger/persistent replicated directory state |
| `MeshDirectoryCache`, `MeshDirectoryView`, `MeshDelegation`, `MeshCacheHandle` (`tensornet-net::mesh`, `tensornet-iroh`) | private-mesh admission, mesh-scoped gossip, shared node/client cache, authority revocation incl. bounded tombstone floor; optional validated `mesh.snapshot` persistence (expired floors, tombstones, pinned self, invite rotation) | multi-mesh membership; larger bounded stores |
| `NodeTransport`, `NodeService` (`tensornet-net`) | `LocalNetwork` and `IrohClient`/`IrohNode` for non-streaming/streaming + shard RPC incl. `shard_from` caller ownership; revoked-target refusal, pooled mux connections (shard public-only, no legacy fallback), RPC timeout coverage, shared admission/abort budgets | WAN benchmark evidence/scale tuning; partial billing (M6); mesh sharding/native adapter (M5-B); multi-mesh routing |
| `ManifestSource` (`tensornet-net`) | `Worker` signs fresh manifests; `IrohNode` caches/gossips them alongside revocations and refreshes own `MeshMember` in mesh mode | artifact provenance (M6) |
| `Identity` store | `tensornet-identity` TNID key files + `TransportSecret`; CLI `--identity-key`/`--state-dir` `worker.key`/`client.key`/`revoke`/`id`/`mesh`; iroh key binding (client `NodeKey` doubles as P2P endpoint secret); public self-revocation and mesh authority invite/revocation tokens | OS keystore / device-bound identity, authority rotation/threshold (M6) |
| Node manifest + revocation | `SignedNodeManifest`, `SignedRevocation` and `SignedMeshInvite`/`SignedMeshRevocation`/`MeshDelegation`/`MeshMember` verified at register/startup, refresh, server send, sync merge, client cache, admission, and coordinator view filtering; optional persisted directory/mesh snapshots retain expired floors/revocations/tombstones with `from_state` validation | larger stores/replicated persistence |
| Wire contract | framed v2 inference (non-stream + `StreamChunk`) + directory v1/v2 snapshots + version-1 mesh auth/directory frames + M5-A shard RPC frames (5 MiB cap) over QUIC on legacy and mux ALPNs (shard public-only); 64/64 caps, 8 KiB auth / 256 KiB directory caps, packing, timeouts, global/per-IP/per-peer in-flight caps (mesh keyed by invitee), per-IP/per-key token buckets, connection caps, mesh pre-auth gate (legacy close codes vs mux stream-scoped structured errors), stream cap/idle/churn limit/code 5, typed writer/terminal resets, `InferenceAccounting`, 26-field `ServerMetricsSnapshot`, pool/fallback/verification (`bench-net`) | partial billing (M6); broader WAN/scale evidence; multi-mesh routing |
| `Ledger` | map + journal + atomic single/batch work settlement; optional durable `Ledger::open(Arc<Store>)` snapshot+WAL persisting each mutation before apply, one-record batches, 128 records/64 KiB pre-append compaction, claim guard, `Ledger::compact`; `Ledger::new()` in-memory; audit gate runs before settlement with attributed `Mismatch` scoped stake slash under one ledger lock | replicated ledger, global starter pool, journal pruning (M6) |
| `AuditSelector` + `AuditSeedSource` | single/chain selection via `selects`; pluggable seed sources (`DemoAuditSeedSource` default derived from request id, signed single-operator `LocalBeacon`, `with_audit_seed_source`) | public randomness beacon/VRF revealed after commitment with freshness/anchor (M6) |
| `ReplayVerifier` (`tensornet-audit`) | `DeterministicReplay` exact mock whole + reference whole/ring replay with attributed `Mismatch`; coordinator pre-settlement gate + canary (`with_replay_verifier` pluggable); bounded deduped `AuditStore` snapshot+WAL evidence with FIFO cap/compaction/claim guard/query/export/explicit verify | llama.cpp/quantized calibrated tolerance replay, auditor pool/bonds/two-auditor/third-party slashing, worker-attested traces/audit wire RPC (M6) |
| `Placement` (`tensornet-sched`) | whole-model fit-first + contiguous layer ring planner (`plan_ring`/`choose_placement_excluding`, exclusions, checked memory formula) | non-reference ring tokenizer/runtime + native llama.cpp shard adapter (M5-B) |
| `Tiers` | `Public` only at the gateway | Verified / Confidential / Private (M6) |
| `ModelManifest` (`tensornet-llama`) | local GGUF scan + BLAKE3 pin; model digests advertised in signed node manifests | artifact fetch/provenance/allowlists (M6) |

## M4-E-1 abuse controls, cancellation and metrics (delivered)

M4-E-1 hardens every public and mesh iroh server without changing ALPNs, wire v2/mesh frames
or `RemoteErrorCode`:

- **Config/API** (`tensornet-iroh::abuse` + `endpoint`): `IrohServerConfig.abuse: AbuseConfig`
  with `TokenBucketConfig { burst, refill_interval }`, `RateLimitConfig { ip, key }` and
  validated limits (defaults):

  | Control | Global | Per-IP | Per-key | Notes |
  |---|---|---|---|---|
  | Connections | 64 | 32 | 8 | key = authenticated remote endpoint id (pre-auth); per-IP default raised 16 → 32 in M4-E-2 for pooled clients |
  | Inference concurrency | 8 (`max_in_flight_requests`) | 4 (`max_in_flight_per_ip`) | 2 (`max_in_flight_per_peer`) | key = remote endpoint (public) or mesh invitee (post-auth) |
  | Directory concurrency | 16 | 8 | 4 | key = remote endpoint (public) or mesh invitee (post-auth) |
  | Mesh-auth concurrency | 16 | 8 | 4 | key = remote endpoint; held only through auth/read |
  | Directory rate | — | burst 64 @ 8/s | burst 32 @ 4/s | public v1/v2 + mesh directory post-auth |
  | Mesh-auth rate | — | burst 32 @ 8/s | burst 16 @ 4/s | pre-auth per connection |
  | Inference rate | — | burst 32 @ 4/s | burst 16 @ 2/s | key = remote endpoint/invitee |
  | Abort budget | — | burst 16 @ 1/5 s | burst 8 @ 1/10 s | consumed by unpaid inference |

  Existing inference global/per-peer caps (`max_in_flight_requests`,
  `max_in_flight_per_peer`) and timeouts remain top-level `IrohServerConfig` fields;
  `AbuseConfig` adds `max_in_flight_per_ip` plus connection, directory, mesh-auth, rate and
  abort-budget controls. `max_tracked_rate_keys = 4096` per limiter bounds rate/abort maps.
  Public constants and `ServerMetricsSnapshot` are re-exported from `tensornet-iroh`; CLI
  `serve` uses defaults with no new flags.

- **Gate order**:
  1. connection cap at handler start (before any stream/frame I/O);
  2. mesh pre-auth gate: mesh-auth concurrency (global/per-IP/per-remote endpoint) then
     mesh-auth rate (IP + remote endpoint), acquired **before** `accept_bi`/auth frame read and
     Ed25519 admission, released immediately after the admission decision;
  3. frames read under existing `io_timeout`/caps; wrong inference frame kinds return
     `InvalidRequest` before mesh admission (no crypto/denied metric);
  4. directory gate: concurrency then rate (public key = remote endpoint; mesh directory after
     admission split key = invitee);
  5. inference gate: concurrency then abort-budget reservation then rate. Concurrency overload
     and abort-budget rejections consume no rate/abort tokens; a rate rejection drops the
     permit and refunds the reservation and consumes no rate or abort token (only requests that
     pass the rate gate consume rate tokens).
  Denial/service-revocation checks still run before inference gates; mesh directory
  caller/own revocation discovered from offered records after `merge_view` runs after the
  post-auth directory gate (under rate/concurrency exhaustion it returns `Overloaded` instead
  of the denial and does not increment `mesh_auth_denied_total`). Connection-cap and pre-auth
  mesh gate rejections close QUIC with app close codes 3 (`APP_CLOSE_OVERLOADED`) / 4
  (`APP_CLOSE_RATE_LIMITED`); post-parse rejections reuse `RemoteErrorCode::Overloaded` with
  explicit messages (`directory rate limit exceeded`, `too many in-flight directory requests`,
  `inference rate limit exceeded`, `inference abort budget exhausted`, existing `too many
  in-flight requests`).

- **Token buckets and IP keying** (`abuse.rs`): integer tokens refilled one per interval;
  idle-full resets the clock (no banking); cap discards excess/remainder resets at `now`;
  partial remainder is preserved across debits (debit never resets `updated`); atomic two-key
  check (refill/peek all, reject without debiting if any is zero; insert missing + debit all
  or return `TableFull` with no insertion/debit). Bounded maps prune full buckets excluding
  requested keys and otherwise fail closed (`TableFull`, counted as rate/abort rejection).
  Refund refills first, caps at burst/resets clock when full, and is a no-op for absent keys
  (never re-grows the table). IP normalization: IPv4 as-is, IPv4-mapped IPv6 → IPv4, IPv6
  lower 64 bits zeroed (`/64`); capture the selected IP path else first open IP path once per
  connection; relay-only connections have no IP and only key buckets apply. Same-loopback
  per-IP enforcement is covered everywhere; cross-IP isolation e2e runs when a second
  `127.0.0.x` loopback alias is available (Linux CI), with unit tests covering the IP axis on
  all platforms.

- **Abort budget and cancellation** (`abuse.rs`, `server.rs`): `AbortBudget` reserves one token
  from both IP and key buckets before service; `AbortReservation` refunds on drop unless
  `mark_unpaid()`. Non-streaming selects `connection.closed()` vs
  `timeout_at(request_timeout, service.infer)`; streaming spawns the delta writer, selects
  (biased) `connection.closed()`, writer-failure `Notify`, `timeout_at`, latching
  `ClientClosed`/`WriterFailed`/`TimedOut`/`ServiceDone` at the select. Client close and
  writer failure drop the service future and abort/await the writer; timeout is latched before
  writer drain; terminal writes use `write_terminal` (`io_timeout` + `finish`). Timing:
  delivered normal/service-error/timeout terminals increment `inference_responses_total` and
  refund the reservation unless timed out (timed out stays unpaid); client close increments
  `inference_aborted_by_client_total` (no terminal); pre-completion writer failure and any
  terminal write/finish failure increment `inference_write_failed_total`; timeout increments
  `inference_timed_out_total` even if its terminal write later fails. Abort reservation is
  consumed on client close, timeout, writer failure and terminal write failure; refunded on
  delivered service results (including service HandlerFailed responses). Inference and
  directory permits/reservations drop after the terminal result and before `finish_connection`;
  only the connection permit spans `close_grace`.

- **Metrics** (`metrics.rs`, `IrohNode::metrics()`): `ServerMetricsSnapshot` (`Copy`,
  `Serialize`) has active gauges read from limiter `in_use()` (`connections_active`,
  `directory_active`, `mesh_auth_active`, `inference_active`) and monotonic counters:
  connections accepted + rejected (global/per-IP/per-key); directory started/rate-limited/
  overloaded; mesh_auth attempts/rate-limited/overloaded/denied (exactly once at enumerated
  sites: inference admission Err; mesh directory admission HandlerFailed own-membership/
  delegation denial; post-merge caller/own-revocation denials); inference started/responses/
  rate-limited/abort-budget-rejected/overloaded/aborted-by-client/timed-out/write-failed. At
  quiescence `inference_active == 0` and `inference_started_total ==
  inference_responses_total + inference_aborted_by_client_total +
  inference_write_failed_total`; `inference_timed_out_total` is orthogonal and can overlap
  responses (timeout terminal delivered) or write-failed (timeout terminal not delivered).

### M4-E-1 simplifications and residuals (explicit)

- **Post-handshake enforcement**: limits apply in `ProtocolHandler::accept` after the QUIC/TLS
  handshake; handshake floods before the protocol handler rely on iroh/noq bounds (no
  pre-handshake filter, because pre-handshake IPs are unvalidated/spoofable).
- **IP visibility/bucketing**: relay-only paths hide peer IPs (only per-key buckets);
  direct IPv4/IPv6 `/64` bucketing is coarse anti-abuse, not identity; NATed clients share an
  IP bucket. Bounded rate tables fail closed (`TableFull`); distributed Sybil sources with
  many real IPs/keys can still crowd tables or spread load (Sybil resistance is M6).
- **Pre-start rejection/token semantics**: concurrency overload consumes no rate/abort tokens;
  abort-budget and rate rejections consume no rate or abort tokens (only requests/connections
  that pass the rate gate consume rate tokens); inference aborts/timeouts/writer/terminal
  failures consume abort budget; delivered service errors/normal responses refund.
  Directory/inference rejections never consume abort budget.
- **Mesh precedence**: pre-auth exhaustion closes the connection before auth (transport error,
  no structured denial). Mesh directory offered-revocation denials after `merge_view` can be
  replaced by `Overloaded` under post-auth directory rate/concurrency exhaustion.
- **Unpaid work tail**: dropping the service future promptly cancels our local await, worker
  future, supervisor guard and llama-server HTTP stream/socket, but does not guarantee
  `llama-server` stops backend compute immediately: llama.cpp may continue prompt processing
  until it next observes the closed socket, and dropping the engine future removes its
  internal timer. There is no partial billing/settlement or hard engine cancellation RPC; the
  abort budget bounds repeated client attempts, not that backend tail.
- **No gateway rate limits / no pooling (at M4-E-1; M4-E-2 later delivered mux pooling)**:
  HTTP gateway rate limiting is not part of M4-E-1/E-2; connection pooling/reuse was delivered
  in M4-E-2 (see the M4-E-2 section above) while WAN/scale benchmark evidence remains
  future/M6. Metrics are process-local atomics (no persistence/HTTP endpoint/latency
  histograms).
- **No cached-state change**: public/mesh cache caps and in-memory/persistence residuals from
  M4-D-1/D-2 are unchanged.

## M4-D-2 simplifications (explicit, not hidden)

- **One mesh per process**: a node or client joins at most one private mesh; there is no
  multi-mesh routing or public+mesh mode in one process. Separate processes are required for
  another mesh or public operation.
- **Identity-bound reusable invite**: invites bind one invitee node id and expire (<= 30 days)
  but are not globally one-time-use; replay by the same identity is idempotent and the invitee
  can mint delegations to ephemeral endpoints while valid. Issuing a new invite does not cancel
  the old nonce until expiry or explicit `mesh revoke --invite-id`. No invite consumption
  ledger; revoke old invite ids when rotating.
- **Single authority trust root**: `MeshId` is the authority public key; no authority rotation,
  chain, threshold signing, transparency log, or CRL. Rotating the authority creates a new mesh
  id; authority key compromise controls that mesh (OS keystore/device binding M6). Raw authority
  keys are TNID files like node keys; `mesh init`/`id` create them, `mesh invite`/`revoke` read
  existing keys only.
- **Bounded mesh caches + local-only tombstones**: 64 remote members + 1 pinned own member;
  64 remote full revocation records + up to 2 pinned self-subject records; 64 local
  revocation-subject tombstones. Tombstones are remembered locally but have no full record and
  are not gossiped; valid authority revocations beyond 64 stored + 64 tombstone remote subjects
  are forgotten after the offering merge (the merge outcome still honors them for that merge).
  Crowding requires genuine authority-signed revocations (members cannot mint them); expired
  remote member pruning can drop an issue floor under mixed TTLs (same class of residual as the
  public cache); restart forgets membership/revocation/tombstone state until re-gossip/re-seed.
  Persistence/larger bounded stores are M6.
- **Revocation is propagated, not pushed**: a node that never receives a revocation (offline or
  isolated) keeps operating locally; peers that know it deny and drop it. `--mesh-revocation`
  seeds tokens and mesh sync offers propagate them; mesh gossip carries no dial addresses and
  has no full eclipse/Sybil resistance.
- **Inference admission vs manifest expiry**: mesh inference admission checks invite validity
  and member/invite revocation (not manifest expiry); directory serving requires an active
  pinned member record (invite + current manifest from `ManifestSource`). A running inference
  stream is not aborted if own invite expires/revokes mid-stream; the next request fails
  closed. M4-E-1 adds client-disconnect/writer/timeout cancellation and abort budgets, not
  mid-stream revocation abort. Same class as public self-revocation mid-stream.
- **Shared cache is opt-in API**: CLI uses `mesh_cache_handle()` + `bind_mesh_with_cache`, so
  in-process server/client observations are shared. Standalone embedders binding separate
  caches enforce only observations each has received/offered until records are exchanged.
- **Mesh limiter key**: per-peer in-flight limiter and post-auth rate/abort buckets key on
  the delegation invitee id (ephemeral delegates share them), plus M4-E-1 per-IP concurrency
  caps and a pre-auth mesh-auth gate keyed by IP + remote endpoint (see M4-E-1 above). A
  compromised invitee key can still mint many delegate endpoints; per-IP/global caps, rate
  buckets and abort budgets bound it, but there is no invite consumption ledger (future/M6).
- **Admission is access control/isolation, not anonymity**: QUIC encrypts payloads and
  authenticates endpoints, but relays still observe connection metadata; mesh nodes are not
  publicly discoverable and public nodes cannot answer mesh ALPNs.
- **No public manifests in mesh**: mesh membership uses paired `MeshMember` records over mesh
  ALPNs; `NodeManifest` schema 1 is unchanged, and mesh records never enter public
  `DirectoryCache`/`DirectoryView`.

## M4-D-1 simplifications (explicit, not hidden; public mode)

- **In-memory freshness/revocation state**: `DirectoryCache` lives per process (server and
  client); a restart forgets manifest issue floors and revocations until peers re-gossip
  them. Manifest TTLs still bound staleness; persistence is deferred to M6.
- **Self-revocation only (public mode)**: public M4-D-1 accepts only revocations signed by the
  revoked node key itself; a thief holding a stolen public key cannot be revoked by a third
  party until device-bound keystores M6. Private-mesh members/invites have mesh-authority
  revocation from M4-D-2 above.
- **Bounded caches**: caches hold at most 64 remote manifests and 64 remote revocations plus
  a pinned own-identity slot for each (a running `IrohNode` pins itself, so its own manifest
  cannot be evicted by hostile manifest crowding and its own revocation always lands and is
  served as required own record while packing still bounds wire messages to 64 manifests and
  64 revocations). `pin_node` is first-wins. A new remote revocation for an unknown subject at
  capacity returns `CapacityReached` and is not stored (a cached manifest for the subject is
  still removed and same-merge manifest re-adds are blocked); `add_revocation`/startup report
  capacity errors, but long-term resurrection after capacity drops is possible and
  self-generated revocations can crowd the remote cache; M4-E-1 rate/connection controls do
  not change these cache caps; persistence is M6.
- **Expired-manifest pruning under mixed TTLs**: when the 64-remote manifest cache is full,
  expired remote entries are pruned to make room, which also drops their `issued_unix_ms`
  floor; a node using a shorter TTL for its newer manifest could then have an older,
  longer-TTL still-valid manifest re-accepted after pruning under capacity pressure (uniform
  default TTLs avoid this; the pinned own manifest is never pruned). Persisted/bounded floor
  tombstones are deferred to M6.
- **Bounded snapshot gossip (manifests + revocations only)**: one request/response per peer
  per directory query, no recursive fan-out; transitive spread happens through peer caches
  over repeated queries (and the CLI client's cache offers its own node). Gossip carries no
  dial addresses, so offline
  direct discovery of newly gossiped nodes still requires peer tickets; old v1 peers neither
  understand nor propagate revocations (new clients still enforce locally known revocations
  against v1 responses), and there is no full eclipse/Sybil resistance yet.
- **One RPC per legacy QUIC connection** (no pooling/multiplexing at M4-C; M4-E-2 later
  added mux ALPNs, pooled persistent connections and stream-scoped cancellation while keeping
  the legacy single-RPC handlers), for directory, non-streaming, and streaming RPCs. Legacy
  streaming cancellation closes the connection.
- **Tentative streaming with verification/audit at completion**: content chunks before the
  finish chunk are unverified; the final receipt still binds the complete output and token count,
  and the M6-A audit replay gate runs before settlement (mock/reference verified; selected
  llama/unsupported `unavailable` settles without compute claim; mismatch rejects). There is no
  per-token proof, llama.cpp/quantized replay tolerance, or cross-node mixing (fallback only
  while zero deltas were emitted).
- **Streaming requires a streaming-capable peer**: `tensornet.infer.stream.v1` is negotiated
  by ALPN; an M4-B peer's rejection is an ordinary failed attempt, never a silent downgrade to
  post-hoc non-streaming output. Non-streaming requests keep using `tensornet.infer.v2`.
- **SSE feature scope**: gateway always emits usage + `x_tensornet` on the finish chunk;
  M4-E-2 later added `stream_options.include_usage` acceptance and `n=1` validation (other
  `n` rejected with HTTP 400), while `n>1` multi-choice streaming and CLI `demo`/`bench`
  streaming output remain unimplemented. The `serve` gateway streams automatically.
- **No WAN/scale streaming benchmark**: verified locally against llama.cpp and over loopback
  QUIC; production performance tuning (pooling, backpressure knobs, SSE compression) is later.
- **Model artifacts are not transferred**: signed node manifests carry model ids/digests and
  those digests are checked before use and bound into receipts; GGUF file download/provenance
  verification is not implemented.
- **Public tier only**: QUIC encrypts transport in transit, but iroh relays can observe
  connection metadata, and workers still see plaintext prompts; no TEE/crypto tiers yet.
- **Rate limiting was concurrency-based in M4-D-1**: global/per-peer in-flight caps +
  timeouts + frame caps; M4-E-1 adds per-IP/per-key token buckets, per-IP-aware
  directory/mesh-auth/inference concurrency caps, connection caps, mesh pre-auth gating,
  abort budgets and metrics (see the M4-E-1 section above). M4-E-2 delivered multiplexing and
  client pooling; WAN/scale benchmark evidence remains future/M6.
- **Same Ed25519 key for signing and transport**: bound via `TransportSecret` (zeroized,
  redacted); key files remain Unix-permission protected, not passphrase-encrypted.
- **Local identity/lifecycle**: keys are local `TNID` files; TLS certificates are iroh's
  self-authenticated endpoint keys, no PKI. In online mode the endpoint waits up to 15 s for a
  relay at startup; a ticket is a startup snapshot.
- **Local demo**: without `--p2p`, identities/client swarms are ephemeral unless
  `--identity-key`, transport is in-process loopback, ledger is in-memory, single worker per
  node; private mesh requires `--p2p` + existing `--identity-key`, with no OS sandbox for
  llama-server, no sharding/TEE/persistence. Gateway
  streaming goes through the same coordinator streaming path over loopback.
