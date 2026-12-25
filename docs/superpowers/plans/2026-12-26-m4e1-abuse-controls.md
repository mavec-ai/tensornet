# M4-E-1 Abuse Controls, Connection Caps, Cancellation and Metrics — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Harden public and private-mesh iroh servers with bounded per-IP/per-key token buckets, connection caps, per-IP-aware directory/mesh-auth/inference concurrency caps, pre-auth mesh gating, prompt inference cancellation with an abort/unpaid-work budget, and a public `ServerMetricsSnapshot` API — with no wire/ALPN changes and honest residuals.

**Architecture:** New `tensornet-iroh::abuse` module owns public `AbuseConfig`/`RateLimitConfig`/`TokenBucketConfig`, bounded integer token buckets (`RateLimiter`, `AbortBudget` with reserve/refund), and `ConnectionLimiter`; `limiter.rs` is extended to global+per-IP+per-peer concurrency; `metrics.rs` owns atomic counters and public `ServerMetricsSnapshot`; `server.rs` wires an `AbuseState` into every public/mesh handler and implements latch-based cancellation for non-stream/stream inference; `IrohNode::metrics()` snapshots controls. CLI defaults enable all controls without new flags.

**Tech Stack:** Rust 1.96.1, edition 2024, tokio 1.55 (`select!`, `Notify`, `timeout_at`, `Instant`), iroh 1.7.0 (`Connection::paths`, `TransportAddr`), serde (`Serialize`), tensornet-core `NodeId`. No new external crates; existing workspace `serde_json` is added as a dev-dependency for the snapshot serialization test.

**Spec:** `docs/superpowers/specs/2026-12-26-m4e1-abuse-controls-design.md`

## Global Constraints

- `#![forbid(unsafe_code)]`; no panics/unwraps on network/config input; no new external crates; workspace lints/clippy `-D warnings`; rustdoc `-D warnings`.
- Public wire compatibility: no ALPN changes, no wire v2/mesh record/frame changes, no new `RemoteErrorCode`; reuse `RemoteErrorCode::Overloaded` with the exact messages in the spec. Existing success and post-admission denial messages preserved; existing inference overload message `"too many in-flight requests"` preserved.
- Exact default config values: connections 64 global / 16 per-IP / 8 per-key; inference concurrency 8 global (`max_in_flight_requests`) / 4 per-IP (`max_in_flight_per_ip`) / 2 per-peer (`max_in_flight_per_peer`); directory 16/8/4; mesh auth 16/8/4; `max_tracked_rate_keys = 4096` per limiter; rate buckets directory ip 64/125ms key 32/250ms; mesh_auth ip 32/125ms key 16/250ms; inference ip 32/250ms key 16/500ms; abort_budget ip 16/5s key 8/10s.
- Gate order: connection cap → mesh pre-auth (concurrency then rate) → read/admission → directory/inference gates **concurrency first, then abort budget (inference), then rate**. Concurrency overload, abort-budget and rate rejections consume no rate/abort tokens (only requests/connections that pass the rate gate consume rate tokens); pre-start rejections consume no abort budget.
- Lifetimes: connection permit held through `finish_connection`/`close_grace`; mesh-auth permit dropped immediately after admission decision; directory permit dropped after response build before write/finish; inference permit + abort reservation dropped/refunded after `write_terminal` result and before `finish_connection`. Abort reservation refunds on successful terminal write; `mark_unpaid` on client close, request timeout, stream writer failure, or terminal write/finish failure.
- Token bucket exact semantics: idle-full resets clock; cap resets clock; partial remainder preserved across debits; debit never resets `updated`; refund refills then adds one, resets clock when full, and never inserts absent keys; prune full buckets excluding requested keys; missing insert+debit all-or-nothing; `TableFull` fail closed.
- IP keying: select IP path preferred else first open IP path, captured once per connection; normalize IPv4-mapped to v4 and IPv6 to /64; relay-only has no IP (key bucket only).
- Metrics: `ServerMetricsSnapshot` public serde `Serialize`; `mesh_auth_denied_total` increments exactly at enumerated sites; at quiescence `inference_started_total == inference_responses_total + inference_aborted_by_client_total + inference_write_failed_total` and active gauges are 0.
- Process: TDD (write failing test, verify fail, implement, verify pass, refactor); every commit preceded by fresh subagent review with all findings fixed/reconfirmed; before each commit run fmt/clippy/workspace tests/rustdoc; before final commit run env-gated real tests and public + private-mesh CLI smokes; push and monitor GitHub Actions until green; update spec status + Delivered record with exact evidence.

## Review Focus

1. Pre-start rejection semantics: with rate burst 1/2 and a saturated concurrency cap, repeated overloaded requests must keep returning the existing overloadable error (`"too many in-flight requests"` / `"too many in-flight directory requests"`) and must not drain rate or abort tokens; rate-limited requests must refund abort reservations.
2. Cancellation/metrics race: client connection close vs stream chunk-writer failure vs timeout vs service completion must latch exactly one outcome; timeout + terminal write failure must increment both `inference_timed_out_total` and `inference_write_failed_total`; service-error terminal success must refund budget and increment responses; quiescent partition must balance.
3. Permit/reservation lifetime: a raw client that reads a successful response and deliberately keeps its QUIC connection open must not hold class permits/gauges or abort tokens through `close_grace`; connection permit remains held.
4. Bounded bucket edge cases: idle-full no banking, partial remainder across sub-interval debits, requested key excluded from prune, two missing keys/one slot TableFull with no debit/insertion, refund after prune does not re-grow table, per-IP headroom prevents one IP rotating keys from monopolizing global slots.
5. Mesh precedence/metrics: pre-auth exhaustion closes before auth/read (no structured denial); mesh directory offered-revocation denials after `merge_view` return Overloaded under post-auth directory gate exhaustion without incrementing `mesh_auth_denied_total`; denied metric increments once for valid admission denials.

---

### Task 1: Abuse primitives, config, metrics and limiter per-IP axis

**Files:**
- Create: `crates/tensornet-iroh/src/abuse.rs`
- Create: `crates/tensornet-iroh/src/metrics.rs`
- Modify: `crates/tensornet-iroh/src/limiter.rs`
- Modify: `crates/tensornet-iroh/src/endpoint.rs`
- Modify: `crates/tensornet-iroh/src/lib.rs`
- Modify test config literals: `crates/tensornet-iroh/tests/transport.rs`, `tests/mesh.rs`, `tests/real_llama.rs` (add `abuse: AbuseConfig::default()`)

**Interfaces:**
- `abuse.rs` public:
  - `pub struct TokenBucketConfig { pub burst: u32, pub refill_interval: Duration }`
  - `pub struct RateLimitConfig { pub ip: TokenBucketConfig, pub key: TokenBucketConfig }`
  - `pub struct AbuseConfig { pub max_connections, max_connections_per_ip, max_connections_per_key, max_in_flight_per_ip, max_directory_in_flight, max_directory_per_ip, max_directory_per_peer, max_mesh_auth_in_flight, max_mesh_auth_per_ip, max_mesh_auth_per_peer, max_tracked_rate_keys: usize; pub directory_rate, mesh_auth_rate, inference_rate, abort_budget: RateLimitConfig }` (derive `Clone, Debug, PartialEq, Eq`; `Default`; `pub(crate) fn validate(&self) -> Result<(), IrohError>`)
  - Constants `DEFAULT_MAX_CONNECTIONS=64`, `_PER_IP=16`, `_PER_KEY=8`, `DEFAULT_MAX_IN_FLIGHT_PER_IP=4`, `DEFAULT_MAX_DIRECTORY_IN_FLIGHT=16`, `_PER_IP=8`, `_PER_PEER=4`, `DEFAULT_MAX_MESH_AUTH_IN_FLIGHT=16`, `_PER_IP=8`, `_PER_PEER=4`, `DEFAULT_MAX_TRACKED_RATE_KEYS=4096`, `DEFAULT_DIRECTORY_RATE` (ip 64/125ms, key 32/250ms), `DEFAULT_MESH_AUTH_RATE` (ip 32/125ms, key 16/250ms), `DEFAULT_INFERENCE_RATE` (ip 32/250ms, key 16/500ms), `DEFAULT_ABORT_BUDGET` (ip 16/5s, key 8/10s).
- `abuse.rs` crate-private runtime:
  - `pub(crate) fn normalize_ip(ip: IpAddr) -> IpAddr` (v4-mapped→v4; IPv6 lower 64 bits zeroed).
  - `pub(crate) enum RateDenial { Ip, Key, TableFull }`; `BucketKey { Ip(IpAddr), Node(NodeId) }`; internal `BucketStore` with `try_take_all(keys, now)`, `refund(keys, now)`, `prune_full(now, exclude)`, exact refill algorithm from spec; deterministic tests call store directly.
  - `pub(crate) struct RateLimiter` with `new(RateLimitConfig, usize) -> Result<Self, IrohError>`, `try_acquire(&self, ip: Option<IpAddr>, key: NodeId, now: Instant) -> Result<(), RateDenial>`.
  - `pub(crate) struct AbortBudget` with `new(RateLimitConfig, usize) -> Result<Self, IrohError>`, `try_reserve(self: &Arc<Self>, ip, key, now) -> Result<AbortReservation, RateDenial>`; `AbortReservation::mark_unpaid(&mut self)`; `Drop` refunds at `Instant::now()` unless unpaid; keys stored per reservation (max 2; no re-insert when absent).
  - `pub(crate) enum ConnectionDenial { Global, PerIp, PerKey }`; `pub(crate) struct ConnectionLimiter` with `new(max_global, max_per_ip, max_per_key) -> Result<Self, IrohError>`, `try_acquire(self: &Arc<Self>, ip: Option<IpAddr>, key: NodeId) -> Result<ConnectionPermit, ConnectionDenial>`, `in_use(&self) -> usize`; `ConnectionPermit` RAII cleans maps; check order global → per-IP → per-key.
- `limiter.rs`:
  - `Limiter::new(max_global, max_per_peer, max_per_ip) -> Result<Self, IrohError>`,
  - `try_acquire(self: &Arc<Self>, peer: NodeId, ip: Option<IpAddr>) -> Option<Permit>` checking global → per-IP (normalized) → per-peer,
  - `in_use(&self) -> usize`, maps remove zero entries on drop; test-only map-emptiness assertion helper.
- `metrics.rs`:
  - `pub struct ServerMetricsSnapshot` with exact fields: `connections_active`, `connections_accepted_total`, `connections_rejected_global_total`, `connections_rejected_per_ip_total`, `connections_rejected_per_key_total`, `directory_active`, `directory_started_total`, `directory_rate_limited_total`, `directory_overloaded_total`, `mesh_auth_active`, `mesh_auth_attempts_total`, `mesh_auth_rate_limited_total`, `mesh_auth_overloaded_total`, `mesh_auth_denied_total`, `inference_active`, `inference_started_total`, `inference_responses_total`, `inference_rate_limited_total`, `inference_abort_budget_rejected_total`, `inference_overloaded_total`, `inference_aborted_by_client_total`, `inference_timed_out_total`, `inference_write_failed_total` — all `pub u64`, derive `Clone, Copy, Debug, Default, PartialEq, Eq, Serialize`.
  - `pub(crate) struct ActiveGauges { connections, directory, mesh_auth, inference: usize }`; `pub(crate) struct ServerMetrics` with matching `AtomicU64` counters, `new()`, `snapshot(&self, ActiveGauges) -> ServerMetricsSnapshot`; `pub(crate) fn bump(&AtomicU64)`.
- `endpoint.rs`: `IrohServerConfig` gains `pub abuse: AbuseConfig` (default `AbuseConfig::default()`); `validate` calls `self.abuse.validate()?`; all existing validation unchanged; tests for zero fields.
- `lib.rs`: `mod abuse; mod metrics;` and re-export `AbuseConfig, Connection? no (runtime private)`, `RateLimitConfig`, `TokenBucketConfig`, all `DEFAULT_*` constants, `ServerMetricsSnapshot`.

- [x] **Step 1: Write failing unit tests declaring the API.**
  - Add `#[cfg(test)] mod tests` in `abuse.rs` covering: IP normalization (v4 unchanged, `::ffff:192.0.2.1` → v4, `2001:db8:abcd:1234:ffff::1` → `2001:db8:abcd:1234::`); defaults equal spec values; validation rejects zero for every new usize limit and zero burst/zero refill for every rate config; BucketStore idle-full no banking (burst 1 interval 1s: create t0, consume t0+900ms, deny t0+1.0s, allow t0+1.9s); partial remainder across debits (burst 2 interval 1s: debits at 0.5s and 1.0s, next succeeds at 1.5s); cap reset; atomic multi-key no debit (IP tokens untouched when key zero; key untouched when IP zero); prune full excluding requested keys; requested full key debited correctly; two missing keys one slot → TableFull with `len()==0`; debt-full TableFull then recovery after refill; refund-to-full resets clock; refund absent key no re-insert; RateLimiter/AbortBudget validation errors; AbortBudget reserve/refund/unpaid/IP+key consumption/refill recovery/table-full; ConnectionLimiter global/per-IP/per-key priority, RAII release, `in_use`, map cleanup.
  - Add `limiter.rs` tests: existing tests updated to pass `ip`/new constructor; new test: global=2, per_peer=1, per_ip=1 → peer A IP1 takes slot, peer B IP1 denied (per-IP before per-peer check), peer C IP2 succeeds (different-IP headroom), global full denies peer D IP3, drop releases and cleanup; rejects zero max_per_ip; `in_use` gauge.
  - Add `metrics.rs` test: zero snapshot fields, atomic increments/snapshot values, JSON serialize contains field names (serde_json is dev-dependency? use `serde_json` from workspace dev-deps if available in tensornet-iroh dev-deps—if not add `serde_json.workspace = true` to dev-dependencies or unit test compile with serde::Serialize trait via `serde::ser::Serialize`? Prefer adding dev-dep only if needed; otherwise test `serde_json::to_value` after adding dev-dep).
  - Add `endpoint.rs` tests: default config validates; each new zero field fails with `IrohError::Config`.
- [x] **Step 2: Run red tests** (`cargo test -p tensornet-iroh --lib abuse:: limiter:: metrics:: endpoint::` or equivalent) and confirm missing types/methods fail.
- [x] **Step 3: Implement `abuse.rs` exact BucketStore/refill/refund/prune rules, `RateLimiter`, `AbortBudget`/reservation, `ConnectionLimiter`/permit, public config/defaults/validation; extend `limiter.rs`; implement `metrics.rs`; update `endpoint.rs`, `lib.rs`, and test config literals in `tests/transport.rs`, `tests/mesh.rs`, `tests/real_llama.rs` (`use ...AbuseConfig`, add `abuse: AbuseConfig::default()`).**
- [x] **Step 4: Run green local checks**:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test -p tensornet-iroh --lib`
  - `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 cargo test --workspace --locked`
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
  Expected: all pass, 315 existing workspace tests + new unit tests, 7 ignored.
- [x] **Step 5: Fresh subagent review of diff; fix findings and re-confirm.** Then commit:
  `feat(iroh): add bounded abuse-control primitives, config and server metrics`

---

### Task 2: Server enforcement, cancellation/abort budget, metrics API and integration tests

**Files:**
- Modify: `crates/tensornet-iroh/src/server.rs`
- Modify: `crates/tensornet-iroh/tests/transport.rs` (update `SlowCancelService` to notify on drop)
- Create: `crates/tensornet-iroh/tests/abuse.rs`
- Modify: `crates/tensornet-iroh/tests/mesh.rs` (mesh abuse/denial metric tests)

**Interfaces:**
- `server.rs`:
  - constants `APP_CLOSE_OVERLOADED: u32 = 3`, `APP_CLOSE_RATE_LIMITED: u32 = 4`; messages `DIRECTORY_RATE_LIMITED = "directory rate limit exceeded"`, `DIRECTORY_OVERLOADED = "too many in-flight directory requests"`, `INFERENCE_RATE_LIMITED = "inference rate limit exceeded"`, `ABORT_BUDGET_EXHAUSTED = "inference abort budget exhausted"`, existing `"too many in-flight requests"` preserved.
  - `struct AbuseState { connections, inference_limiter, directory_limiter, mesh_auth_limiter, directory_rate, mesh_auth_rate, inference_rate, abort_budget, metrics }` all `Arc`; `new(&IrohServerConfig) -> Result<Self, IrohError>`; `snapshot(&self) -> ServerMetricsSnapshot` using limiter `in_use()` gauges.
  - `NodeState { node_id, service, manifests, directory, mesh, abuse: AbuseState, config }`; `NodeState::metrics() -> ServerMetricsSnapshot`; `IrohNode` holds `state: Arc<NodeState>` and exposes `pub fn metrics(&self) -> ServerMetricsSnapshot`.
  - free helpers `remote_node(&Connection) -> NodeId`, `connection_ip(&Connection) -> Option<IpAddr>` (selected IP path else first IP path; normalized).
  - `NodeState` helpers:
    - `admit_connection(&self, &Connection, remote, ip) -> Option<ConnectionPermit>` (increments accepted or matching rejected counter; closes `APP_CLOSE_OVERLOADED` b"connection limit").
    - `begin_mesh_auth(&self, &Connection, remote, ip) -> Option<Permit>` (attempts++; concurrency permit then rate; overloaded closes `APP_CLOSE_OVERLOADED` b"mesh auth overloaded"; rate closes `APP_CLOSE_RATE_LIMITED` b"mesh auth rate limit").
    - `begin_directory(&self, ip, key) -> Result<Permit, &'static str>` (limiter then rate; started on success).
    - `begin_inference(&self, ip, key) -> Result<(Permit, AbortReservation), &'static str>` (limiter → abort reserve → rate; started on success).
    - `write_terminal(&self, &Connection, SendStream, &WireFrame) -> bool` (io_timeout write+finish; closes `APP_CLOSE_PROTOCOL_ERROR` on failure; replaces `write_stream_terminal`).
    - `enum InferOutcome { ClientClosed, TimedOut, Service(Result<InferResponse, NetError>) }`; `run_infer_cancellable(&self, &Connection, InferRequest) -> InferOutcome` using biased select `connection.closed()` / `timeout_at(request_timeout, service.infer)`.
    - `mesh_directory_admission(&self, remote, &MeshSyncRequest) -> Result<NodeId, MeshDirectoryMessage>` preserving existing checks/messages (mesh configured, clock, own membership, mesh id, delegation → invitee); `mesh_directory_response_after_admission(&self, request, caller_invitee) -> MeshDirectoryMessage` containing the remaining merge/revocation/own-manifest/packing logic and incrementing `mesh_auth_denied_total` exactly at caller-revoked and own-membership-invalid/own-revoked denial returns.
  - Handler wiring:
    - `handle_infer` and `handle_infer_stream`: connection guard; mesh `begin_mesh_auth` permit held through read+admission then dropped; read auth/frames; mesh admission (increment denied once on `mesh_inference_admission` Err); existing invalid-frame/denial handling; `begin_inference`; outcome routing table from spec; streaming writer Notify + outcome enum (ClientClosed/WriterFailed/TimedOut/ServiceDone) + drop service future/abort writer + terminal write + metric/budget/permit drop before `finish_connection`.
    - `handle_directory`, `handle_directory_v2`: connection guard; read; valid request → `begin_directory(ip, remote)` → response build under permit → drop permit → write → finish.
    - `handle_mesh_directory`: connection guard; `begin_mesh_auth`; read; SyncRequest → admission (drop auth permit; denied metric for HandlerFailed) → `begin_directory(ip, invitee)` → response after admission under permit → drop permit → write → finish; wrong kind InvalidRequest.
  - Existing `streaming_client_cancel_stops_server_service_and_releases_permit` test service: add `NotifyOnDrop` guard so `stopped` fires when server drops the future.
- Integration test file `tests/abuse.rs`: offline helpers (offline endpoint/client/server config with configurable abuse, mock worker, FailingService/Blocking service/BlockingManifestSource/DropNotify service, raw endpoint helpers, `collect_channel`, polling helper `wait_until` with deadline for metrics). Tests (names/assertions):
  1. `connection_cap_rejects_excess_and_releases_after_close`: max_connections=1; blocking first request; second infer fails (Transport); metric rejected_global=1, active=1; release first; wait active==0 (poll until close_grace finished); next request succeeds; accepted increments; active returns 0 after shutdown/close.
  2. `public_directory_rate_limit_rejects_and_recovers`: directory key burst 1 refill 150ms, ip high; first `manifests()` ok; second returns Remote Overloaded `"directory rate limit exceeded"` with metrics rate_limited=1 started=1; wait >refill then third ok.
  3. `directory_overload_does_not_drain_rate_bucket`: max_directory_in_flight=1, per_ip/per_peer high, directory key burst 2; blocking ManifestSource holds first; repeated second manifests calls return Overloaded `"too many in-flight directory requests"` (>=2 attempts), rate_limited remains 0; release; second request uses remaining rate token and succeeds.
  4. `public_inference_rate_limit_and_overload_precedence`: inference key burst 2, ip high, max_in_flight_requests=1/per_peer=1; blocking first request consumes 1 token; repeated second requests return Overloaded `"too many in-flight requests"` and rate_limited stays 0; release first; next request succeeds using remaining token; next after that returns Overloaded `"inference rate limit exceeded"` (rate_limited=1).
  5. `public_inference_per_ip_rate_limit_on_loopback` + `public_inference_per_ip_isolation_when_second_loopback_available`: probe `std::net::UdpSocket::bind("127.0.0.2:0")`; if err, eprintln skip; else run server on 127.0.0.1, raw endpoint A bound 127.0.0.1:0 and B bound 127.0.0.2:0, inference ip burst 1 refill long, key burst high; request A1 ok, A2 Overloaded rate, B1 ok; metrics rate_limited=1. Use raw server/client helpers supporting bind_addr.
  6. `streaming_cancel_drops_service_promptly_and_consumes_abort_budget`: abort budget key burst 1 refill 60s, ip high, inference rate high; custom service signals entered, then awaits pending forever with a DropNotify guard; client stream task receives? service never emits; drop rx (or drop client task) causing client connection close; wait drop notify within 2s while request_timeout=10s; poll metrics active=0, aborted_by_client=1, started=1, responses=0, write_failed=0; server healthy? next request gets Overloaded `"inference abort budget exhausted"` (eligible request but budget 0), metrics abort_budget_rejected=1.
  7. `abort_budget_refunds_completed_and_service_error_terminals`: abort key burst 1 refill 60s (ip high); first normal infer succeeds; second normal infer succeeds (refund); FailingService variant test: configure FailingService server, first infer returns HandlerFailed Remote; second request also reaches service and returns HandlerFailed (not abort budget); metrics responses=2 started=2.
  8. `abort_budget_exhaustion_and_refill_recovery`: key burst 2 refill 150ms, ip high; 3 normal requests succeed sequentially; abort one stream (service drop) consumes token; one more normal succeeds (remaining token refunded); abort another consumes last? Design exact counts carefully using burst 3: 4 normal successes, abort consumes 1 (tokens 2 left), 2 normal successes, then abort consumes 1 (tokens 0? Wait refunds keep tokens unchanged for normal; abort subtracts. Start burst 3: normal no net; abort1 ->2; normal no net; abort2->1; abort3->0; next normal rejected. Test with burst 2: normal, normal, abort1 ->1, normal, abort2 ->0, next rejected; sleep refill+ margin, next succeeds).
  9. `non_stream_disconnect_cancels_service_and_consumes_budget`: custom blocking non-stream service with entered + DropNotify guard; client `infer` spawned then client endpoint closed/disconnect (drop client task? use raw endpoint: connect, send request, then `connection.close(0, b"bye")` while service blocks); assert drop notify promptly, metrics aborted_by_client=1, active=0, next request hits abort budget (burst1). Also verifies no terminal write.
  10. `streaming_chunk_writer_failure_drops_service_and_counts_write_failed`: abort budget burst 1 refill long; custom service emits one delta immediately then loops sending deltas (or waits) with DropNotify; raw client opens ALPN_INFERENCE_STREAM, opens bi, sends request + finish, then `recv.stop(0)` without reading; server writer write fails → WriterFailed; assert service drop notify (or guard) promptly, metrics write_failed=1, aborted=0, responses=0, active=0, next request abort-budget rejected.
  11. `terminal_write_failure_and_timeout_write_failure_accounting`: (a) non-stream raw client sends request then `recv.stop(0)` (fast service completes; terminal write fails): metrics responses=0, write_failed=1, aborted=0, budget consumed (second request rejected abort budget); (b) slow service with request_timeout=200ms, abort budget key burst 1 ip high; raw client sends request then `recv.stop(0)` and holds connection open >400ms; wait metrics timed_out=1 AND write_failed=1, responses=0; active=0; next request abort-budget rejected.
  12. `permits_release_before_close_grace`: server close_grace=1500ms, abort budget key burst 1 refill long, inference rate burst high; raw client sends request, reads terminal frame, does NOT close connection; poll metrics responses=1, inference_active=0 within 500ms; second raw client request (different endpoint key to avoid any connection cap) succeeds (proving abort budget refunded before close_grace); metrics responses=2; connections_active still >=1 until raw clients close; after close poll connections_active==0. Also directory variant maybe: after directory response keep raw connection open, poll directory_active==0.
  13. `load_style_caps_and_metrics_accounting`: configure small caps (connections 4 global / 2 per-IP / 1 per-key; inference 2 global / 1 per-IP / 1 per-peer; rate high; abort high; directory 2/1/1); spawn many concurrent raw/Tokio tasks issuing requests from one/multiple keys; assert excess rejected (Transport/Overloaded), no panics, after all done active gauges 0, `inference_started_total == responses + aborted + write_failed`, server handles final request. Keep timeouts generous (connect 5s, io/request 5-10s).
- Mesh tests in `tests/mesh.rs`:
  14. `mesh_auth_rate_limit_rejects_before_auth_and_recovers`: mesh_auth_rate ip/key burst 1 refill 150ms, other limits high; valid mesh directory/infer first ok; second mesh request from same invitee/IP closes connection/returns transport error; metrics mesh_auth_attempts>=2, mesh_auth_rate_limited=1, mesh_auth_denied not increased; after refill next mesh request succeeds.
  15. `mesh_auth_concurrency_per_ip_blocks_rotating_keys`: max_mesh_auth_in_flight=2, per_ip=1, per_peer=1, mesh_auth_rate high, io_timeout 2s; raw connection #1 (seed X) connects to ALPN_INFERENCE_MESH and does not open/send anything (holds per-IP auth permit); raw connection #2 (seed Y, same IP 127.0.0.1, different endpoint key) sends a valid mesh inference; server closes/rejects before auth with `mesh_auth_overloaded_total=1` (per-IP limiter denial) even though global has 1 slot free; close #1; next valid mesh request succeeds (load permit released); active gauge 0. (Unit `Limiter` test covers other-IP headroom.)
  16. `mesh_inference_rate_uses_invitee_key_across_delegates`: configure inference_rate key burst 1 refill long, ip high; invitee with two delegate client endpoints A/B; A mesh infer succeeds (or directory sync first), B mesh infer returns Overloaded `"inference rate limit exceeded"` (shared invitee bucket); B's metrics rate_limited=1. (If clients use raw delegates, call raw_mesh_infer with same invitee delegation delegate==seed; both delegate endpoint keys exist for different seed via delegation_for; ensure both admitted active members.)
  17. `mesh_auth_denied_metric_counts_admission_and_offered_revocation_once`: existing invalid delegation paths (`mesh_admission_denies_wrong_mesh_expired_tampered_and_revoked_callers` or new concise test) assert `mesh_auth_denied_total` increments by 1 per denied call (fresh server), including an offered revocation that revokes caller after merge (raw mesh directory request with offer revoking caller) and own membership invalid; tampered auth denial increments once; rate-limited gate does not increment denied.
- [x] **Step 1: Write failing integration tests** in `tests/abuse.rs` and `tests/mesh.rs` (new tests referencing `IrohNode::metrics`, `AbuseConfig`, error messages/metric names) and update `SlowCancelService` with drop notify; run them to see compile/test failures.
- [x] **Step 2: Implement `server.rs` wiring** exactly per spec: `AbuseState`, helpers, connection guard, mesh pre-auth gate, directory/inference gates with concurrency-first, latch-based cancellation non-stream/stream, writer Notify, terminal write helper, permit/reservation drop before `finish_connection`, mesh directory split + denied metric sites, `IrohNode::metrics`, `state` field. Remove old limiter field and obsolete `write_stream_terminal`.
- [x] **Step 3: Run new tests green locally** (targeted `cargo test -p tensornet-iroh --test abuse`, `--test mesh`, `--test transport`), fix races/timing (poll metrics with deadlines; CI-safe timeouts ≥5s; dynamic sleeps).
- [x] **Step 4: Run full gates**: fmt, clippy `-D warnings`, workspace tests `--locked` (expected 315 + new tests passed, 7 ignored), rustdoc `-D warnings`. Verify no warnings.
- [x] **Step 5: Fresh subagent review of diff; fix all High/Medium findings and re-confirm "No findings".** Commit:
  `feat(iroh): enforce abuse controls, cancel inference promptly and expose server metrics`

---

### Task 3: Documentation, env-gated real tests, CLI smokes, final verification, CI

**Files:**
- Modify: `docs/threat-model.md`
- Modify: `docs/roadmap.md`
- Modify: `docs/architecture.md`
- Modify: `docs/protocol.md`
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-12-26-m4e1-abuse-controls-design.md` (status delivered + Delivered record/dates if needed)
- Modify this plan: check boxes, add Delivered record with exact test counts, commit hashes, smoke evidence, review findings/resolutions.

Content requirements:
- `docs/threat-model.md`: add mitigations numbered after 63 (64+): per-IP/per-key token buckets by class with bounded fail-closed tables; connection caps global/per-IP/per-key; per-IP-aware directory/mesh-auth/inference concurrency caps + mesh pre-auth gate before auth/frame work; prompt client-disconnect cancellation + abort/unpaid-work budget; metrics snapshot. Update existing residual rows (mesh limiter/compromise, unbounded directory DoS, aborted streams unpaid work, worker DoS/rate limiting, mid-stream revocation maybe still residual for revocation) to state what M4-E-1 closes and exact residual wording from spec: post-handshake enforcement/pre-handshake bounds by iroh; relay-only no IP + NAT/IPv6 /64; bounded tables fail-closed + distributed Sybil crowd M6; pre-start token semantics; mesh pre-auth close vs structured denial; mesh directory offered-revocation denial precedence; llama backend compute tail after local drop; no partial billing; no gateway rate limits; no pooling (M4-E-2).
- `docs/roadmap.md`: add M4-E-1 delivered section (deliverables, defaults, tests, deferred honestly: connection pooling/M4-E-2, WAN benchmarks, partial billing, persisted state M6, multi-mesh); update M4-E section to mark M4-E-1 done and M4-E-2 next (pooling/benchmarks/stream_options/n>1 if prioritized); update all M4-E/M6 residual pointers that M4-E-1 now covers; update test counts from 315/7 to exact new counts in M4-D-2 history? Keep historical counts in M4-D-2 delivered record; update current totals in top/status wherever "315" appears as current.
- `docs/architecture.md`: document AbuseState/controls ordering, metrics API, cancellation flow, defaults table/config, updated limitation/residual text (replace "no abuse controls" claims); update wire contract table row and transport limitations.
- `docs/protocol.md`: document rate-limit/abort/overload semantics under existing `RemoteErrorCode::Overloaded` messages, app close codes 3/4, connection caps, pre-auth mesh gate, abort budget/cancellation, no wire schema changes; update open items removing M4-E-1 covered controls (leave pooling, stream_options, partial billing, persistence).
- `README.md`: update status/capability table/transport row/quickstart evidence/residuals (remove stale "no abuse controls/rate limits" claims; state M4-E-1 delivered; next M4-E-2; note config via `IrohServerConfig.abuse` and CLI defaults; metrics via `IrohNode::metrics()`).

- [x] **Step 1: Update all docs consistently** with exact behavior/defaults/metrics names and honest residuals; ensure no stale claims that M4-E-1 controls are missing.
- [x] **Step 2: Full gates**:
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 cargo test --workspace --locked` (record exact passed/ignored)
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
- [x] **Step 3: Env-gated real tests** (record output):
  - `TENSORNET_TEST_GGUF="$HOME/.cache/tensornet/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" TENSORNET_TEST_LLAMA_SERVER=/opt/homebrew/bin/llama-server CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 cargo test -p tensornet-llama -- --ignored`
  - same env + `cargo test -p tensornet-iroh --test real_llama -- --ignored` (2 tests public + mesh; verify default abuse controls don't break real streaming; watch abort budget/refund).
- [x] **Step 4: CLI smokes**:
  - Build CLI (`cargo build -p tensornet-cli --locked` or use target/debug binary) and run public P2P smoke with mock/mock or real model: two nodes, node B gateway chats via node A, clean shutdown 0/no leftover processes.
  - Run private-mesh four-node smoke (A real SmolLM2 mesh node, B/C mock mesh clients via mesh invite, public node P sees nothing, clean shutdown) using temp dirs/keys/tokens; verify no leftover llama-server processes (`pgrep -fl llama-server` or targeted check after ensuring none pre-existing).
- [x] **Step 5: Fresh subagent review of docs + overall diff; fix findings; re-confirm.**
- [x] **Step 6: Commit docs** (`docs: document M4-E-1 abuse controls, cancellation and metrics`), fill Delivered record with commit hashes/counts/evidence and amend or separate final docs commit if needed (all commits reviewed). Push to `origin main`; `gh run list --limit 3`; `gh run watch <id> --exit-status`; if CI fails, diagnose log-failed, fix with test/code review + gates, commit/push, repeat until CI `success`. Confirm `git status --short` clean and report CI URL/status.

## Self-check notes

- Spec coverage: config/defaults/validation (Task 1), primitives/BucketStore/limiter/metrics (Task 1), all handler gates/order/lifetimes/metrics denial sites/cancellation (Task 2), docs/gates/real/smokes/CI (Task 3).
- Type consistency: `AbuseConfig` field names/defaults used identically in Task 1 and server Task 2; `ServerMetricsSnapshot` field names exact; helper signatures exact; `Limiter::new` 3-arg update reflected in `AbuseState::new`.
- Test coverage matches spec Edge/Review Focus items; per-IP loopback alias probe documented for macOS skip/Linux CI.

## Delivered record

- Delivered: 2026-12-26. Feature commit `b82a7dd`; docs commit contains this plan/spec and
  README/architecture/protocol/threat-model/roadmap. Deviation from task grouping: Task 1
  primitives/config/metrics and Task 2 server enforcement/cancellation/integration tests were
  delivered in one reviewed feature commit (standalone primitives would fail `-D warnings`
  dead-code gates before server wiring).
- Reviews: builder-check of the spec (2 High / 3 Medium / 2 Low + residual wording) resolved in
  the spec; feature diff review found no High, 2 Medium (CI-flaky 150 ms deny windows split into
  60 s deny + 150 ms recovery with 300 ms sleep; added non-stream + streaming
  timeout-with-delivered-terminal test asserting metrics/budget/partition) and 2 Low
  (frame-kind check moved before mesh admission with wrong-frame regression; held-blocking
  tests raised io/request timeouts to 20 s, close_grace 10 s, stop/timeout margins 300/400 ms,
  metrics wait deadline 20 s); fixes re-reviewed as "No findings".
- Final gates: fmt clean; clippy `-D warnings` clean; workspace **358 passed + 7 ignored**
  (iroh 53 unit incl. 18 abuse + 2 metrics + 5 limiter, 15 abuse integration, 21 mesh, 31
  transport); rustdoc `-D warnings` clean; env-gated real tests 5/5 llama + 2/2 iroh
  `real_llama` passed; public P2P CLI smoke (B -> A verified Paris, cost 240, clean exit/no
  leftover llama-server) and private-mesh four-node CLI smoke (A real SmolLM2 mesh, B verified
  Paris over mesh, C seeded authority revocation -> only `mock-tiny` + chat 404, B dropped A,
  A gateway HTTP 502 fail-closed, public P only `mock-tiny`, clean exit/no leftover
  llama-server) passed. Feature commit CI run `51862169821` green (1m45s); docs commit CI
  monitored after push.
- Residuals documented in `docs/threat-model.md`, `docs/architecture.md`, `docs/roadmap.md`,
  `docs/protocol.md`, and README: post-handshake enforcement boundary/pre-handshake flood
  bounds; relay-only no IP + IPv6 `/64`/NAT sharing; bounded fail-closed rate tables +
  distributed Sybil crowding; pre-start token semantics; mesh pre-auth connection close and
  mesh directory offered-revocation denial precedence; prompt local cancellation with
  llama.cpp backend compute tail; no partial billing/engine hard-cancel RPC; no gateway rate
  limits; no connection pooling/WAN benchmarks (M4-E-2); in-memory metrics/limiter state and
  cache persistence (M6).
