# M4-E-1: Abuse controls, connection caps, cancellation and metrics (transport hardening)

Status: implemented and delivered (M4-E-1)
Date: 2026-12-26
Milestone: M4-E-1 (first increment of M4-E)
Follows: M4-D-2 private meshes and mesh-authority revocation (delivered, commits through `0cb1951`)

## Intent and why

M4-D-1 and M4-D-2 added directory freshness, revocation, private meshes and bounded caches, but
every public and mesh server still has the same abuse gaps:

- No token-bucket rate limits: a peer can send back-to-back directory, mesh-auth or inference
  requests limited only by concurrency caps and timeouts.
- No maximum connection cap: every accepted QUIC connection spawns a protocol handler that may
  wait on streams/authentication, bounded only by global/per-peer in-flight inference permits.
- Directory and mesh-auth work is not concurrency-limited like inference. In mesh mode the
  server reads the auth/request frames and runs admission verification *before* checking the
  inference limiter, so unauthenticated connections can cause bounded I/O and Ed25519 work.
- Streaming cancellation is late: a spawned writer task notices a closed connection and drops
  the delta receiver, but the main handler keeps awaiting `service.infer_stream` until the
  service notices a closed channel (or `request_timeout` expires). A service that has not yet
  emitted a delta (for example prompt processing), or a custom `NodeService` that ignores the
  delta channel, keeps doing unpaid work after the client is gone. Non-streaming inference is
  never cancelled on disconnect at all.
- There is no per-client abort/unpaid-work budget: a client can repeatedly consume tentative
  deltas and disconnect before completion with no consequence beyond the per-request timeout.
- There are no transport metrics for rate-limit rejections, concurrency rejections, cancellations
  or active connections/requests, so operators/tests cannot observe the controls.

M4-E-1 closes these gaps at the iroh server protocol boundary without changing wire v2 or mesh
record schemas. Setting up connection reuse/pooling, WAN benchmarks and partial settlement is
left to M4-E-2 / M6.

## Research findings (current code and iroh 1.7 APIs)

- `crates/tensornet-iroh/src/limiter.rs` only implements a global/per-peer `Limiter` for
  inference; `NodeState.limiter` is checked after frame parsing and mesh admission in
  `handle_infer`/`handle_infer_stream`. Directory handlers (`handle_directory`,
  `handle_directory_v2`, `handle_mesh_directory`) have no limits.
- `IrohServerConfig` currently exposes only endpoint options, io/request/close timeouts and the
  two inference in-flight caps. The CLI uses `..IrohServerConfig::default()`.
- `handle_infer_stream` spawns a writer task that exits on `connection.closed()` or write
  failure/timeout, which drops `delta_rx`. The main task only awaits the service future under
  `request_timeout` and then awaits the writer; it never selects on `connection.closed()` or
  writer failure. Dropping `service.infer_stream` drops the `Worker`/engine future, the
  supervisor mutex guard and the llama-server Unix HTTP response stream/socket, which promptly
  cancels the local await and disconnects our side; it does not by itself guarantee that
  `llama-server` stops backend compute immediately (llama.cpp may keep processing a prompt
  until it next reads/writes the closed socket, and dropping the engine future removes its
  internal timeout timer). The default non-streaming engine path is also a future that can be
  dropped.
- `iroh::endpoint::Connection::paths()` yields open paths; `Path::remote_addr()` is
  `iroh::TransportAddr::{Ip(SocketAddr), Relay(RelayUrl), Custom(..)}`. After the QUIC/TLS
  handshake the remote endpoint id is authenticated (`Connection::remote_id()`), and a direct
  path exposes the peer IP. Relay-only connections do not expose the peer IP.
- `iroh::protocol::RouterBuilder::incoming_filter` runs before the TLS handshake. Its
  `Incoming::remote_addr()` IP is not yet path-validated; charging per-IP buckets there would
  let an attacker fill the bounded bucket table with spoofed sources. We therefore enforce
  connection caps at `ProtocolHandler::accept` (after handshake, before any stream/frame I/O)
  and honestly leave handshake floods before the protocol handler to iroh/noq bounds.
- `WireBody::Error(RemoteErrorCode::Overloaded)` already exists in wire v2 and is what the
  current inference limiter returns. Reusing it keeps the wire schema unchanged and works with
  existing clients/peers; no new error variant is added.
- `tokio::select!`, `Notify` and dropping pinned service futures provide prompt cancellation
  without new dependencies. The server crate already depends on `tokio`, `serde` and
  `tensornet-core`.

## Goals

- Add a reusable, bounded in-process abuse-control module in `tensornet-iroh`:
  - integer token buckets (`burst` + `refill_interval`, one token per interval) keyed by
    normalized IP and by node key, charged atomically: if any key bucket is exhausted the
    request is rejected without debiting the other bucket; idle time while a bucket is full is
    never banked, and refunds never insert absent keys;
  - bounded tracked-key map (`max_tracked_rate_keys` per limiter): prune debt-free full buckets
    (excluding requested keys) when capacity is needed, and fail closed (`TableFull`) if the
    table is still full; never grow without bound;
  - `ConnectionLimiter` with global, per-IP and per-key active connection caps and RAII permits;
  - all concurrency limiters (inference, directory, mesh auth) enforce **global + per-IP +
    per-key** caps with RAII permits, so one IP rotating endpoint keys cannot monopolize the
    global slots;
  - `AbortBudget` with reserve/refund semantics: every started inference reserves one token
    from both its IP and key buckets; normal terminal responses refund it; client aborts,
    request timeouts and write failures keep it consumed.
- Extend `IrohServerConfig` with a documented `abuse: AbuseConfig` (all limits configurable,
  validated before binding) and re-export all public config/snapshot types and defaults.
- Enforce controls in every public and mesh server handler:
  1. connection cap at handler start (global, per-IP, per-remote endpoint key);
  2. mesh pre-auth gate (**rate bucket + concurrency permit keyed by IP/remote endpoint**; both
     axes) *before* reading the auth frame/message and running admission verification;
  3. directory concurrency then rate gates (global + per-IP + per-remote/invitee) keyed by
     remote endpoint (public) or invitee (mesh, post-auth);
  4. inference concurrency permit, then abort budget, then rate gate (global + per-IP +
     per-remote/invitee) keyed by remote endpoint (public) or invitee (mesh, post-auth);
     concurrency overload and abort-budget rejection consume no rate/abort tokens, and
     existing mesh/service denial checks still take precedence so existing denial errors are
     preserved;
  5. mesh-auth attempts/denials counted in metrics with explicitly enumerated denial sites.
- Make inference cancellation prompt and honest:
  - non-streaming: select `service.infer` against `connection.closed()` and `timeout_at`;
    drop the service future on disconnect, consume abort budget, count the abort;
  - streaming: select the service future against `connection.closed()`, writer failure
    notification and `timeout_at`; latch the outcome (service result vs timeout vs client
    close vs writer failure) at the select; drop/abort on disconnect/write failure; await writer
    only after the service finishes/timeouts; keep timeout terminal error semantics;
  - successful terminal writes refund the abort reservation; timeouts, client aborts, chunk
    writer failures and terminal write/finish failures consume it;
  - class concurrency permits, rate checks and abort reservations are dropped/refunded
    immediately after the terminal write/finish result and before `finish_connection`
    (`close_grace`); only the connection permit is held through `close_grace`.
- Add public `ServerMetricsSnapshot` (serde `Serialize`, `Copy`) and `IrohNode::metrics()`
  covering connections, directory, mesh auth, inference started/responses/aborts/timeouts/
  write failures/rejections and active gauges with a partition invariant for started inference.
- Preserve backward compatibility: no wire schema/ALPN changes, no new `RemoteErrorCode`,
  existing success and post-admission denial paths keep their messages and semantics; add
  regression and load-style integration tests for every control.

## Non-goals (deferred honestly)

- Connection pooling/reuse, multiplexing, WAN/scale benchmarks, SSE `stream_options`/`n>1`
  → M4-E-2 / M6.
- Partial billing/settlement for aborted streams; per-token proofs → M6 economics.
- Pre-handshake IP rate limiting or handshake DoS controls (spoofed pre-handshake sources;
  leave to iroh/noq transport bounds; documented residual).
- Multi-mesh, public+mesh simultaneous serving, persisted rate/mesh state → future/M6.
- HTTP gateway rate limiting (the gateway is the local operator/client front; worker
  protection lives at the iroh protocol boundary).
- Prometheus/HTTP metrics endpoint; embedders expose `IrohNode::metrics()` as needed.

## Alternatives considered and choices

### 1. Where rate limiting lives

- **Gateway HTTP middleware** (axum/tower) would only limit a local operator's HTTP clients;
  it cannot protect workers from direct QUIC peers and does not know remote node ids/invitees.
- **External proxy** adds deployment dependency, cannot key mesh admission by invitee id after
  delegation verification, and leaves library embedders unprotected.
- **In-process iroh server gate (chosen)** protects every public and mesh ALPN regardless of
  client, keys on authenticated NodeId/invitee and observed IP, is reusable by embedders and
  unit-testable with deterministic clocks.

### 2. Wire compatibility for rate-limit/concurrency errors

- Adding a new `RemoteErrorCode` variant changes the frozen wire enum and forces old clients to
  decode unknown discriminants.
- **Reuse `RemoteErrorCode::Overloaded` with explicit messages** (`"directory rate limit
  exceeded"`, `"inference rate limit exceeded"`, `"inference abort budget exhausted"`,
  existing `"too many in-flight requests"`, `"too many in-flight directory requests"`) for
  application-level errors after request parsing.
- Connection-cap rejections and mesh pre-auth gate rejections close the QUIC connection with
  new application close codes (`APP_CLOSE_OVERLOADED = 3`, `APP_CLOSE_RATE_LIMITED = 4`); peers
  observe these as an ordinary transport/connection closure, not as a structured `Overloaded`
  error. Wire v2 and mesh frames are unchanged.

### 3. Rate keying and IP observation

- **Per-key only** misses many-NodeId attacks from one source; **per-IP only** misses Sybil keys
  across IPs and shared-NAT fairness and cannot see relay-only peer IPs.
- **Both axes (chosen)**: every rate check charges the observed IP bucket (when a direct IP path
  exists) and the key bucket (remote endpoint id pre-auth; invitee id for mesh post-auth).
  - IP normalization: IPv4 as-is; IPv4-mapped IPv6 (`::ffff:a.b.c.d`) → IPv4; IPv6 → `/64`
    prefix (lower 64 bits zeroed) so a single IPv6 allocation cannot rotate addresses.
    Documented as a coarse anti-abuse key, not identity.
  - Direct path selection: prefer the selected IP path, else the first open IP path; capture
    once at handler start for stable bucket assignment. Relay-only paths expose no peer IP, so
    only key buckets apply; documented residual (no anonymity claim).
  - Bounded map: `max_tracked_rate_keys` per limiter; when a new key needs space, prune buckets
    that have refilled to full (no outstanding debt). If still full, fail closed with
    `TableFull` (counted as a rate-limit rejection) instead of evicting active debt buckets
    (eviction would defeat rate limits by rotating keys). Documented table-crowding residual
    for distributed Sybil sources (M6).

### 4. Token bucket representation

- Floating tokens/sec introduces rounding and harder deterministic tests. **Chosen**: integer
  `TokenBucketConfig { burst: u32, refill_interval: Duration }`, one token per interval,
  refill computed from monotonic `Instant` elapsed intervals; initial bucket full. Unit tests
  inject explicit `Instant`s.
- **Exact refill/refund algorithm** (no idle banking):
  - A bucket stores `tokens`, `updated`, `last_seen`. On access at `now`:
    - if `tokens == burst` (already full): set `updated = now` and return full (idle time while
      full is discarded, never banked);
    - else compute `added = elapsed / refill_interval`; if `added == 0`, keep `updated`
      (preserve partial progress); else `new = min(burst, tokens + added)`; if `new == burst`
      set `tokens = burst` and `updated = now` (discard excess/remainder); otherwise
      `tokens = new` and `updated += added * refill_interval` (preserve remainder).
  - On debit: after refill, subtract one token and update `last_seen = now`; do **not** reset
    `updated`. The preceding refill has already set `updated = now` when the bucket was full or
    hit the burst cap (so a freshly topped-up bucket starts its refill clock at the debit
    instant); otherwise the refill-advanced `updated` is preserved so partial progress toward
    the next token is not lost. Example: burst 2, interval 1 s, initial full `updated = 0`;
    debits at t=0.5 s and t=1.0 s leave tokens=0 and `updated = 0.5 s`, so the next token
    arrives at t=1.5 s (not t=2.0 s).
  - On refund at `now`: refill first; if the key is absent, no-op (never re-insert; preserves
    `max_tracked_rate_keys`); else `tokens = min(burst, tokens + 1)`; if full set
    `updated = now`; update `last_seen`.
- Per operation class (`directory_rate`, `mesh_auth_rate`, `inference_rate`) each has separate
  `ip` and `key` buckets so one class cannot drain another.
- **Atomic multi-bucket check**:
  1. Build requested keys (normalized IP if present + node key).
  2. Refill existing requested buckets; if any has zero tokens, return the exhausted key kind
     (`Ip` or `Key`) without debiting any bucket or inserting missing keys.
  3. For missing requested keys, if `len(buckets) + missing > max_keys`, prune buckets that are
     full at `now` **excluding requested keys**; if still over capacity, return `TableFull`
     with no insertions and no debits (pruning debt-free buckets is the only mutation).
  4. Insert missing buckets full at `now`, then debit every requested key by one token and set
     `last_seen = now` (leave `updated` as produced by the refill/insertion step). All-or-nothing.
  Denied requests never debit the passing axis.

### 5. Connection cap enforcement point

- `incoming_filter` before TLS handshake would need unvalidated remote IPs and cannot know the
  authenticated NodeId; rate tables keyed on unvalidated IPs are spoofable/table-fillable.
- **ProtocolHandler accept (chosen)**: acquire a `ConnectionPermit` guard at handler start,
  before stream/frame I/O, with global + per-normalized-IP + per-remote-NodeId caps; reject by
  closing with `APP_CLOSE_OVERLOADED`. Guard held through handler completion (including
  `close_grace`), released on drop; maps only hold active connections, bounded by global cap.
  Residual: QUIC handshake/flood protection before handler accept relies on iroh/noq bounds.

### 6. Streaming cancellation and unpaid-work budget

- Relying only on delta-channel closure is late for services that block before emitting and
  never notices raw client disconnects that keep the connection open.
- **Chosen**: race the service future against `connection.closed()`, (streaming) a writer
  failure `Notify`, and `timeout_at(request_timeout, ...)`, latching the outcome at the select.
  On client connection close drop the service future immediately, abort/await the writer, keep
  the abort reservation consumed, and count `inference_aborted_by_client_total`. On streaming
  writer failure before completion drop the service future, abort/await writer, close the
  connection, keep the reservation consumed and count `inference_write_failed_total`.
  Non-streaming inference gets the same connection-close/timeout race (abort budget covers
  both modes).
- Abort budget uses the same bounded token-bucket machinery with reserve/refund RAII:
  - **Order: concurrency permit → abort reservation → rate bucket.** If the concurrency
    limiter rejects, the request returns the existing overload error and consumes no rate or
    abort tokens. If abort budget is exhausted, the permit drops and no rate token is consumed.
    If the rate bucket rejects, the permit drops and the reservation drops unpaid=false →
    refunded; only the rate attempt is charged.
  - service runs; normal service result + successful terminal frame write → refund;
  - client connection close before service completion → keep consumed (unpaid), count
    `inference_aborted_by_client_total`;
  - stream chunk-writer failure/timeout before service completion → keep consumed (unpaid),
    count `inference_write_failed_total`;
  - `request_timeout` (latched at select) → keep consumed, increment
    `inference_timed_out_total`, return existing `GenerationFailed` timeout error;
  - terminal write/finish failure after service result (including after timeout) → keep
    consumed, count `inference_write_failed_total`; if the service had timed out,
    `inference_timed_out_total` was already incremented at the select latch.
  - Denial responses (mesh/self-revoked) happen before inference gates and consume no
    inference rate/abort tokens (mesh auth attempt still consumed its pre-auth buckets).
- Alternative fixed sliding-window abort counter rejected: token bucket reuses tested refill
  logic, bounds state, and naturally gives gradual recovery.

### 7. Directory, inference and mesh-auth concurrency

- One shared limiter would couple directory and inference head-of-line; **separate limiters**
  chosen: inference (global + per-IP + per-peer, keyed invitee/remote), directory (global +
  per-IP + per-peer, keyed remote for public, invitee for mesh post-auth), mesh-auth pre-gate
  (global + per-IP + per-peer, keyed remote endpoint), each with its own config caps. Adding a
  per-IP cap to every concurrency limiter prevents one IP rotating endpoint keys from
  monopolizing all global slots (for example filling all 16 mesh-auth slots from one IP and
  starving every other peer); unit tests exercise different-IP headroom and integration tests
  exercise rotating keys from one IP.
- Order for directory/inference gates: concurrency permit first, then token-bucket rate check
  (and abort reservation for inference). Concurrency overload, abort-budget rejection and rate
  rejection all consume no rate or abort tokens and preserve existing overload messages under
  saturation (a rate-rejected request drops its permit and refunds the abort reservation; only
  requests that pass the rate gate consume rate tokens).
- Mesh pre-auth gate is acquired at handler entry (before `accept_bi`/auth frame read) and
  released immediately after admission decision; this bounds concurrent unauthenticated
  mesh I/O + Ed25519 verification. Mesh directory then acquires the invitee-keyed directory
  gate for merge/fresh-manifest/packing work.
- Public directory gate runs after frame parse before `fresh_source_manifests`; only valid
  manifest/sync requests enter the gate.
- Malformed frames / wrong frame kinds keep returning `InvalidRequest`; connection caps and
  io timeouts bound them. Public malformed frames are not charged to class token buckets
  (documented residual; no worker/manifest work is performed).

### 8. Metrics surface

- **Chosen**: in-process atomics in `ServerMetrics`, public `ServerMetricsSnapshot` returned by
  `IrohNode::metrics()`; no HTTP endpoint/auth surface added in this milestone. Active gauges
  are read from the limiter states (`in_use`), counters are monotonic `AtomicU64` loads/stores
  with relaxed ordering (diagnostics only). Snapshot derives `Clone, Copy, Debug, Default,
  PartialEq, Eq, Serialize`.

## Detailed design

### Public config and API (`tensornet-iroh`)

New module `abuse` (public config + runtime) and `metrics` (snapshot), re-exported from
`lib.rs`. `IrohServerConfig` gains `pub abuse: AbuseConfig` (defaulted; validation is called by
`IrohServerConfig::validate` before binding).

```rust
pub struct TokenBucketConfig {
    pub burst: u32,
    pub refill_interval: Duration,
}
pub struct RateLimitConfig {
    pub ip: TokenBucketConfig,
    pub key: TokenBucketConfig,
}
pub struct AbuseConfig {
    pub max_connections: usize,             // default 64
    pub max_connections_per_ip: usize,      // default 16
    pub max_connections_per_key: usize,     // default 8
    pub max_in_flight_per_ip: usize,        // default 4 (inference limiter, alongside existing global/per-peer)
    pub max_directory_in_flight: usize,     // default 16
    pub max_directory_per_ip: usize,        // default 8
    pub max_directory_per_peer: usize,      // default 4
    pub max_mesh_auth_in_flight: usize,     // default 16
    pub max_mesh_auth_per_ip: usize,        // default 8
    pub max_mesh_auth_per_peer: usize,      // default 4
    pub max_tracked_rate_keys: usize,       // default 4096 (per limiter)
    pub directory_rate: RateLimitConfig,
    pub mesh_auth_rate: RateLimitConfig,
    pub inference_rate: RateLimitConfig,
    pub abort_budget: RateLimitConfig,
}
```

Per-IP concurrency caps keep one IP (even with rotating endpoint keys) from occupying all
global slots: inference 8 global / 4 per-IP / 2 per-peer (existing config fields plus
`max_in_flight_per_ip`), directory 16 / 8 / 4, mesh auth 16 / 8 / 4, connections 64 / 16 / 8.

Default token buckets (burst; refill interval → steady rate):

| Limiter | IP bucket | Key bucket |
|---|---|---|
| directory | 64; 125 ms (8/s) | 32; 250 ms (4/s) |
| mesh_auth | 32; 125 ms (8/s) | 16; 250 ms (4/s) |
| inference | 32; 250 ms (4/s) | 16; 500 ms (2/s) |
| abort_budget | 16; 5 s | 8; 10 s |

Validation (`IrohError::Config`): every usize limit ≥ 1 (including `max_in_flight_per_ip`,
`max_directory_per_ip`, `max_mesh_auth_per_ip`); every token bucket `burst >= 1` and
`refill_interval > 0`; existing timeout/in-flight validations unchanged (existing
`max_in_flight_requests`/`max_in_flight_per_peer` plus `abuse.max_in_flight_per_ip` configure
the inference limiter).

Public constants re-exported alongside defaults: `DEFAULT_MAX_CONNECTIONS`,
`DEFAULT_MAX_CONNECTIONS_PER_IP`, `DEFAULT_MAX_CONNECTIONS_PER_KEY`,
`DEFAULT_MAX_IN_FLIGHT_PER_IP`, `DEFAULT_MAX_DIRECTORY_IN_FLIGHT`,
`DEFAULT_MAX_DIRECTORY_PER_IP`, `DEFAULT_MAX_DIRECTORY_PER_PEER`,
`DEFAULT_MAX_MESH_AUTH_IN_FLIGHT`, `DEFAULT_MAX_MESH_AUTH_PER_IP`,
`DEFAULT_MAX_MESH_AUTH_PER_PEER`, `DEFAULT_MAX_TRACKED_RATE_KEYS`, `DEFAULT_DIRECTORY_RATE`,
`DEFAULT_MESH_AUTH_RATE`, `DEFAULT_INFERENCE_RATE`, `DEFAULT_ABORT_BUDGET`.

`IrohNode::metrics() -> ServerMetricsSnapshot` snapshots counters and active gauges. Snapshot
fields (all `u64`, monotonic unless noted):

- `connections_active` (gauge), `connections_accepted_total`,
  `connections_rejected_global_total`, `connections_rejected_per_ip_total`,
  `connections_rejected_per_key_total`.
- `directory_active` (gauge), `directory_started_total` (requests that passed concurrency + rate
  gates and entered response build), `directory_rate_limited_total` (including TableFull,
  excluding concurrency denials), `directory_overloaded_total` (directory limiter global/per-IP/
  per-peer denials).
- `mesh_auth_active` (gauge), `mesh_auth_attempts_total` (mesh handler connections past the
  connection cap), `mesh_auth_rate_limited_total` (including TableFull),
  `mesh_auth_overloaded_total` (mesh-auth limiter global/per-IP/per-peer denials),
  `mesh_auth_denied_total` (mesh admission/revocation denials, enumerated below).
- `inference_active` (gauge), `inference_started_total` (service permit + abort reservation +
  rate gate all passed; service may start), `inference_responses_total` (only started requests
  whose terminal frame was written+finished successfully, including timeout and service-error
  terminals; pre-start rejection/error terminals are never counted),
  `inference_rate_limited_total` (including TableFull), `inference_abort_budget_rejected_total`
  (including abort-budget TableFull), `inference_overloaded_total` (inference limiter
  global/per-IP/per-peer denials), `inference_aborted_by_client_total` (started request whose
  `connection.closed()` was observed before service completion; service future dropped, no
  terminal frame), `inference_timed_out_total` (started request whose `request_timeout` elapsed,
  latched at the select, regardless of terminal write success), `inference_write_failed_total`
  (started request whose stream chunk writer failed/timed out before service completion, or
  whose terminal frame write/finish failed; service future dropped on pre-completion writer
  failure).

`mesh_auth_denied_total` increments exactly once at these sites:
- inference handlers when `mesh_inference_admission` returns Err (own membership invalid or
  delegation admission denied);
- mesh directory admission phase when own membership is invalid or delegation admission is
  denied (`HandlerFailed`), not for mesh-id mismatch (`InvalidRequest`) or internal clock /
  mesh-config errors;
- mesh directory post-merge revocation denials returned after `merge_view`: caller revoked
  (`MESH_ADMISSION_DENIED`) and own membership invalid/own revoked (`MESH_MEMBERSHIP_INVALID`);
  internal own-member-unavailable errors are not admission denials.
If a post-auth directory gate rejects before `merge_view`, the request is Overloaded and
`mesh_auth_denied_total` is not incremented (documented precedence).

Metrics accounting (at quiescence, once all started requests finish): `inference_active == 0`
and `inference_started_total == inference_responses_total + inference_aborted_by_client_total +
inference_write_failed_total`; `inference_timed_out_total` is an orthogonal subset that can
overlap responses (timeout terminal written) or write-failed (timeout terminal not written).
Pre-start rejections (denial, rate, abort budget, overload) are outside this partition. Active
gauges reflect limiter `in_use()` from permit acquisition until permit drop.

### Abuse primitives (`crates/tensornet-iroh/src/abuse.rs`)

- `normalize_ip(IpAddr) -> IpAddr` (v4-mapped → v4; IPv6 lower 64 bits zeroed).
- `BucketStore` with `BTreeMap<BucketKey, BucketEntry>`, `RateLimitConfig`, `max_keys`;
  exact refill/refund/prune algorithm pinned in Alternatives §4; methods
  `refill(key, cfg, now)` (full bucket resets `updated = now`), `try_take_all(keys, now) ->
  Result<(), RateDenial{Ip, Key, TableFull}>` (all-or-nothing, requested keys excluded from
  pruning, no debit/insertion on denial), `refund(key, now)` (refill first, no-op if absent,
  cap/reset updated on full), `prune_full(now, exclude_requested)`, `len()`.
- `RateLimiter::try_acquire(ip: Option<IpAddr>, key: NodeId, now: Instant)`;
  `new(RateLimitConfig, max_keys) -> Result<Self, IrohError>` defensive validation.
- `AbortBudget::try_reserve(self: &Arc<Self>, ip, key, now) -> Result<AbortReservation, RateDenial>`;
  `AbortReservation::mark_unpaid(&mut self)`; `Drop` calls refund at `Instant::now()` unless
  `unpaid`; refund never inserts an absent key, so a reservation whose bucket was pruned cannot
  grow the table past `max_tracked_rate_keys`. `keys` stored per reservation (max 2).
- `ConnectionLimiter::try_acquire(self: &Arc<Self>, ip: Option<IpAddr>, key: NodeId) ->
  Result<ConnectionPermit, ConnectionDenial{Global, PerIp, PerKey}>`; thresholds checked in
  that order; maps remove zero entries on permit drop; `in_use()`; no unbounded maps
  (`per_ip`/`per_key` sizes ≤ active total ≤ global cap).
- Existing `Limiter` is extended to enforce global + per-IP + per-peer caps:
  `new(max_global, max_per_peer, max_per_ip) -> Result<Self, IrohError>`;
  `try_acquire(&Arc<Self>, peer: NodeId, ip: Option<IpAddr>) -> Option<Permit>` checking
  global, then per-IP (if present), then per-peer; `Permit` stores peer + optional normalized
  IP and releases both maps on drop (removing zero entries); `in_use()` returns total active.
  `is_empty_tracking()` under `#[cfg(test)]` (or equivalent assertions) verifies map cleanup.
  Server error messages for inference overload stay unchanged (`"too many in-flight requests"`).

### Server integration (`crates/tensornet-iroh/src/server.rs`)

`NodeState` owns an `AbuseState { connections, inference_limiter, directory_limiter,
mesh_auth_limiter, directory_rate, mesh_auth_rate, inference_rate, abort_budget, metrics }`
(all `Arc` where permits/reservations capture them), built once from `config` before bind.
`IrohNode` keeps an `Arc<NodeState>` to expose `metrics()`. App close codes:
`APP_CLOSE_PROTOCOL_ERROR = 1`, `APP_CLOSE_IO_TIMEOUT = 2`, `APP_CLOSE_OVERLOADED = 3`,
`APP_CLOSE_RATE_LIMITED = 4`.

Common handler sequence:

1. `admit_connection`: capture remote NodeId + `connection_ip` (selected IP path preferred,
   else first IP path, normalized); `ConnectionLimiter::try_acquire`; on denial increment the
   matching rejected counter, close with `APP_CLOSE_OVERLOADED`, return. Hold
   `ConnectionPermit` until handler end (intentionally including `finish_connection` /
   `close_grace`, because the QUIC connection is still open).
2. Mesh handlers only: `begin_mesh_auth` increments `mesh_auth_attempts_total`; acquires
   `mesh_auth_limiter` (global + per-IP + per-remote endpoint) **then** checks `mesh_auth_rate`
   (IP + remote endpoint):
   - limiter denial → `mesh_auth_overloaded_total++`, close `APP_CLOSE_OVERLOADED`, return;
   - rate denial → drop permit, `mesh_auth_rate_limited_total++`, close
     `APP_CLOSE_RATE_LIMITED`, return;
   - success → hold `mesh_auth` permit across `accept_bi`/frame read/admission; drop it
     explicitly immediately after the admission decision (or on any earlier error return)
     and before any directory/inference gate.
   Concurrency-first means overload rejections consume no mesh-auth rate token; rate rejections consume none either (only admitted mesh-auth connections consume one).
3. Read frames with existing `io_timeout` and frame caps.
4. Mesh admission (unchanged checks/messages); increment `mesh_auth_denied_total` exactly at the
   enumerated sites.
5. Directory gates (`begin_directory(ip, key) -> Result<Permit, &'static str>`):
   - **concurrency first**: `directory_limiter.try_acquire(key, ip)` (global/per-IP/per-peer) →
     denial increments `directory_overloaded_total`, returns `"too many in-flight directory
     requests"` (no rate token consumed);
   - **then rate**: `directory_rate.try_acquire(ip, key, now)` → denial drops permit,
     increments `directory_rate_limited_total`, returns `"directory rate limit exceeded"`;
   - success increments `directory_started_total`, returns permit held across response build.
   Public v1/v2 apply this after parsing a valid manifest/sync request, before
   `fresh_source_manifests`. Mesh directory splits `mesh_directory_admission` (own membership,
   mesh id, delegation → invitee) from `mesh_directory_response_after_admission`; drops the
   `mesh_auth` permit after admission, then runs `begin_directory(client_ip, invitee)` and
   holds the directory permit only across merge/fresh-manifest/packing. Callers map gate errors
   to `DirectoryMessage*::Error(RemoteErrorCode::Overloaded, message)` or
   `MeshDirectoryMessage::Error(...)`.
   All directory permits are dropped explicitly immediately after the response value is built,
   before `write_*_frame` and before `finish_connection`.
6. Inference (public or admitted mesh), for a `WireBody::Request` after existing mesh/service
   denial checks: `begin_inference(ip, key) -> Result<(Permit, AbortReservation), &'static str>`:
   - **concurrency first**: `inference_limiter.try_acquire(key, ip)` (existing global/per-peer
     plus new per-IP, keyed invitee for mesh) → denial increments `inference_overloaded_total`,
     returns `"too many in-flight requests"`; consumes no rate/abort tokens;
   - **then abort budget**: `abort_budget.try_reserve(ip, key, now)` → denial drops permit,
     increments `inference_abort_budget_rejected_total`, returns `"inference abort budget
     exhausted"`; consumes no rate token;
   - **then rate**: `inference_rate.try_acquire(ip, key, now)` → denial drops reservation
     (refund) and permit, increments `inference_rate_limited_total`, returns `"inference rate
     limit exceeded"`;
   - success increments `inference_started_total` and returns permit + reservation.
   The permit and reservation are held through service execution and the terminal write, then
   dropped/refunded explicitly immediately after the `write_terminal` result and **before**
   `finish_connection` (`close_grace`).
   - All terminal responses use `write_terminal` (io_timeout write + finish; existing
     close-on-failure).
   - Non-streaming runner selects (biased) `connection.closed()` → `ClientClosed`,
     `timeout_at(request_timeout, service.infer)` → `Ok(r)` = `ServiceDone(r)`, `Err` =
     `TimedOut`, latching the outcome at the select.
   - Streaming runner selects (biased) `connection.closed()` → `ClientClosed`,
     `writer_failed.notified()` → `WriterFailed`, `timeout_at(deadline, &mut service_fut)` →
     `Ok(r)` = `ServiceDone(r)`, `Err` = `TimedOut`, latching the outcome at the select (timeout
     is never recomputed after writer drain).

Outcome routing for a started request (exact final classification):

| Outcome | Abort reservation | Service future / writer | Terminal frame | Metrics |
|---|---|---|---|---|
| `ClientClosed` (before service completion) | keep consumed (`mark_unpaid`) | drop service future; abort+await writer if streaming | none | `inference_aborted_by_client_total++` |
| `WriterFailed` (stream chunk write failed/timeout before completion) | keep consumed | drop service future; abort+await writer; close `APP_CLOSE_PROTOCOL_ERROR` `"stream write failed"` | none | `inference_write_failed_total++` |
| `TimedOut` | keep consumed at latch | drop service future; if streaming await writer | `GenerationFailed` `"inference request timed out"` | `inference_timed_out_total++`; then terminal success → `inference_responses_total++`, terminal failure → `inference_write_failed_total++` |
| `ServiceDone` | refunded after successful terminal write; kept consumed if terminal write/finish fails | drop service future; if streaming await writer | response or service error frame | success → `inference_responses_total++`; writer `None` or terminal failure → `inference_write_failed_total++` |

In every branch: drop inference permit and abort reservation immediately after the terminal
write/finish result (or immediately on abort branches) and before `finish_connection`; only
`finish_connection` on terminal success. `write_terminal` failure closes with
`APP_CLOSE_PROTOCOL_ERROR`; `ClientClosed` returns without local close.

Streaming writer/service race details:

- Writer task selects `connection.closed()` vs `delta_rx.recv()`, writes chunks with
  `io_timeout`; on write failure/timeout it calls `Notify::notify_one()` before returning
  `None`. Normal completion (delta channel closed after service future is dropped/completed)
  returns `Some(send)` without notifying. A normal writer exit therefore never wakes the
  failure branch.
- Main task boxes/pins the service future, selects (biased order: connection closed, writer
  failure notification, timeout_at). `timeout_at` branch maps `Ok(r)` to `ServiceDone(r)` and
  `Err(_)` to `TimedOut` (latched immediately; timeout counters/mark_unpaid applied before any
  writer await or terminal I/O).
- On `ClientClosed`/`WriterFailed`, drop the service future so its `delta_tx` is released, then
  `writer.abort(); let _ = writer.await;` to avoid a detached writer task.
- On `TimedOut`/`ServiceDone`, drop the service future (releasing `delta_tx`), then await the
  writer for `Some(send)` (a failed/aborted writer counts as terminal/output write failure),
  build the terminal frame preserving existing error messages, call `write_terminal`, route
  metrics as in the table, drop permit + reservation, and only then `finish_connection`.

### Compatibility and behavior preservation

- ALPNs, wire v2 frames, mesh auth/directory frames, `RemoteErrorCode` variants and all
  message formats for existing success/post-admission-denial/overload paths are unchanged.
  Only overload messages for the new directory/rate/abort controls are new strings under
  existing `RemoteErrorCode::Overloaded`. Connection-cap and pre-auth mesh-gate rejections close
  the QUIC connection with app close codes; peers see an ordinary transport closure (not an
  `Overloaded` wire error).
- Existing `max_in_flight_requests`/`max_in_flight_per_peer` still govern inference concurrency
  (plus new per-IP cap) and produce the exact existing `"too many in-flight requests"` error.
  Concurrency overload is checked before rate/abort gates, so sustained overload retries keep
  returning the existing overload error without draining rate/abort budgets.
- `IrohServerConfig` struct literals need the new `abuse` field; all workspace tests/CLI use
  `Default` or are updated. CLI defaults automatically enable all controls (no new flags in
  M4-E-1).
- Post-admission mesh inference denials and service self-revocation denials are generated before
  inference gates, so revoked/expired/tampered mesh admission or revoked-node/own-membership
  denials still yield the exact existing denial errors when the request reaches admission.
  Exceptions documented honestly: (a) pre-auth mesh rate/concurrency exhaustion closes the
  connection before reading/verifying auth, so no structured denial is produced; (b) mesh
  directory caller/own revocation discovered from offered records in `merge_view` is evaluated
  after the post-auth directory gate, so under directory rate/concurrency exhaustion the request
  receives `Overloaded` instead of the denial error and `mesh_auth_denied_total` is not
  incremented.
- Directory/inference permits and abort reservations are released before `finish_connection`,
  so a client that delays closing its QUIC connection does not hold request concurrency slots,
  active gauges, or abort tokens through `close_grace`; only the connection permit remains held
  while the connection is open.

## Tests and verification plan

Unit tests (`abuse.rs`, `metrics.rs`/server, `endpoint.rs`):

- IP normalization (v4, v4-mapped, v6 /64).
- Token bucket burst/refill/cap semantics with explicit `Instant`s:
  - idle-full no banking (burst 1 interval 1 s: create t=0, consume t=0.9 s, t=1.0 s denied,
    t=1.9 s succeeds);
  - partial remainder preserved across debits (burst 2 interval 1 s: debits at 0.5 s and 1.0 s,
    next token succeeds at 1.5 s); cap discards excess and resets clock;
  - zero-token rejection; atomic multi-key no-debit on denial (IP available + key zero leaves
    IP token intact; IP zero + key available leaves key intact);
  - per-key/per-IP isolation; bounded table: prune full buckets excluding requested keys;
    candidate requested key that is full is debited correctly; two missing keys with one free
    slot → `TableFull` with no insert/debit; table full of debt → `TableFull` fail closed and
    recovery after refill; refund after bucket pruned does not insert/re-grow table;
  - validation errors; `max_tracked_rate_keys = 0` rejected.
- ConnectionLimiter global/per-IP/per-key limits, denial priority, RAII release and empty-map
  cleanup, `in_use` gauge.
- `Limiter` (concurrency) global/per-IP/per-peer limits, different-IP headroom (one IP at
  per-IP cap still allows another IP while global has room), RAII cleanup, `in_use`; existing
  tests updated with `ip` argument and preserved.
- AbortBudget reserve/refund on normal drop, mark_unpaid keeps token consumed, IP and key
  buckets both consumed, refund-to-full resets timer, refill recovery, table-full fail closed,
  refund-after-prune no re-insert.
- Config validation for every new zero/invalid field (including per-IP concurrency caps);
  defaults valid; `ServerMetricsSnapshot` serialization sanity.
- Existing limiter/server tests preserved.

Integration tests (new `crates/tensornet-iroh/tests/abuse.rs` for public controls; mesh
additions in `tests/mesh.rs`; all offline loopback, generous CI-safe timeouts):

1. Connection cap: configure `max_connections = 1`; hold one request in a blocking service;
   second request fails to connect/gets closed; `connections_rejected_global_total` increments;
   release first; wait/poll until `connections_active == 0` (the connection permit is held
   through `close_grace` after the client closes); then a new request succeeds. Also verify
   `connections_accepted_total` and active gauge return to 0.
2. Per-key/per-IP connection caps + RAII cleanup (unit + integration where deterministic;
   loopback per-IP e2e runs when 127.0.0.2 binding is available, skipped gracefully on macOS
   without lo0 alias, exercised on Linux CI).
3. Public directory rate limit: burst 1 refill long; first succeeds, second returns Overloaded
   `"directory rate limit exceeded"`, metrics increments; retry after short refill succeeds.
4. Directory concurrency: configure `max_directory_in_flight = 1` (or per-peer 1) with
   blocking `ManifestSource`; second returns Overloaded `"too many in-flight directory
   requests"`; release then success; active gauge 0. Also configure rate burst small and verify
   repeated overloaded directory attempts do not drain the directory rate bucket (concurrency
   first).
5. Public inference rate: (a) per-key burst 1 on same IP: first succeeds, second returns
   Overloaded `"inference rate limit exceeded"`, metrics increments; (b) per-IP burst 1 with
   high key burst, two client endpoints bound to 127.0.0.1 and 127.0.0.2 when loopback alias is
   available (probe UDP bind first; skip per-IP e2e assertions if `EADDRNOTAVAIL`): second
   request from IP A denied while IP B succeeds; unit tests cover the IP axis on all platforms
   and Linux CI exercises the end-to-end path. (c) overloaded requests do not drain rate/abort
   budget: hold concurrency slot, issue repeated overloaded requests, release, next request
   succeeds with the remaining rate token.
6. Mesh auth pre-gate:
   - rate: configure rate burst 1; first valid mesh request succeeds, next mesh connection is
     rejected before auth/read (`mesh_auth_rate_limited_total`, `mesh_auth_attempts_total`
     increases); refill retry succeeds.
   - concurrency + per-IP: configure `max_mesh_auth_in_flight = 2`, per-IP 1, per-peer 1,
     mesh_auth rate buckets high; one raw connection from 127.0.0.1 holds the single per-IP
     auth permit without sending auth; second raw connection using a different endpoint key
     from the same IP is rejected (`mesh_auth_overloaded_total`, `mesh_auth_per_ip`/limiter
     denial) even though global has room; closing first lets next request succeed. Unit test
     proves another IP still has the other global slot.
7. Mesh inference per-invitee bucket: invitee with two distinct delegate endpoint keys shares
   one key bucket (burst 1) → second delegate gets Overloaded rate-limit error while a
   different invitee succeeds; mesh directory rate/concurrency smoke; `mesh_auth_denied_total`
   increments for invalid delegation (existing denial path) and for offered caller/own
   revocation denial once. Mesh directory post-auth gate rejection precedence over offered
   revocation is documented/checked.
8. Streaming cancellation promptness + permit release: custom service blocks without emitting
   (or loops ignoring deltas) and holds a `Notify` drop guard; client stream task dropped;
   assert service future is dropped promptly (well under `request_timeout`), active inference
   gauge returns 0, abort budget consumed, `inference_aborted_by_client_total` increments,
   server remains healthy. Update existing `SlowCancelService` test to observe drop-based
   cancellation with a drop-notify guard (stronger than channel-closure notification).
9. Abort budget: configure key burst 1/refill long, IP burst high; first stream aborted consumes
   token; second request rejected Overloaded `"inference abort budget exhausted"`; with burst 2,
   completed requests succeed repeatedly (tokens refunded) before/after an abort; after short
   refill interval retry succeeds. Non-streaming client disconnect also cancels and consumes
   budget. Service error terminal success refunds budget (`FailingService`, burst 1, next
   request succeeds) and increments responses.
10. Timeout consumes abort budget: configure short `request_timeout` + burst 1; slow service
    times out (existing `GenerationFailed` error, `inference_timed_out_total`), next request
    rejected by abort budget; server still healthy after refill.
11. Failure-path accounting with raw clients:
    - streaming chunk-writer failure (`recv.stop(0)` while service streams deltas): service
      future dropped promptly, `inference_write_failed_total++`,
      `inference_aborted_by_client_total` unchanged, abort budget consumed, no terminal frame;
    - terminal write failure after service completion (`recv.stop(0)` on non-stream request):
      `inference_write_failed_total++`, `inference_responses_total` unchanged, abort budget
      consumed;
    - timeout + terminal write failure (slow service + `recv.stop(0)` + short timeout):
      `inference_timed_out_total++` AND `inference_write_failed_total++`,
      `inference_responses_total` unchanged, abort budget consumed;
    - service-error terminal success: `inference_responses_total++`, abort budget refunded.
12. Permit/abort lifetime before `close_grace`: raw client reads a successful response but
    keeps its connection open (configure `close_grace` long, e.g. 2 s); poll `inference_active`
    / `directory_active` == 0 and `inference_responses_total++`; a second request from another
    connection succeeds immediately (proving abort token refunded and class permit released
    without waiting for `close_grace`); only `connections_active` stays until the raw client
    closes.
13. Metrics accounting test: sequences of successful, rate-limited, overloaded, denied,
    aborted, timed-out, write-failed requests produce expected snapshot counters/gauges and
    quiescent partition equality; JSON serialization sanity in unit test.
14. Load-style boundedness test: many concurrent requests/connections exceed caps; all rejected
    responses are structured/closed as designed, active gauges return to zero, server remains
    healthy for a final request (no leaked permits/tasks).

Existing tests: update `offline_server_config`/real_llama config literals with `abuse:
AbuseConfig::default()`; full workspace suite must stay at least 315 passed + 7 ignored (new
tests added, ignored real tests unchanged). Env-gated real tests (llama + iroh `real_llama`
public/mesh) run with the same env commands; public and private-mesh CLI four-node smokes run
again; no leftover processes. Gates: `cargo fmt --all -- --check`, `cargo clippy --workspace
--all-targets -- -D warnings`, `cargo test --workspace --locked`,
`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; every commit reviewed by a
fresh subagent; push and monitor GitHub Actions until green.

## Residual risks and claims (to be documented in threat-model/architecture/README)

- Controls are enforced at the iroh protocol handler after the QUIC/TLS handshake and
  authenticated NodeId; handshake floods before the protocol handler are bounded by iroh/noq,
  not by these per-IP buckets (pre-handshake IPs are unvalidated/spoofable), and connection
  caps apply only after handshake/admission to a protocol handler.
- Relay-only connections do not expose peer IPs: only per-key buckets/limits apply; direct
  connections use both axes. IPv6 is bucketed by /64; NATed clients share an IP bucket.
- Rate-bucket tables are bounded and fail closed when full of active debt (`TableFull` counted
  as a rate-limit/abort-budget rejection depending on limiter); distributed Sybil sources with
  many real IPs/keys can crowd the table or spread load. Per-IP concurrency caps prevent one IP
  (even rotating endpoint keys) from monopolizing global slots in normal operation, but
  distributed sources with many IPs can still fill global caps; Sybil resistance remains M6.
- Pre-start rejection semantics: concurrency overload, abort-budget rejection and rate
  rejection consume no rate or abort tokens (only requests/connections that pass the rate gate
  consume rate tokens); directory/inference rejections never consume abort budget. Inference aborted by client,
  timeout, stream chunk-writer failure and terminal write failure keep abort tokens consumed;
  service-side handler errors that return a terminal response refund. Abort budget is coarse
  and keyed by IP + remote/invitee.
- Connection cap per key is the authenticated remote endpoint id (pre-auth); mesh invitee
  grouping applies to post-auth rate/abort/concurrency gates, not connection admission; global,
  per-IP and per-key connection caps plus per-IP mesh pre-auth concurrency/rate bound delegate
  fan-out.
- Public malformed frames/wrong frame kinds are not charged to class token buckets (bounded
  by connection caps, per-connection io timeouts and trivial parsing; no manifest/engine work).
- Mesh pre-auth exhaustion closes the connection before auth verification (no structured denial
  error). Mesh directory revocation denials discovered from offered records in `merge_view` run
  after the post-auth directory gate; under directory overload/rate exhaustion they become
  `Overloaded` and do not increment `mesh_auth_denied_total`.
- There is no partial billing/settlement. Dropping `service.infer_stream` on disconnect/writer
  failure immediately drops the local worker/engine future, supervisor guard and llama-server
  HTTP response stream/socket (cancelling the local wait), but does not guarantee
  `llama-server` stops backend compute immediately: llama.cpp may keep processing (notably
  pre-first-token prompt processing) until it next observes the closed socket, and the dropped
  engine future no longer runs its internal request timer. The abort budget bounds repeated
  client attempts, not that backend tail; hard engine cancellation needs a separate engine-level
  mechanism.
- No per-request metrics latency histograms, persistence, or external metrics endpoint; snapshot
  is process-local diagnostics. No pooling yet (M4-E-2). The HTTP gateway is not rate-limited
  by these transport controls.

## Builder-check resolutions

Reviewed by a fresh subagent before implementation. Findings and resolutions folded into this
spec:

- **High 1 (pre-start rejections debit rate bucket / overload message drift)**: reordered gates
  to concurrency → abort budget → rate for inference and concurrency → rate for directory/mesh
  auth; overload and abort-budget rejection consume no rate/abort tokens; added explicit
  regression/unit tests and documented exact pre-start token semantics.
- **High 2 (single IP monopolizing global mesh-auth/directory slots via rotating keys)**: added
  per-IP caps to all concurrency limiters (`max_in_flight_per_ip`, `max_directory_per_ip`,
  `max_mesh_auth_per_ip`), generalized `Limiter` to global+per-IP+per-peer, defaults sized with
  headroom (inference 8/4/2, directory 16/8/4, mesh auth 16/8/4), unit test for different-IP
  headroom and integration test for rotating keys from one IP.
- **Medium 3 (streaming outcome/metrics ambiguity)**: defined explicit latched outcome enum
  (`ClientClosed`/`WriterFailed`/`ServiceDone`/`TimedOut`), exact metric routing table,
  `inference_responses_total` only for started requests, timeout latched before writer drain,
  timeout+write-failure counted in both orthogonal fields, terminal writer failure tests via
  `recv.stop(0)`, and quiescent partition invariant.
- **Medium 4 (permits/reservations living through `close_grace`)**: explicit drop/refund points
  after `write_terminal` result and before `finish_connection` for class permits and abort
  reservations; only connection permit held through grace; integration test with a raw client
  that doesn't close after reading a response.
- **Medium 5 (token-bucket edge semantics)**: pinned exact refill algorithm (idle-full resets
  clock, cap resets clock, partial remainder preserved), refund-refill/no-insert-after-prune,
  prune excluding requested keys, atomic two-missing/one-slot TableFull, and added explicit
  deterministic tests for idle banking, requested-key pruning, multi-missing TableFull and
  refund-after-prune.
- **Medium 6 (denial precedence/compat/metric sites)**: narrowed compatibility claims
  (pre-auth close is transport closure, not structured denial; mesh-directory offered-revocation
  denials occur after post-auth gate), enumerated every `mesh_auth_denied_total` increment site,
  and added tests for denied metric counts/precedence.
- **Low 7 (test-plan gaps)**: fixed config values for directory/mesh-auth concurrency tests,
  polling for connection-active release, runtime loopback-alias probe with graceful macOS skip
  and Linux CI coverage, and added failure-path/timeout-write tests.
- **Low 8 (llama cancellation overstatement)**: corrected research/residual wording to local
  future/HTTP stream cancellation only; backend llama.cpp compute may continue until it observes
  the closed socket; abort budget does not bound that backend tail.
- **Follow-up (debit resetting refill clock)**: removed `updated = now` from debit; refill resets
  the clock only when the bucket was full or capped, preserving partial refill progress across
  successive debits; added explicit burst-2/debits-at-0.5s-and-1.0s/next-at-1.5s unit test.

## Delivered record

- Delivered: 2026-12-26. Feature commit `b82a7dd` (primitives/config/metrics + server
  enforcement/cancellation/abort budget/metrics API + integration tests, combined because
  standalone primitives would trip `-D warnings` dead-code gates; no new external crates —
  existing workspace `serde_json` was added as a dev-dependency for snapshot serialization);
  docs commit contains this spec/plan + README/architecture/protocol/threat-model/roadmap.
- Reviews: builder-check of this spec found 2 High / 3 Medium / 2 Low + 1 residual-wording
  issue, all resolved in the spec (concurrency-first gate order; per-IP caps on all
  concurrency limiters; explicit latched outcome/metric routing; permit/reservation drop before
  `close_grace`; exact token-bucket refill/refund/prune/debit semantics incl. debit not
  resetting partial progress; narrowed precedence/metric claims; CI-safe tests; honest
  llama.cpp backend-tail residual). Feature diff review found no High; 2 Medium (150 ms
  deny-window tests -> split deny/recovery with 60 s/300 ms safe phases; missing
  timeout-terminal-success non-stream+stream test with metrics/budget assertions) and 2 Low
  (frame-kind checked before mesh admission + wrong-frame regression; held-blocking
  timeouts/stop margins hardened for loaded CI), all fixed and re-reviewed as "No findings".
- Gates at delivery: `cargo fmt --all -- --check` clean; `cargo clippy --workspace
  --all-targets -- -D warnings` clean; `cargo test --workspace --locked` **358 passed + 7
  ignored**; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` clean; env-gated real
  tests 5/5 llama + 2/2 iroh `real_llama` (public + mesh) passed; public two-process CLI smoke
  (B -> A verified Paris answer, cost 240, clean exit 0, no leftover llama-server) and
  private-mesh four-node CLI smoke (A real SmolLM2 mesh node, B mock gateway verified Paris
  answer over mesh, C seeded authority revocation -> C models only `mock-tiny` and chat HTTP
  404 `model_not_found`, B view dropped A, A gateway HTTP 502 `transport_error` fail-closed,
  public P only `mock-tiny`, clean exit 0, no leftover llama-server) passed with default abuse
  controls. Feature commit CI run `51862169821` was green (1m45s); docs commit CI monitored
  after push.
