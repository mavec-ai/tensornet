# M4-E-2: Connection pooling/multiplexing, benchmarks, streaming options and backpressure

Status: delivered (M4-E-2)
Date: 2026-12-26
Milestone: M4-E-2 (second increment of M4-E)
Follows: M4-E-1 abuse controls, cancellation and metrics (delivered, commits through `c191901`)

## Intent and why

M4-E-1 hardened the one-RPC-per-connection transport. Every directory query, non-streaming
inference request and streaming inference request still opens a fresh QUIC connection (TLS
handshake + path setup) and closes it after one RPC; forfeits stream multiplexing, warm-up and
head-of-line isolation; pays a connection-admission slot per request; leaves operators
without a peer-ticket benchmark/tuning tool; and silently ignores OpenAI `stream_options`/`n`.

M4-E-2 adds multiplexed persistent connections (server + bounded client pool) with
mixed-version fallback, bounded idle/stream/pool resource controls, per-stream cancellation
semantics, a verifiable network benchmark CLI (`tensornet bench-net`), server/client metrics
for multiplexing/pooling, and explicit gateway handling of `stream_options`/`n`.

## Research findings (current code and iroh 1.7 APIs)

- Current server handlers accept exactly one bidirectional stream, write one terminal
  response/error, call `finish_connection` (wait `close_grace` then close) and return.
  `ProtocolHandler::accept` runs once per connection; a handler may call
  `connection.accept_bi()` repeatedly and spawn/await per-stream work.
- `SendStream::stopped()` returns an owned `Stopped` future that resolves on peer
  `STOP_SENDING`; `RecvStream::drop` sends `STOP_SENDING(0)`; `Connection::close_reason()`
  reports closure. `SendStream::drop` calls `finish()` (graceful), not `reset()`; failed
  streams must call `reset()` explicitly to reclaim QUIC stream credit/buffered data.
- `iroh::endpoint::QuicTransportConfig::builder()` controls `max_concurrent_bidi_streams` and
  `max_concurrent_uni_streams` (quinn/noq defaults 100 each) while preserving iroh
  keepalive/path defaults (5 s heartbeat, 15 s path idle). `Endpoint::builder(..)
  .transport_config(cfg)` applies it at bind. Our protocols use only client-initiated
  bidirectional streams.
- Reusing legacy ALPNs for pooling is unsafe: M4-B/C/D/E-1 servers accept one stream, write one
  response, wait `close_grace` (default 2 s) and close; a pooled client opening a second
  stream would wait until `infer_timeout`. Frozen wire frames have no capability flag, and an
  unsolicited banner would break old clients. New mux ALPNs provide capability negotiation
  with zero wire changes.
- Current client `connect_peer` opens one connection per RPC and closes it after every outcome;
  `infer_timeout`/`manifest_timeout` cover `open_bi`+exchange after connect. M4-E-1 server
  abuse controls are per stream/request (concurrency/token buckets/abort budgets keyed by
  remote endpoint/invitee), connection caps per connection; legacy raw tests rely on the
  existing M4-E-1 single-stream server behavior.
- `tensornet-cli` has `bench` (local engine tok/s), `decode_peer_ticket`, P2P config helpers.
  `tensornet-crypto` exposes `messages_digest`, `digest`, `verify_receipt`;
  `tensornet-trust::verify_chain` verifies signatures/request id/chunk/layer coverage.
- Default server abuse caps conflict with naive benchmark defaults: inference rate burst 16
  (refill 1/500 ms) per key, `max_in_flight_per_peer = 2`; 21 rapid requests / concurrency >2
  hit Overloaded. Bench must retry rate/in-flight overloads with backoff or fail against
  default `serve`; retries/rejections are reported.

## Goals

1. **Server multiplexing with explicit ALPN capability negotiation; legacy preserved**:
   - keep all legacy ALPNs and their **exact M4-E-1 handler behavior** (single stream,
     `io_timeout` accept, mesh pre-auth gate before `accept_bi`, read errors close connection
     with existing codes, write failure closes connection, `finish_connection` `close_grace`).
     This preserves old clients and existing raw/legacy regression tests;
   - add mux ALPNs (same wire frames; ALPN is the capability):
     `ALPN_DIRECTORY_MUX = b"tensornet.directory.v2.mux"`,
     `ALPN_INFERENCE_MUX = b"tensornet.infer.v2.mux"`,
     `ALPN_INFERENCE_STREAM_MUX = b"tensornet.infer.stream.v1.mux"`,
     `ALPN_DIRECTORY_MESH_MUX = b"tensornet.directory.mesh.v1.mux"`,
     `ALPN_INFERENCE_MESH_MUX = b"tensornet.infer.mesh.v1.mux"`,
     `ALPN_INFERENCE_STREAM_MESH_MUX = b"tensornet.infer.stream.mesh.v1.mux"`;
   - public servers advertise legacy + mux public ALPNs; mesh servers legacy + mux mesh ALPNs
     (isolation preserved; v1 directory is legacy only);
   - mux handlers loop accepting sequential/concurrent bi streams on one connection; per
     stream spawn a task; tasks bounded by `max_concurrent_streams`; idle timer
     `connection_idle_timeout` applies only when no stream tasks are active; idle close uses
     `connection.close(0, b"idle")` immediately (no meaningless post-local-close grace wait).
2. **Bounded server mux resource controls and metrics** (`IrohServerConfig`):
   - `max_concurrent_streams: usize` default `DEFAULT_MAX_CONCURRENT_STREAMS = 16`
     (validated `1..=1024`); applied as server QUIC `max_concurrent_bidi_streams` (client
     `open_bi` blocks via flow control at the cap) and as a `JoinSet` task cap (defense in
     depth); server transport config disables remote-initiated unidirectional streams
     (`max_concurrent_uni_streams(0)`);
   - `connection_idle_timeout: Duration` default `DEFAULT_CONNECTION_IDLE_TIMEOUT = 30 s`
     (validated positive); mux only; legacy `io_timeout`/`close_grace` unchanged;
   - `ServerMetricsSnapshot` adds `streams_active` (gauge), `streams_accepted_total` (every
     accepted stream, legacy+mux), `connections_idle_closed_total` (server-initiated mux idle
     closes only). `mesh_auth_attempts_total` counts mesh auth attempts: legacy per connection
     (pre-stream), mux per stream. Existing inference partition/abuse counters remain
     per started stream;
   - **inference accounting guard**: every started inference owns an `InferenceAccounting`
     guard holding the `AbortReservation`. Explicit settle methods (`settle_client_aborted`,
     `settle_writer_failed`, `settle_response`, `settle_write_failed`, `mark_timeout`) apply
     metrics/budget exactly once; `Drop` of an unsettled guard marks the reservation unpaid
     and classifies `aborted_by_client` (or `write_failed` if timeout was already latched),
     so task abort/panic can never refund abort budget or break the quiescent partition;
   - **graceful connection-loop drain**: on non-idle loop exit (peer close, protocol close,
     panic close), wait up to a bounded drain grace (`close_grace`) for `JoinSet` tasks to
     finish their `connection.closed()` branches, then `shutdown()` stragglers (guard
     accounting still applies); writer tasks use an `AbortOnDrop` guard so no writer is
     detached;
   - error handling in loop: `accept_bi()` `Err` breaks; every `join_next/join_result` site
     inspects `JoinError` (panic → close `APP_CLOSE_INTERNAL = 5`, `"internal error"`, break);
     cap-wait loop guards `join_next() == None` by breaking; idle closes on empty tasks only.
3. **Mux stream failure scope and per-stream mesh pre-auth gate**:
   - malformed/truncated/reset/read-timeout auth or request frames on mux terminate **only
     that stream** (no terminal frame, recv dropped/stopped; connection stays reusable) so a
     client timeout while writing a request or a bad stream cannot kill sibling streams;
     legacy handlers retain close-connection behavior;
   - mux mesh pre-auth gate (`mux_mesh_auth_gate`) runs per stream before reading auth; on
     concurrency/rate denial it writes one structured terminal `Overloaded` error for that
     stream (`"too many in-flight mesh auth requests"` / `"mesh auth rate limit exceeded"`;
     `MeshDirectoryMessage::Error` for directory-mesh, `WireBody::Error` with
     `request_id: None` for inference/stream), increments the existing metrics, stops/drops
     recv without reading auth/request, and **does not close the pooled connection or abort
     siblings**; legacy handler keeps pre-stream gate + connection close codes 3/4;
   - application-level terminal results (denials, overload/rate/abort, invalid kind, service
     errors, timeouts, writer/terminal failures) finish only that stream; connection closes
     only on admission cap failure, peer close, panic code 5, or explicit idle close.
4. **Per-stream cancellation, writer outcomes and resets**:
   - mux non-stream `run_infer_cancellable` selects biased `connection.closed()`,
     `send.stopped()`, `timeout_at(request_timeout, service.infer)`. Close or stop before
     completion drops the service future promptly and settles `ClientClosed`/stream-cancelled
     as `aborted_by_client`; timeout latches `mark_timeout`; service result then terminal write;
   - mux streaming writer returns a typed `WriterOutcome`:
     `Send(SendStream)`, `Stopped`, `Failed`, `ConnectionClosed` (stop/failure reset the send
     stream before returning);
     writer selects biased connection close, `send.stopped()`, delta channel; each chunk write
     races `send.stopped()` vs `timeout(io_timeout, write_frame)` (stop → `Stopped`,
     error/timeout → `Failed`, resetting send before returning); main select biased
     connection closed, writer-stopped notify, writer-failed notify, timeout/service; main
     maps `Stopped`/`ConnectionClosed` outcomes to `aborted_by_client`, `Failed` to
     `write_failed`, and terminal writes with typed `TerminalWrite::{Written, Stopped, Failed}`
     (`write_terminal` races `send.stopped()` vs timeout(write_frame+finish), resets send on
     non-written). `ServiceDone`/`TimedOut` await the writer outcome and route deterministically
     even if stop/close races service completion (no conflation of None/stop/failure);
   - writer/main branches explicitly `send.reset(0)` when abandoning a failed/stopped/cancelled
     stream before dropping, reclaiming QUIC stream credit/data; directory and terminal writes
     reset their send stream on failure/write timeout; client exchanges use a drop guard that
     resets the request send half and stops recv on timeout/cancel/error before dropping
     (normal completion disarms it), so a cancelled/timed-out request cannot leave a truncated
     frame or hold stream credit even on a pooled connection;
   - abort reservation consumed on client abort (connection close or stream stop), timeout,
     writer failure and terminal write failure; refunded on delivered normal/service-error
     terminals (existing M4-E-1 semantics, now deterministic under mux).
5. **Bounded client connection pool** (`tensornet-iroh::pool`, re-exported):
   - `ConnectionPoolConfig { idle_timeout: Duration, max_connections: usize }`, defaults 20 s
     and 64, validated positive/max>=1; `IrohClientConfig.pool` added (existing `infer_timeout`
     and other timeouts remain top-level; client has no inference cap fields);
   - `ConnectionPoolStats { connections_open, connections_opened_total,
     connections_reused_total, connections_replaced_total, connections_evicted_total,
     pool_full_errors_total }` (`Copy`, `Serialize`, Default) via `IrohClient::pool_stats()`;
     `connections_open` counts healthy current connections in pool entries;
   - one pooled connection per `(NodeId, mux ALPN)`; `PoolEntry { connect_lock: tokio::sync::
     Mutex<()>, state: Mutex<EntryState{ connection: Option<Connection>, generation: u64,
     leases: usize, last_used: Instant }> }`;
   - `acquire`: entry lookup/insert under map mutex; if `max_connections` reached choose LRU
     entry with `Arc::strong_count == 1`, unlocked state, `leases == 0`; evict + close
     `0/"pool evict"` + bump `connections_evicted_total`; if none eligible bump
     `pool_full_errors_total` + return `IrohError::Io("connection pool is full of active
     connections")`, insert nothing. Per-key `connect_lock` serializes connect/replacement.
     Under state lock: reuse healthy (`close_reason().is_none()`) connection when
     `leases > 0 || last_used.elapsed() < idle_timeout`, bump `reused`, `leases += 1`,
     `last_used = now`, return lease with `reused: true`; otherwise if a connection exists
     take/close `0/"pool replace"` + bump `connections_replaced_total` (only if something was
     actually taken); connect via endpoint under `connect_timeout` mapping errors as before;
     store connection with incremented nonzero generation, `leases += 1`, `last_used = now`,
     bump `connections_opened_total`, return lease `reused: false`;
   - connect failure cleanup: if the new/empty entry has no connection and no leases and is
     still mapped with no other Arc holder beyond map+this call, remove it; never bump
     replaced/evicted for a connect that never had a connection; pool state remains bounded;
   - `PoolLease { pool, entry, generation, connection, reused }` with `connection()`;
     `Drop`: always decrement `leases`; only if `generation == state.generation` set
     `last_used=now` and, if connection closed, clear `state.connection`; stale-generation drop
     must not touch the new connection's idle deadline/state;
   - `invalidate(&lease)`: generation match → take/close `0/"pool invalidate"`; `close_all()`:
     set pool `closed` flag, drain map, close all current connections `0/"client close"`;
     in-flight connects completing after `close_all` observe `closed`, close their new
     connection and return `IrohError::Io("connection pool is closed")` (no orphan storage);
     acquire after close returns the closed error;
   - `ConnectionPoolStats`; `IrohClient::close()` calls `close_all()` then endpoint close.
6. **Client RPC routing, timeouts, retry and legacy fallback**:
   - initial connection acquisition uses `pool.acquire` (connect timeout separate, existing
     messages). Everything after initial acquire — `open_bi`, stale retry, request write,
     response/stream exchange — runs inside the existing RPC timeout (`manifest_timeout` for
     directory, `infer_timeout` for inference/stream), so queued `open_bi` at the server stream
     cap is bounded/cancellable. On timeout/error, drop the guard (resets request send/recv,
     not the pooled connection) and release lease;
   - open-stream retry: only when the lease was **reused** and `open_bi()` fails, invalidate +
     drop the lease, re-acquire inside the same RPC timeout budget, open once more; second
     failure maps to `IrohError::Io(format!("{context}: {err}"))` (never a raw `Connect`, so
     callers cannot mistake it for initial ALPN failure). A fresh connection whose `open_bi`
     fails invalidates/clears it and returns the error without reconnecting (one server
     admission rejection, not two);
   - legacy fallback predicate (uniform): only an **initial mux `pool.acquire` error of
     `IrohError::Connect`** triggers legacy; `Timeout`, pool-full `Io`, closed-pool `Io`, and
     any error after a mux connection/stream opened never fall back/downgrade. Legacy fallback
     is unpooled one-shot: connect legacy ALPN (`connect_timeout`), then open/write/exchange
     under RPC timeout, close connection after outcome;
   - directory: try mux `ALPN_DIRECTORY_MUX` acquire; if `Connect` error → try legacy v2
     unpooled (`ALPN_DIRECTORY_V2`); if that initial connect is also a `Connect` error → try
     v1 legacy unpooled (`ALPN_DIRECTORY`); legacy v2 connect timeout or any post-connect/
     exchange error propagates (no v1 downgrade). Error chain text includes stages;
   - mesh directory: mux `ALPN_DIRECTORY_MESH_MUX`; `Connect` error → legacy mesh directory
     unpooled; other errors propagate;
   - inference/stream: mux `ALPN_INFERENCE_MUX`/`ALPN_INFERENCE_STREAM_MUX`; `Connect` error →
     legacy `ALPN_INFERENCE`/`ALPN_INFERENCE_STREAM` unpooled; mesh uses mux/legacy mesh ALPNs
     with auth frame per stream;
   - stream exchange helpers shared mux/legacy; client cancellation/timeouts reset request
     send/stop recv via guard; no connection close on stream error/timeout; error messages
     preserved (`request id mismatch`, `stream consumer disconnected`, timeouts, invalid frame
     kinds, etc.).
7. **Network benchmark CLI** (`tensornet bench-net`):
   - args: `--peer <ticket>` required, `--prompt`, `--model` optional (default first model in
     peer manifest), `--max-tokens` (default 8, 1..=256), `--requests` (default 20,
     1..=10000), `--concurrency` (default 1, 1..=256, <= requests), `--warmup` (default 1,
     0..=100), `--stream`, `--offline`, `--bind`, `--json`; validation before bind/connect;
   - client is ephemeral `SecretKey::generate()`, default pool, endpoint options offline
     direct or online, optional bind; peer ticket decoded; measures one directory query and
     requires peer's own manifest (`node_id == peer`, `verify_at(now)` ok) with selected model;
   - each attempt builds a fresh `InferRequest`; non-stream `infer` / stream `infer_stream`
     with bounded channel drained by a task whose join/delta count is awaited after the call;
   - **overload retry policy**: because default `serve` limits are rate burst 16 / 500 ms and
     per-peer concurrency 2, `bench-net` retries only `NetError::Remote` `Overloaded` with the
     known backpressure messages (`"inference rate limit exceeded"` or `"too many in-flight
     requests"`), with bounded exponential backoff (start 50 ms, double, cap 500 ms) within a
     per-request deadline of client `infer_timeout` (150 s); other errors (including abort
     budget exhausted, mesh denial, timeout, protocol) abort the benchmark. Retries/backoffs
     are excluded from per-attempt latency stats (latency = final successful attempt), counted
     in `retries_total`/`overload_rejections_total`; wall time includes them. Default args
     against default `serve` must succeed;
   - verification per response before counting: request id match, exactly one receipt verified
     with `verify_chain(&request_id, &[receipt], Some(model.layers))`, `receipt.signer ==
     peer_node`, `manifest.verify_at(now)` ok, manifest model digest/engine digest match
     receipt, input digest == `messages_digest(request.messages)`, output digest ==
     `digest(response.output.as_bytes())`, `response.completion_tokens ==
     receipt.body.accepted_tokens`, `accepted_tokens <= max_tokens`; stats use signed
     accepted tokens; failures abort benchmark;
   - output JSON/human: peer, model, mode, prompt/max_tokens, requests/warmup/concurrency,
     wall_ms, throughput_rps, latency min/p50/p95/p99/max ms, retries_total,
     overload_rejections_total, completion_tokens_total, output_tokens_per_second,
     stream_deltas_total, directory_ms, pool stats (pre/post snapshot or after phase; final
     pool stats). Loopback runs documented as local evidence, not WAN; tool supports WAN.
   - CLI adds workspace `tensornet-trust` dependency.
8. **Gateway `stream_options`/`n`**:
   - accept `stream_options: { include_usage: bool }`; finish chunk always keeps
     `usage`+`x_tensornet` for either include_usage value (documented superset);
   - accept absent/`n:1`; reject `n:0`/`n>1` with HTTP 400 `invalid_request_error`
     `"n must be 1 (multi-choice n>1 is not supported), got {n}"`; malformed types → 400 JSON
     rejection; tests for both stream and non-stream.
9. **Tuning + per-IP connection cap + multi-mesh research**:
   - default `max_connections_per_ip` raised 16 → 32 to accommodate up to ~10 pooled clients
     (3 persistent public ALPNs each: directory/infer/stream) behind one NAT/host while leaving
     half of global 64 slots; documented tuning (`AbuseConfig`/per-key caps); per-stream mux
     gates capture observed IP fresh per stream (relay→direct upgrade picks up IP on later
     streams); connection cap admission uses connection-level IP;
   - document pool idle 20 s < server mux idle 30 s, QUIC heartbeat, legacy `close_grace` 2 s;
   - add multi-mesh research note to docs/roadmap (deferred: single mesh assumptions in
     caches/pinning/ALPN/pool keys; per-mesh handles/revocation isolation/operator model).

## Non-goals / deferred

- Multi-choice `n>1`; partial billing/hard engine cancellation; persisted rate/revocation/mesh
  state; Sybil resistance; pre-handshake filtering; gateway HTTP rate limits → M6/future.
- Real WAN measurements in CI (tool supports WAN; local loopback evidence only).
- Multiple connections per `(NodeId, ALPN)` (one QUIC connection multiplexes streams).
- Backpressure knobs beyond bounded channels, QUIC stream/window defaults, server stream cap,
  pool cap and `--concurrency`.

## Alternatives considered and choices

### 1. ALPN compatibility for multiplexing
Reuse legacy ALPNs rejected (old servers ignore second stream until close → hangs; no wire
capability flag; banner breaks old clients). **New mux ALPNs + legacy fallback + exact legacy
handlers chosen**: ALPN is capability negotiation; wire frames unchanged; old tests/clients
preserved; new server serves both; new clients fall back unpooled only on initial `Connect`
rejection. Directory tries mux v2 → legacy v2 → v1 so old v2 peers keep revocations/gossip.

### 2. Server stream failure scope
Close-all rejected (one bad/cancelled stream kills siblings). Keep-all rejected for legacy
compat. **Split chosen**: legacy handlers exactly M4-E-1 (close on protocol/read/write/pre-auth
errors); mux handlers keep application terminal errors and malformed/reset/cancelled streams
stream-scoped with send reset/recv stop, structured mesh pre-auth overload errors per stream,
and close only on admission cap/peer close/panic/idle or malformed-churn limit. Stream caps +
mesh gates + a per-connection consecutive malformed/reset-stream limit (`MAX_MUX_MALFORMED_
STREAMS = 8`, shared counter incremented on read/decode failure, reset on any successfully
decoded frame; reaching the limit closes the connection with `APP_CLOSE_PROTOCOL_ERROR`) keep
churn bounded without killing siblings on a single client timeout.

### 3. Writer/cancellation classification
Connection-close-only rejected (pooled sibling death). **Typed writer outcome + send.stopped
monitoring + client drop guard resets chosen**: `Stopped`/`ConnectionClosed` → client abort;
`Failed`/terminal write failure → write failure; inference accounting guard Drop prevents
budget refund/partition break on abort/panic.

### 4. Pool design
Actor task/multiple per-key connections/unbounded map rejected. **Bounded per-key map + RAII
leases + lazy idle + fail-closed full pool chosen** (details above). No eager reaper task:
lazy idle on acquire + server idle 30 s + `close_all` on client close + `connections_open`
gauge for observability. Open retry only on reused lease; fresh failure never reconnects.

### 5. Backpressure
**Server QUIC `max_concurrent_bidi_streams` = `max_concurrent_streams` + `JoinSet` cap +
`max_concurrent_uni_streams(0)` + idle close chosen**; client flow control queues at cap;
RPC timeouts cover queued `open_bi`; stream reset reclaims credit.

### 6. Benchmarks/gateway
**CLI bench-net with overload retry and signed-receipt verification chosen** (operator tool
usable over WAN; honest local evidence). **Gateway accepts stream_options, rejects n!=1
chosen** (n>1 large multi-choice surface deferred).

## Detailed design (exact contracts)

### ALPNs (`lib.rs`, `endpoint.rs`, `server.rs`)
- Six new mux constants as listed; existing constants unchanged.
- `PUBLIC_ALPNS = [ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM_MUX, ALPN_DIRECTORY_MUX,
  ALPN_INFERENCE, ALPN_INFERENCE_STREAM, ALPN_DIRECTORY, ALPN_DIRECTORY_V2]`;
  `MESH_ALPNS = [ALPN_DIRECTORY_MESH_MUX, ALPN_INFERENCE_MESH_MUX,
  ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_DIRECTORY_MESH, ALPN_INFERENCE_MESH,
  ALPN_INFERENCE_STREAM_MESH]`.
- Server binds via new `bind_endpoint_with_alpns_and_transport(secret, options, alpns,
  Option<QuicTransportConfig>)`; server transport config:
  `QuicTransportConfig::builder().max_concurrent_bidi_streams(VarInt::from_u32(streams as
  u32)).max_concurrent_uni_streams(VarInt::from_u32(0)).build()` (config validated
  `1..=1024`). Legacy handlers are wired exactly as before; mux ALPNs wire new handlers.
- Protocol kinds enum `DirectoryV1/DirectoryV2/DirectoryMesh/Infer/InferStream`; mux handler
  structs carry `multiplex: true` and call `serve_mux_connection(connection, kind)`; legacy
  handler structs carry `multiplex: false` and keep existing `handle_*` functions.

### Legacy handlers (unchanged)
Existing `handle_directory`, `handle_directory_v2`, `handle_mesh_directory`, `handle_infer`,
`handle_infer_stream` remain behaviorally identical to M4-E-1: connection admission, mesh
pre-auth gate before `accept_bi`, `accept_bi` `io_timeout`, read errors close connection with
existing codes, application responses via old `write_terminal`/directory writes closing
connection on failure, `finish_connection` waiting `close_grace` then close. Legacy handlers
also wrap their single stream in a `StreamActivityGuard` for `streams_accepted_total/
streams_active` metrics; no other semantics change. Existing raw/legacy tests stay green
unchanged.

### Mux connection loop + stream task
`serve_mux_connection(connection, kind)`:
1. remote NodeId, connection-level IP, `admit_connection` (connection permit held for
   connection lifetime).
2. `JoinSet<()>` loop:
   - drain `try_join_next`; any `JoinError` with `is_panic()` → close connection
     `APP_CLOSE_INTERNAL(5)`, "internal error", break;
   - if `tasks.len() >= max_concurrent_streams`: select biased `connection.closed()` vs
     `tasks.join_next()`; on `Some(Ok/Err)` handle panic/continue; on `None` break;
   - if `tasks.is_empty()`: select biased `connection.closed()` → break, `accept_bi()` →
     accepted/Err-break, `sleep(connection_idle_timeout)` → idle=true, break;
   - else select biased `connection.closed()` → break, `accept_bi()` → accepted/Err-break,
     `tasks.join_next()` → handle panic/continue;
   - accepted stream: capture per-stream observed IP (`connection_ip(&connection)`);
     create `StreamActivityGuard` (bump `streams_accepted_total`, active gauge), clone Arc
     state/connection, spawn `handle_mux_stream(connection, remote, ip, kind, send, recv,
     guard)`. `accept_bi()` Err → break (connection gone).
3. On exit: if idle (tasks empty): `connection.close(0, b"idle")`, bump
   `connections_idle_closed_total`; no grace wait. Else: if not closed and loop did not exit
   from closed (e.g., panic branch already closed) ensure closed; wait up to `close_grace` for
   tasks to finish (`join_next` loop under timeout, checking panics → close code 5), then
   `tasks.shutdown().await` (aborts stragglers; `InferenceAccounting`/`StreamActivityGuard`
   Drops settle accounting/metrics); connection permit drops.

`handle_mux_stream`:
- create `StreamActivityGuard` passed in; mesh kinds call `mux_mesh_auth_gate` (gate
  concurrency then rate; on denial write structured terminal error as above via appropriate
  frame + finish; reset/drop stream on write failure; return; no connection close). Hold
  permit through read auth + admission, drop immediately after admission.
- read frames under `io_timeout`; any read/decode/EOF/timeout error → increment the
  connection's shared consecutive-malformed counter; if it reaches
  `MAX_MUX_MALFORMED_STREAMS = 8`, close the connection (`APP_CLOSE_PROTOCOL_ERROR`, siblings
  abort through accounting guards); drop stream (send/recv reset/stop; no terminal), return.
  Any successfully decoded request/auth frame resets the counter to 0.
- wrong inference frame kind → terminal `InvalidRequest` (`write_mux_terminal`) and return;
  mesh directory invalid kind → terminal InvalidRequest.
- admission/denial/service-revocation checks unchanged; wrong inference frame check before
  admission crypto/denied metric.
- directory kinds: directory gate (`begin_directory`) then `directory_*_response` /
  `mesh_directory_admission` + post-auth `begin_directory` + `mesh_directory_response_after_
  admission`; drop directory permit after building response; write directory frame with
  timeout racing `send.stopped()`; reset send on failure; finish; return (connection stays).
- inference non-stream: begin_inference (concurrency→abort→rate) returns permit+reservation;
  wrap in `InferenceAccounting`; run `run_infer_cancellable(&connection, &send, request)`
  selecting biased `connection.closed()` → `ClientClosed`, `send.stopped()` → `ClientClosed`
  (guard settle aborted), `timeout_at(request_timeout, service.infer)` → timeout/service.
  Timeout: `guard.mark_timeout()`; build timeout error; terminal write. Service result: map
  frame. Terminal write via `write_mux_terminal` (`Written`/`Stopped`/`Failed`, resets send on
  not-written): Written → `guard.settle_response()`; Stopped → `guard.settle_client_aborted()`;
  Failed → `guard.settle_write_failed()`. Drop permit; accounting guard drops (refund only on
  delivered response); return. Stream cancellation drops service future inside select.
- inference streaming: begin_inference/guard same; spawn writer task with
  `AbortOnDrop` guard and typed outcome. Writer loop:
  ```
  let outcome = loop {
     let stopped = send.stopped(); pin!;
     select biased:
       _ = connection.closed() => break WriterOutcome::ConnectionClosed,
       _ = &mut stopped => { let _=send.reset(0); break WriterOutcome::Stopped },
       delta = delta_rx.recv() => match delta { Some(d) => write chunks...
           for each chunk:
             let stopped = send.stopped(); pin!;
             select biased:
               _ = &mut stopped => reset; break 'outer Stopped,
               res = timeout(io_timeout, write_frame(&mut send,&chunk)) =>
                  if !ok { reset; break 'outer Failed }
       , None => break WriterOutcome::Send(send) }
  };
  ```
  Writer notifies `writer_stopped` or `writer_failed` only on those outcomes (not Send/
  ConnectionClosed). Main selects biased `connection.closed()` → ClientClosed, `writer_stopped.
  notified()` → ClientStopped, `writer_failed.notified()` → WriterFailed, `timeout_at` →
  TimedOut/ServiceDone. Abort branches: drop service future; abort/await writer (guard drops
  reset if still running); settle accounting (`ClientClosed`/`ClientStopped` →
  `settle_client_aborted`; `WriterFailed` → `settle_writer_failed`); drop permit/reservation;
  return (no connection close). Done branches: drop service future; await writer outcome:
  * `Send(send)` → build terminal error/timeout/service frame (TimedOut already
    `mark_timeout`), `write_mux_terminal`: Written → `settle_response`; Stopped →
    `settle_client_aborted`; Failed → `settle_write_failed`; drop permit; return.
  * `Stopped`/`ConnectionClosed` → settle client aborted; `Failed` → settle writer failed; drop
    permit; return (no terminal).
  * Writer task panic: the writer holds a panic-notify guard (`Drop` calls
    `writer_failed.notify_one()` only when `std::thread::panicking()`), so main wakes promptly
    instead of waiting for `request_timeout`; awaiting a `JoinError` maps to
    `settle_writer_failed` (no terminal, connection stays unless it closed). A writer aborted by
    main's abort branches is disarmed/no-notify and does not double-settle.
- `write_mux_terminal(send, frame) -> TerminalWrite`: create `send.stopped()` future; select
  biased stopped vs `timeout(io_timeout, async { write_frame(&mut send, frame).await?;
  send.finish() })`; on stopped reset send and return Stopped; on error/timeout reset send
  and return Failed; on success return Written. (No connection close.)
- Directory/mux write helper similarly races stopped/write timeout, resets on failure;
  directory errors don't affect accounting fields.

### Metrics (`metrics.rs`)
- Snapshot adds `streams_active`, `streams_accepted_total`, `connections_idle_closed_total`
  (field count 26). `StreamActivityGuard { metrics: Arc<ServerMetrics> }` increments
  accepted+active on new and decrements active on Drop. Existing counters unchanged except
  docs: `inference_aborted_by_client_total` now includes stream cancel (`send.stopped`) and
  mux task-abort guard fallback; `mesh_auth_attempts_total` per legacy connection / mux
  stream; `inference_started_total == responses + aborted_by_client + write_failed` at
  quiescence holds even under task abort/panic (accounting guard).
- `ServerMetrics` also holds `connections_idle_closed_total` and `streams_*`; snapshot test
  updates field list/count; stream guard unit test.

### Client pool (`pool.rs`)
Public: `ConnectionPoolConfig`, `ConnectionPoolStats` (with `connections_open`), constants
`DEFAULT_POOL_IDLE_TIMEOUT=20s`, `DEFAULT_POOL_MAX_CONNECTIONS=64`; `IrohClientConfig.pool`;
`IrohClient::pool_stats()`. Validation messages `pool.idle_timeout must be positive`,
`pool.max_connections must be at least 1`.
Internal:
- `PoolKey { node, alpn: &'static [u8] }`; `PoolEntry { key, connect_lock:
  tokio::sync::Mutex<()>, state: Mutex<EntryState> }`; `EntryState { connection:
  Option<Connection>, generation: u64, leases: usize, last_used: Instant }`.
- `ConnectionPool { endpoint, connect_timeout, config, entries: Mutex<BTreeMap<...>>,
  closed: AtomicBool, stats atomics }`.
- `acquire(node, addr, alpn) -> Result<PoolLease, IrohError>`:
  check `closed` → `IrohError::Io("connection pool is closed")`; `entry_for(key)` (existing or
  evict LRU eligible entry with `strong_count==1`, unlocked, `leases==0`, close old, bump
  evicted; none → bump pool_full + `Io("connection pool is full of active connections")`;
  insert new; on connect failure best-effort remove empty entry if mapped & only map+self Arc).
  Acquire `entry.connect_lock`. Under state: if connection healthy and (`leases>0 ||
  last_used.elapsed()<idle_timeout`) → clone, leases+1, last_used=now, bump reused, return
  lease{reused:true}; else if connection exists take/close `0/"pool replace"` + bump replaced.
  `connect` via endpoint with connect_timeout, mapping `Connect`/`Timeout` exactly as old
  `connect_peer`; if `closed` became true during connect, close new connection and return
  closed error; store with `generation = generation.wrapping_add(1).max(1)`, connection clone,
  leases+1, last_used=now, bump opened, return lease{reused:false}.
- `PoolLease`: holds pool Arc, entry Arc, generation, connection, `reused: bool`;
  `connection()`; `Drop`: `leases = saturating_sub(1)`; if `state.generation == generation`:
  `last_used=now` and if `connection.close_reason().is_some()` clear `state.connection`.
- `invalidate(&lease)`: if generation matches current, take/close connection `0/"pool
  invalidate"`. `close_all()`: set closed, drain entries, close connections `0/"client close"`.
  `connect_unpooled(addr, alpn)` for legacy fallback (same timeout/errors, no storage).
  `stats()`: load atomics + count entries with connection healthy (`connections_open`).
- Pool unit/integration tests cover concurrency/close/generation/eviction/full/retry as listed
  in Tests.

### Client exchanges (`client.rs`)
- `open_mux_stream(pool_lease, context)` inside RPC timeout future: `lease.connection().
  open_bi()`; on error if `lease.reused` invalidate+drop lease+acquire new lease (inside
  timeout) + open once with error mapping `IrohError::Io(format!("{context}: {err}"))`; fresh
  lease failure invalidates/clears and returns `Io` error without reconnect.
- `ClientStreamGuard { send: Option<SendStream>, recv: Option<RecvStream>, completed: bool }`
  created after open; methods `send_mut`, `recv_mut`; on Drop if !completed: `send.reset(0)`
  (ignore ClosedStream) and `recv.stop(0)`; `complete()` disarms after terminal frame read.
  Exchange helpers use guard and share logic mux/legacy:
  - `sync_v2_exchange(guard, bootstrap_node, directory_cache)` writes packed offers, finish,
    reads response, validates own manifest/revocation, merges; manifest_timeout wraps open +
    exchange for mux (initial acquire outside).
  - `sync_mesh_directory_exchange(guard, mesh, bootstrap_node)` same.
  - `infer_exchange(guard, mesh_auth, frame, request_id)` writes optional auth/frame, finish,
    reads terminal; returns InferResponse / NetError; marks completed on terminal.
  - `infer_stream_exchange(guard, mesh_auth, frame, request_id, deltas)` loops chunks/terminal
    with `deltas.closed()` select (on cancel returns disconnected error; guard Drop resets);
    mark completed on terminal Response/Error; validates assembled output.
- RPC flows:
  - directory v2 `fetch_directory_v2_mux`: initial `pool.acquire(node, addr,
    ALPN_DIRECTORY_MUX)`; if `Err(IrohError::Connect(_))` → legacy-v2-or-v1 path; other errors
    propagate. On Ok lease: timeout(manifest_timeout, async { open/retry stream; exchange;
    }) ; timeout error "directory sync timed out after ..."; lease drops; connection pooled.
    Legacy v2 path: `pool.connect_unpooled(addr, ALPN_DIRECTORY_V2)`: if `Err(Connect)` → v1
    legacy `sync_v1_from`; if connect timeout/other → propagate (no v1); if Ok connection:
    timeout(manifest_timeout, open stream no retry + exchange), close connection `0/"done"` at
    end, return result (post-connect errors no v1 downgrade). v1 unchanged legacy unpooled.
  - mesh directory: mux acquire `ALPN_DIRECTORY_MESH_MUX`; `Err(Connect)` → legacy mesh
    unpooled connect `ALPN_DIRECTORY_MESH`; other propagate; mux timeout(manifest_timeout,
    open/retry + exchange); lease pooled; legacy timeout + exchange + close.
  - inference: mux `ALPN_INFERENCE_MUX`: acquire; `Err(Connect)` → legacy unpooled
    `ALPN_INFERENCE`; other error map transport. Mux timeout(infer_timeout, open/retry +
    exchange); timeout error "inference request timed out after ..."; legacy path connect,
    timeout(infer_timeout, open + exchange), close connection regardless.
  - streaming: analogous with `ALPN_INFERENCE_STREAM_MUX` / legacy
    `ALPN_INFERENCE_STREAM`; mesh uses the mesh mux/legacy stream ALPN pair; deltas channel
    moved into exchange; guard resets on drop/cancel.
  - Errors combine mux/legacy connect errors informatively; `NetError` mapping preserved.
- `IrohClient::close`: `pool.close_all()` then `endpoint.close().await`.

### Gateway (`tensornet-gateway`)
`ChatCompletionRequest` adds `#[serde(default)] stream_options: Option<StreamOptions>`
(`StreamOptions { #[serde(default)] include_usage: Option<bool> }`) and `#[serde(default)]
n: Option<i64>` (any integral `n != 1` gets the exact 400 message; malformed non-integer
types are JSON rejections). In `chat_completions_inner` after JSON/validation: if `n` some !=1 → 400
bad_request `"n must be 1 (multi-choice n>1 is not supported), got {n}"`. `stream_options`
accepted for either include_usage/absent; streaming finish chunk keeps usage+x_tensornet.
Tests: SSE with include_usage true and false same verified finish; n=1 ok; n=0/n=2 400 stream
and non-stream; malformed `stream_options: 5`/include_usage string 400 via JSON rejection.

### CLI `bench-net` (`tensornet-cli`)
`BenchNetArgs` clap Args; validation before bind/connect:
peer ticket decode; prompt non-blank; max_tokens 1..=GATEWAY_MAX_TOKENS; requests
1..=10_000; concurrency 1..=256 and <= requests; warmup 0..=100 and requests+warmup<=10_100;
model option non-blank if set.
Run:
- decode peer addr/node; offline/online EndpointOptions with optional bind; default
  IrohClientConfig endpoint override (pool defaults, timeouts defaults); bind ephemeral
  SecretKey::generate; client Arc.
- directory query timed (error abort); find peer manifest node_id==peer; verify_at(now);
  choose model (--model or first); require model exists.
- `bench_request()` builds fresh InferRequest (unique id, prompt, model, max_tokens,
  context estimate).
- `bench_attempt(client, peer, manifest, request, stream)`: starts Instant; if stream:
  bounded(64) channel; spawn drain task counting deltas; call infer_stream; always await drain
  task after call returns (sender dropped) even on error; non-stream infer; elapsed; verify
  response; return `(elapsed, deltas, accepted_tokens)`. Verification checks listed in Goal 7
  (`verify_chain`, signer, manifest verify_at now, digests, completion==accepted,
  accepted<=max_tokens).
- `bench_with_retry`: per request deadline `Instant::now()+infer_timeout` (150 s default);
  loop attempts: on `NetError::Remote(remote)` with code Overloaded and message exactly
  `"inference rate limit exceeded"` or `"too many in-flight requests"` and deadline not
  passed → increment overload_rejections_total, sleep backoff (50 ms doubling cap 500 ms,
  respecting deadline), retry; any other error abort. On success increment retries_total for
  attempts>1; latency only successful attempt. (Retries not part of stats latency.)
- warmup sequential (default 1) using same retry; measured: spawn `concurrency` workers in a
  `JoinSet` pulling indices from `AtomicU32` until requests; shared `AtomicBool` failed flag +
  first error slot; on first error stop issuing new indices, record the first error, call
  `JoinSet::abort_all()` and await remaining workers, then return that error (never wait up to
  `infer_timeout` on sibling workers); `client.close().await` still runs before returning.
  Collect latencies/deltas/tokens on success.
- Stats functions: `percentile(sorted_f64, p)` nearest-rank (`ceil(p/100*n)-1` clamped),
  rounding 3 decimals; unit tests. JSON/human output fields as Goal 7; final pool stats
  snapshot; `client.close().await` always called (run inner then close).
- CLI unit tests: validation bounds/ticket/prompt; percentile math; JSON maybe via helper.
- Integration test `cli/tests/bench_net.rs`: start mock `serve --p2p --p2p-offline` (default
  abuse limits), parse ticket; run non-stream default-ish `--offline --peer ... --requests 20
  --concurrency 2 --warmup 1 --json` (must succeed with retries if any) and stream
  `--stream --requests 4 --concurrency 2 --warmup 1 --json`; assert exit 0, JSON fields
  (`requests`, counts, latency keys, pool connections_opened_total>=2, connections_reused),
  cleanup SIGINT, no leftover processes. Also validation error cases.

### Config defaults summary
- `IrohServerConfig`: `max_concurrent_streams = 16`, `connection_idle_timeout = 30 s` (new);
  legacy fields/timeout unchanged; `AbuseConfig.max_connections_per_ip` default 16 → 32.
- `IrohClientConfig`: `pool = ConnectionPoolConfig { idle_timeout: 20 s, max_connections: 64 }`
  (new); timeouts unchanged.
- Close codes: 1 protocol error, 2 io timeout, 3 overloaded (legacy), 4 rate limited (legacy),
  5 internal task panic (mux).
- Mux pre-auth mesh denial messages: `"too many in-flight mesh auth requests"`,
  `"mesh auth rate limit exceeded"` (Overloaded code, no request id for inference/stream;
  `MeshDirectoryMessage::Error` for directory mesh); legacy keeps connection close codes 3/4.
- `max_connections_per_ip=32` rationale documented (3 persistent ALPN connections per pooled
  client; leaves half global 64 slots; tune for large NAT/CI hosts).

## Tests and verification plan

Unit tests:
- `pool.rs`: config defaults/validation; stats default/serialize/`connections_open`; pool
  unit tests with raw endpoints: concurrent acquire same key (one opened, one reused),
  stale-generation lease drop preserves new connection, close_all while lease active/connect
  in flight returns closed error/no orphan, eviction vs lease-drop race, failed connect removes
  empty entry and does not bump replaced/evicted, fresh open failure does not retry/reconnect,
  reused open retry success + error mapping.
- `server`/`metrics`/`endpoint`: config validation (`max_concurrent_streams` 0/1025, idle 0),
  transport config builder values (bidi cap, uni 0), snapshot field count 26, StreamActivity
  Guard gauge, InferenceAccounting settle/guard-drop mappings (pure struct tests: response,
  client abort, writer failed, timeout+response, timeout+write failed, unsettled drop aborts/
  consumes budget), legacy behavior helpers.
- `gateway`: stream_options true/false SSE, n=1/0/2 stream+non-stream, malformed types.
- CLI: bench-net arg validation, percentile, JSON serialization helper; existing unit tests.

Integration tests:
- `tests/multiplex.rs` raw mux ALPNs:
  1. sequential + concurrent inference streams on one connection; metrics connections=1,
     streams accepted/responses counts, gauges 0.
  2. streaming multi-stream; idle timeout closes (`connections_idle_closed_total==1`,
     peer `connection.closed()` resolves); active long stream prevents idle close, timer
     restarts after completion (short idle timeout + blocking service).
  3. backpressure `max_concurrent_streams=1`: second `open_bi` pends until first releases, both
     complete on one connection, streams_active never exceeds cap, accepted=2.
  4. malformed/truncated/reset second stream on mux closes only that stream; blocked sibling
     completes normally; after completion active gauges are 0; no connection close; reaching
     `MAX_MUX_MALFORMED_STREAMS` consecutive malformed streams closes the whole connection and
     sibling accounting settles (aborted, budget consumed).
  5. connection close/protocol panic during a blocked sibling: accounting guard settles
     aborted, budget consumed, partition holds, gauges 0; explicit panic NodeService closes
     connection with app code 5 and server stays healthy.
  6. writer stalled-reader timeout: burst >1.25 MiB (e.g., 2.5 MiB in 64 KiB chunks),
     io_timeout 200 ms, raw client never reads/never stops; server writer times out, resets,
     drops service promptly, counts write_failed=1/aborted=0, abort budget consumed; same
     connection accepts a later valid request (stream credit reclaimed); sibling stream
     survives.
  7. stream cancel (`recv.stop`) on mux: aborted_by_client=1, write_failed=0, service dropped,
     sibling survives, budget consumed; non-stream `recv.stop` cancel hangs service promptly
     with same classification, connection usable.
  8. mesh mux pre-auth gate per stream: concurrent streams exceeding per-peer/rate get
     structured Overloaded errors for offending streams only; accepted siblings complete;
     connection stays; metrics attempts/rate/overloaded; no connection close. Legacy raw mesh
     pre-auth tests unchanged (legacy closes).
  9. legacy ALPNs still one-stream close-after-`close_grace` (connection closes if peer stays
     open); mux ALPN rejected by mesh/public counterpart isolation tests (add mux constants to
     cross-mesh isolation test).
- `tests/pool.rs` (with IrohClient + new server):
  10. reuse across directory/infer/stream; server connections accepted=3 for repeated RPCs;
      pool stats opened/reused/connections_open; close → active0.
  11. concurrent multiplexing: two blocking non-stream calls share one connection
      (connections=1, streams_active=2, inference_active=2); release both succeed.
  12. server idle close → client reconnect: short server idle; issue one directory RPC on one
      mux connection; poll client pool `connections_open==0` after server
      connections_idle_closed_total==1; next directory/infer succeeds, client opened_total==2,
      server connections_accepted_total==2; deterministic after client close observation.
  13. client lazy idle replace: short pool idle; sleep; next RPC replaces
      (`connections_replaced_total==1`, opened2, old server connection released).
  14. pool capacity: max_connections=1; idle LRU eviction for second peer
      (`connections_evicted_total==1`, second succeeds, old released); active lease blocks
      eviction → new peer fails closed with `"connection pool is full of active
      connections"`, pool_full_errors=1, no connection attempts to second peer; release then
      retry succeeds.
  15. RPC timeout covers queued open_bi: server max_concurrent_streams=1 blocking first;
      second pooled infer with short infer_timeout times out bounded (contains "timed out"),
      connection stays, first completes, retry succeeds.
  16. legacy fallback: raw legacy-only inference server (ALPN_INFERENCE only): two sequential
      non-stream calls each connect unpooled (connection counter 2), no hang; streaming
      fallback legacy server; legacy directory v2/v1 and raw mesh hostile tests pass; mux
      connect `Connect` error triggers legacy; connect timeout blackhole does not double-attempt
      (elapsed < ~1.5 connect timeout); pool-full does not open legacy connection (second peer
      accepted count 0); post-mux-connect protocol error does not downgrade (raw mux server
      returns error; error is remote/protocol without legacy probe).
  17. existing abuse tests adapt: load-style quiescent check uses inference_active (connections
      stay open until client.close); connection-cap fresh rejection increments rejected exactly
      once (no retry on fresh lease); permits-release; timing-safe rate tests; mesh rate test
      updated for mux structured error/first stream.
- Gateway/CLI integration tests as above.
- Real/env tests: llama 5, iroh `real_llama` 2 (public+mesh; now pooled mux; streaming+non-
  stream), public two-process and mesh four-node CLI smokes, CLI bench-net mock + real llama
  local benchmark evidence; fmt/clippy/workspace tests/rustdoc; CI monitored green.

Documentation updates:
- README status/table/quickstart/evidence (bench-net, local benchmark numbers, pooling
  residuals); architecture M4-E-2 section (ALPNs, legacy vs mux, loop, accounting guard,
  pool, resets, metrics, tuning); protocol mux ALPNs/semantics/close codes 1–5/stream-scoped
  errors/pre-auth messages/pool fallback/timeouts/gateway stream_options/n; threat-model
  mitigations 69+ (multiplex flood/credit reset, per-stream pre-auth errors, accounting guard,
  pool bounds/fail-closed, legacy fallback) + updated residuals (no WAN measured, lazy pool
  idle, n>1 rejected, per-IP connection cap tuning, multi-mesh research); roadmap M4-E-2 done
  + M5 next + M6; spec/plan Delivered record (commits, counts, benchmark evidence, real tests/
  smokes/CI).

## Residual risks and claims (honest)

- Pool idle eviction is lazy on acquire (plus server idle 30 s, QUIC keepalive/path bounds,
  `close_all`); no background client reaper. Bounded by `max_connections`; active full pool
  fails closed; observer gauge `connections_open`.
- Legacy fallback is unpooled, probes mux ALPN first on initial `Connect` failure only; no
  capability cache; old peers never get multiplexing; legacy server handlers preserved exactly
  (including M4-E-1 close behavior/pre-auth-before-stream); v1 directory unpooled legacy only.
- Mux malformed/reset/truncated/cancelled streams are stream-scoped (no sibling kill); abuse
  bounded by stream cap/QUIC limits/idle timeout/rate/concurrency gates; protocol decode errors
  no longer close mux connections (unlike legacy). Pre-auth mesh denials on mux return
  structured Overloaded errors per stream; legacy closes connection codes 3/4. Structured
  pre-auth errors are written without reading auth/request; validated client requests fit the
  1.25 MB QUIC initial stream window, but a hypothetical raw frame up to the 4 MiB wire cap
  could still be mid-write when the server stops recv, in which case the client's write fails
  before it reads the structured error (normal/validated clients unaffected; documented edge).
- Stream cancel (`send.stopped`) classified client abort before service completion; writer
  write errors/timeouts classified write failure; late stops/terminal stops classified
  consistently via typed outcomes; accounting guard Drop consumes budget/classifies abort for
  task abort/panic so partition holds.
- Failed/stopped streams explicitly reset send streams (server writer/terminal/directory and
  client drop guard) to reclaim QUIC stream credit; client reset guard keeps pooled connection
  alive on timeout/cancel. A peer that ignores STOP_SENDING/flow control remains bounded by
  `io_timeout`/stream cap/window defaults.
- `max_connections_per_ip` raised to 32 so pooled clients (3 persistent public ALPN connections
  each) coexist behind NAT; tune `AbuseConfig` for larger NAT/CI hosts; connection admission IP
  captured at connection start, per-stream gates capture current observed IP (relay→direct
  upgrade addressed for later streams); connection-level cap remains connection-start IP.
- No partial billing/hard llama-server cancellation; M4-E-1 llama backend tail residual
  remains. Benchmarks measured locally/loopback only; `bench-net` supports real WAN runs but no
  WAN results claimed. `bench-net` retries only rate/in-flight Overloaded responses; other
  failures abort; per-attempt latency excludes retry backoff.
- Gateway rejects `n>1` explicitly (400); `stream_options.include_usage` accepted and usage
  always present in verified finish chunk. Multi-mesh membership/routing remains research/
  future (single mesh per process assumed by caches/ALPN/pool keys). Persistence, Sybil
  resistance, pre-handshake filtering, gateway rate limits, partial billing remain M6/future.

## Builder-check resolutions

Filled after builder-check; planned resolutions to current findings:
- High 1 shutdown/accounting: `InferenceAccounting` Drop guard + bounded graceful task drain
  before shutdown.
- High 2 mesh pre-auth connection kill: mux stream-scoped structured Overloaded errors;
  legacy close behavior preserved.
- High 3 open_bi timeout: RPC timeouts wrap open/retry/exchange; initial connect uses
  connect_timeout.
- Medium 4 fallback predicate: only initial `IrohError::Connect`; pool-full/timeout/post-open
  never fallback; retry errors mapped to `Io`.
- Medium 5 credit retention: explicit `send.reset(0)` on writer/terminal/directory failures;
  client drop guard resets request send; stalled-reader test >1.25 MiB + credit reclaim test.
- Medium 6 bench defaults: overload retry/backoff with counters + default-args test.
- Medium 7 writer classification: typed `WriterOutcome`/`TerminalWrite`; deterministic
  stop/closed/failed mapping.
- Medium 8 legacy semantics: exact legacy handlers preserved; mux separate.
- Medium 9 pool stats/retry: `reused` flag, fresh-vs-reused retry, real replaced counts,
  empty-entry cleanup, generation-safe drop, closed flag/close_all race.
- Medium 10 test holes: added stream credit reset, active stream idle guard, pool concurrency/
  race/close_all/generation/open retry/fresh rejection tests, panic code 5, mux malformed
  sibling test, mesh mux pre-auth tests, bench delta join.
- Low 11 bench receipt: signed tokens equality, manifest verify_at, signer/chain checks.
- Low 12 per-IP cap: default 16→32 documented; per-stream IP capture.
- Low 13 loop errors: accept_bi Err break; all join sites inspect panics; cap None guard.
- Low 14 idle close: immediate close, no meaningless grace wait; idle metric server-initiated
  only.
- Low 15 timeout wording/truncation: client guard reset + mux stream-scoped read failures.
- Low 16 spec/doc text fixes.
- Follow-up Low/nits: bench worker JoinSet abort_all on first error; writer panic-notify guard +
  JoinError → writer_failed; per-connection consecutive malformed stream limit (8) closing
  connection; documented big-frame pre-auth structured-error edge; text fixes (`ConnectionPool
  Stats`, `IrohError`, test wording).


## Delivered record (2026-12-26)

- Commits:
  - `63e7dbc` feat(iroh): add multiplexed server streams with legacy ALPN compatibility
  - `3512496` feat(iroh): add bounded client connection pool with multiplexed RPCs and legacy fallback
  - `a506cfa` feat(gateway): accept stream_options and reject unsupported n
  - `2123eb4` feat(cli): add bench-net network benchmark with receipt verification
  - `9897431` docs: document M4-E-2 multiplexing, pool, benchmarks and streaming options
  - follow-up verification commit: records final CI run (this change)
- Review history: builder-check of the revised spec reported no High/Medium gaps (5 Low/nits folded in). Task 1 review: no High; 2 Medium (AbortOnDrop disarm before await; explicit resets on abandoned/panicking streams) + 8 Low fixed and re-confirmed "No findings". Task 2 review: no High/Medium; 6 Low (crate docs, Semaphore test gates, timing assertion, close_all rechecks + race tests, fallback/closed/full test gaps, mesh test wording) fixed and re-confirmed "No findings". Gateway review: no High/Medium; 2 Low (`n` > u32/negative exact-message/type handling; stream_options no-op read) fixed. CLI review: Medium (wall timer started after workers spawn) + 3 Low (warmup counters polluting measured retries, human output prompt/max_tokens, verification/retry-filter unit tests) fixed and re-confirmed "No findings".
- Final test evidence: `cargo test --workspace --locked` → **427 passed + 7 ignored** (M4-E-1 baseline 358 + 7; +69). iroh: 70 unit (incl. 12 pool, 4 client unit), 20 `multiplex`, 13 `pool`, 30 `mesh`, 15 `abuse`, 31 `transport`; gateway 15; CLI 19 unit + 2 `bench_net` integration + existing identity/mesh/revocation tests; other crates unchanged. Env-gated real tests: `tensornet-llama` 5/5 and `tensornet-iroh --test real_llama` 2/2 (public + mesh, now pooled mux) passed.
- Gates (before commits/docs): `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` all clean.
- CLI smokes: public two-process (mock B → real llama A over QUIC): B listed `mock-tiny` + `smollm2-135m-instruct-q4-k-m`, non-stream and SSE both returned `"The capital of France is Paris."` (8 completion tokens, 240 credits, `verified: true`), `n=2` rejected HTTP 400 exact message; SIGINT exited cleanly with no leftover llama-server. Private-mesh four-node (A real llama mesh, B bootstrapped to A, C/D bootstrapped only to B): B listed both models and served A's model non-stream + stream with verified receipts; C/D listed A's model via transitive mesh gossip; all four exited 0 with no leftover llama-server.
- Local `bench-net` loopback evidence (unoptimized dev build, localhost, 8 max tokens; local evidence only, no WAN claim): mock non-stream 20 req/conc 2/warmup 1 → wall 2802.861 ms, 7.136 req/s, latency min 0.447 / p50 0.776 / p95 4.857 / p99 5.394 / max 5.394 ms, 160 signed tokens, 57.085 tok/s, 22 overload rejections / 5 retried requests, directory 10.006 ms, pool opened 2 / reused 42 / open 2; mock stream 4 req/conc 2/warmup 1 → wall 3.143 ms, 1272.787 req/s, min 0.663 / p50 0.666 / p95 0.774 / p99 0.774 / max 0.774 ms, 32 signed tokens, 32 deltas, 10182.298 tok/s, directory 15.731 ms, pool opened 2 / reused 4; real SmolLM2 non-stream 3 req/conc 1/warmup 1 → wall 180.402 ms, 16.629 req/s, min 53.048 / p50 58.879 / p95 65.473 ms, 24 signed tokens, 133.036 tok/s, directory 10.102 ms, pool opened 2 / reused 3; real streaming 2 req/conc 1/warmup 1 → wall 81.809 ms, 24.447 req/s, min 40.205 / max 40.311 ms, 16 signed tokens, 14 deltas, 195.578 tok/s, pool opened 2 / reused 2.
- CI: docs commit `9897431` (covering feature commits `63e7dbc`, `3512496`, `a506cfa`, `2123eb4`) pushed to `origin/main`; GitHub Actions run `51877620735` (`main CI`: fmt, clippy, test, docs) completed **green** in 2m7s. Follow-up verification commit records this run.
