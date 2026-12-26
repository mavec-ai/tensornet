# M4-E-2 Connection Pooling, Benchmarks, Streaming Options — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add multiplexed persistent connections (new mux ALPNs + legacy fallback), a bounded client connection pool with stats, stream-scoped cancellation/reset semantics, `tensornet bench-net` with signed-receipt verification and overload retries, gateway `stream_options`/`n` handling, and local benchmark evidence — keeping existing wire frames and legacy ALPN behavior unchanged.

**Architecture:** `tensornet-iroh` adds six mux ALPN constants, a server mux connection loop (`JoinSet` stream tasks capped by `max_concurrent_streams` + QUIC bidi stream limit, `connection_idle_timeout`, per-stream handlers, `InferenceAccounting` guard, typed writer/terminal outcomes, explicit stream resets, legacy handlers untouched), and a bounded client `pool` module (`ConnectionPoolConfig`/`ConnectionPoolStats`, per `(NodeId, mux ALPN)` entries, RAII leases, lazy idle/LRU eviction, generation-safe invalidation, fail-closed full pool). `IrohClient` prefers mux ALPNs with RPC timeouts covering `open_bi`/retry/exchange and falls back unpooled to legacy ALPNs only on initial `IrohError::Connect`. Gateway validates `n` and accepts `stream_options`; CLI adds `bench-net` (workspace `tensornet-trust` dependency).

**Tech Stack:** Rust 1.96.1, edition 2024, iroh 1.7 (QuicTransportConfig/VarInt, SendStream::reset/stopped, JoinSet), tokio 1.55, serde, clap 4, existing workspace crates (`tensornet-trust` added to CLI). No new external crates.

**Spec:** `docs/superpowers/specs/2026-12-26-m4e2-connection-pooling-benchmarks-design.md`

## Global Constraints

- `#![forbid(unsafe_code)]`; no panics/unwraps on network input; fmt/clippy `-D warnings`; rustdoc `-D warnings`.
- Wire frames, legacy ALPNs, `RemoteErrorCode` unchanged. Legacy ALPN handlers preserve exact M4-E-1 behavior (pre-stream mesh gate, read/write failures close, `close_grace`). New mux ALPNs: `tensornet.directory.v2.mux`, `tensornet.infer.v2.mux`, `tensornet.infer.stream.v1.mux`, `tensornet.directory.mesh.v1.mux`, `tensornet.infer.mesh.v1.mux`, `tensornet.infer.stream.mesh.v1.mux`. App close codes: 1 protocol, 2 io timeout, 3 overloaded, 4 rate limited, 5 internal task failure.
- Server defaults: `max_concurrent_streams=16` (validate 1..=1024), `connection_idle_timeout=30s` (>0), QUIC server transport `max_concurrent_bidi_streams=streams`, `max_concurrent_uni_streams=0`; `AbuseConfig.max_connections_per_ip` default 16→32. Metrics snapshot adds `streams_active`, `streams_accepted_total`, `connections_idle_closed_total` (26 fields).
- Client defaults: `ConnectionPoolConfig { idle_timeout: 20s, max_connections: 64 }`; stats `ConnectionPoolStats { connections_open, connections_opened_total, connections_reused_total, connections_replaced_total, connections_evicted_total, pool_full_errors_total }`; `IrohClientConfig.pool`; `IrohClient::pool_stats()`.
- Mux failure scope: read/malformed/truncated/reset/timeout streams are stream-scoped (increment consecutive malformed counter, limit 8 → close protocol error; reset send/stop recv); structured Overloaded terminal for mesh pre-auth denial (`"too many in-flight mesh auth requests"` / `"mesh auth rate limit exceeded"`) without reading auth/request and without closing connection; legacy keeps close codes 3/4. Writer typed outcomes (`Send/Stopped/Failed/ConnectionClosed`) with `send.reset(0)` on failures/abandon; client drop guard resets send/stops recv unless completed.
- Accounting guard: `InferenceAccounting` wraps `AbortReservation` + metrics; settle methods set final classification once (response/write-failed/client-aborted); unsettled Drop marks reservation unpaid and counts aborted_by_client (or write_failed if timeout latched). Quiescent invariant `started == responses + aborted_by_client + write_failed` holds under abort/panic.
- Pool: reuse healthy connection when `leases>0 || idle < idle_timeout`; replace counts only actual taken connection; fresh `open_bi` failure never reconnects; reused only retries once; connect failure best-effort removes empty entry; Drop generation-safe; `closed` flag + `close_all` race safe; LRU eviction only idle/unleased/sole-Arc; full pool fails closed with `IrohError::Io("connection pool is full of active connections")`.
- Fallback predicate: only initial mux `pool.acquire` `IrohError::Connect` triggers legacy unpooled; `Timeout`, pool-full/closed `Io`, retry/post-open errors never fallback; directory v2 mux Connect → v2 legacy Connect → v1 legacy; legacy v2 post-connect errors no v1 downgrade.
- RPC timeout (`manifest_timeout`/`infer_timeout`) covers `open_bi`+retry+exchange; initial connect uses `connect_timeout`. No transparent retry of inference after request bytes sent.
- Gateway: accept `stream_options { include_usage: Option<bool> }` (usage always emitted), accept absent/n=1, reject n≠1 with 400 `invalid_request_error` message `"n must be 1 (multi-choice n>1 is not supported), got {n}"`.
- CLI `bench-net`: validation before bind; directory query + peer manifest/model selection; signed-receipt verification (`verify_chain`, signer==peer, manifest verify_at, digests, completion==accepted<=max_tokens); retries only `Overloaded` `"inference rate limit exceeded"`/`"too many in-flight requests"` with 50ms→500ms backoff within `infer_timeout`; JoinSet abort_all on first error; fields include latency p50/p95/p99, throughput, retries/overloads, signed tokens, deltas, directory_ms, pool stats; local-only evidence honestly labeled.
- Process: TDD (tests first/failing then implement); every commit preceded by fresh subagent review; before each commit run fmt/clippy/workspace tests/rustdoc; before final docs commit run env real tests, public + mesh CLI smokes, bench-net local run; push and monitor CI green; update spec/plan Delivered records.

## Review Focus

1. **Connection-loop lifecycle/accounting**: task panic/abort, connection close, idle close, bounded drain; `InferenceAccounting` exactly-once classification and abort-budget consumption; stream guard/gauge cleanup; malformed churn limit; no sibling leak.
2. **Mixed-version safety**: old M4-E-1 client → new server legacy ALPN unchanged; old server → new client Connect-only unpooled fallback, wire frames unchanged, directory v2→legacy v2→v1 ordering; pool-full/timeout/post-open never downgrade; raw legacy tests unchanged.
3. **Per-stream cancellation/reset**: `send.stopped` vs write timeout classification, typed writer/terminal outcomes, resets on failed/stopped/abandoned streams (credit reclaimed, sibling survives), client drop guard resets/stop on timeout/cancel, timeout covering queued `open_bi`, abort budget/metrics partition.
4. **Pool concurrency/bounds**: connect_lock single-flight, generation-safe Drop/invalidate, LRU eviction vs active leases, close_all vs in-flight connect, idle replace/reconnect, fresh vs reused retry, stats exactness.
5. **Bench/gateway correctness**: bench retries only overload backpressure and verifies signed tokens/digests/manifest; default args succeed against default serve; n validation and stream_options compatibility; no false WAN claims.

---

### Task 1: Server multiplexing, resource controls, metrics, accounting guard and tests

**Files:**
- Modify: `crates/tensornet-iroh/src/{lib.rs,endpoint.rs,server.rs,metrics.rs,abuse.rs}`
- Create: `crates/tensornet-iroh/tests/multiplex.rs`
- Modify config literals in `crates/tensornet-iroh/tests/{transport.rs,mesh.rs,abuse.rs,real_llama.rs}` and `crates/tensornet-iroh/src/{client.rs,server.rs}` tests as needed for new `IrohServerConfig` fields.

**Interfaces:**
- `lib.rs`: export six mux ALPN constants; `endpoint.rs`: `PUBLIC_ALPNS`/`MESH_ALPNS` updated; `bind_endpoint_with_alpns_and_transport(secret, options, alpns, Option<QuicTransportConfig>)` (existing `bind_endpoint_with_alpns` delegates with None).
- `endpoint.rs`: `IrohServerConfig { ..., pub max_concurrent_streams: usize, pub connection_idle_timeout: Duration }`; constants `DEFAULT_MAX_CONCURRENT_STREAMS=16`, `DEFAULT_CONNECTION_IDLE_TIMEOUT=30s`; defaults + validation (`1..=1024`, positive); `bind_legacy`/`bind_mesh` paths build `QuicTransportConfig::builder().max_concurrent_bidi_streams(VarInt::from_u32(streams as u32)).max_concurrent_uni_streams(VarInt::from_u32(0)).build()` and pass Some.
- `abuse.rs`: `DEFAULT_MAX_CONNECTIONS_PER_IP` 16→32 (defaults test update; docs later).
- `metrics.rs`: add `streams_active`, `streams_accepted_total`, `connections_idle_closed_total` snapshot fields + atomics; `ServerMetrics::begin_stream() -> StreamActivityGuard` (increments accepted+active; Drop decrements active); `bump` existing.
- `server.rs`: app code `APP_CLOSE_INTERNAL=5`; `MAX_MUX_MALFORMED_STREAMS=8`; `enum MuxProtocol { DirectoryV2, DirectoryMesh, Infer, InferStream }` (public v1 legacy only); handler structs gain `multiplex: bool`; routers register legacy + mux ALPNs; legacy `handle_*` methods preserve M4-E-1 behavior and add stream guard after accepted stream; new:
  - `serve_mux_connection(self: &Arc<Self>, connection, kind)` with JoinSet loop/drain/idle/panic rules from spec;
  - `handle_mux_stream(self: &Arc<Self> or &self, connection, remote, ip, kind, send, recv, malformed_counter: Arc<AtomicUsize>)`;
  - `InferenceAccounting` (settle methods + Drop) in server.rs or metrics.rs; `mux` non-stream/stream handlers; `run_infer_mux_cancellable(connection, &send, request)`;
  - `enum WriterOutcome { Send(SendStream), Stopped(SendStream), Failed(SendStream), ConnectionClosed }` (or equivalent owning send to reset/return), `enum TerminalWrite { Written, Stopped, Failed }`; writer panic-notify guard + `AbortOnDrop`; `write_mux_terminal`; directory mux write helper racing stopped/timeout and resetting send on failure;
  - mesh mux pre-auth gate helper returns gate verdict; on denial write structured `Overloaded` terminal (`"too many in-flight mesh auth requests"` / `"mesh auth rate limit exceeded"`) via `MeshDirectoryMessage::Error` or `WireFrame::Error(None, Overloaded, msg)`, metrics same, drop/stop stream, no connection close; legacy gate unchanged;
  - per-stream IP `connection_ip(&connection)` captured at stream accept; malformed counter increments on read/decode failure, resets on decoded request/auth, reaching 8 closes connection protocol error;
  - `admit_connection` unchanged; legacy `finish_connection` unchanged; mux idle closes immediate `0/"idle"` + bumps `connections_idle_closed_total`.
- Existing server tests `offline_config` defaults fine; test helpers add new fields (`max_concurrent_streams`, `connection_idle_timeout`), client test config untouched until Task 2.

**Steps:**
- [x] **Step 1: Write failing unit tests** in `endpoint.rs` (new config validation/defaults), `metrics.rs` (26 fields, serialize, stream guard active/accepted), `server.rs`/accounting unit tests (`InferenceAccounting` settle/drop paths consume/refund/classify; TerminalWrite/WriterOutcome tests if pure), `abuse.rs` default 32.
- [x] **Step 2: Write failing raw integration tests** in new `tests/multiplex.rs` using mux ALPN constants (helpers raw endpoint/server start like abuse.rs):
  1. mux inference sequential + concurrent on one connection (metrics counts/gauges);
  2. mux streaming multiple streams + idle close (`connections_idle_closed_total==1`, peer closed), plus active long stream prevents idle close and timer restarts after completion (short idle + blocking service);
  3. backpressure `max_concurrent_streams=1` (second `open_bi` pending until release; both complete; streams_active ≤1; accepted=2);
  4. malformed/truncated/reset stream is stream-scoped, blocked sibling completes, gauges 0; 8 consecutive malformed close connection + sibling accounting aborted/budget consumed;
  5. service panic closes connection code 5 (`inference_active/streams_active` 0, connection closed; server healthy); blocked sibling accounting guard settles on connection close/panic;
  6. stalled-reader streaming write timeout: custom service emits >1.25 MiB (e.g., 40×64 KiB), io_timeout 200ms, raw client never reads/stops; writer times out, resets, service dropped promptly, `write_failed=1`, `aborted=0`, budget consumed; same connection completes later valid stream (credit reclaimed);
  7. mux stream cancel (`recv.stop`) for streaming + non-stream hangs service: `aborted_by_client=1`, `write_failed=0`, service dropped, sibling survives, budget consumed, connection usable;
  8. mesh mux pre-auth gate structured errors: concurrent streams beyond per-peer mesh_auth concurrency / rate get Overloaded terminal errors only on offending streams; siblings complete; connection stays; metrics attempts/rate/overloaded; legacy raw mesh pre-auth behavior still closes connection (existing tests unchanged); mux mesh valid multi-stream works with auth per stream;
  9. legacy ALPN single-stream compatibility: legacy connection closes after response within close_grace if client stays open; legacy raw tests pass; mux/public-mesh ALPN isolation (mesh rejects public mux, public rejects mesh mux).
- [x] **Step 3: Run tests red** (`cargo test -p tensornet-iroh --lib` / `--test multiplex`) confirm failures/missing APIs.
- [x] **Step 4: Implement** constants/endpoint/transport/metrics/abuse default, legacy instrumentation, mux loop/handlers/accounting/writer/terminal/reset/pre-auth/churn; update config literals and tests expectations only where new fields/default 32 require.
- [x] **Step 5: Full gates** fmt, clippy `-D warnings`, workspace tests `--locked`, rustdoc `-D warnings`; confirm legacy suites unchanged + new mux tests green.
- [x] **Step 6: Fresh subagent review; fix findings/reconfirm; commit** `feat(iroh): add multiplexed server streams with legacy ALPN compatibility`.

---

### Task 2: Client connection pool, multiplexed RPC routing, legacy fallback and cancellation tests

**Files:**
- Create: `crates/tensornet-iroh/src/pool.rs`
- Modify: `crates/tensornet-iroh/src/{lib.rs,client.rs,endpoint.rs}` (IrohClientConfig.pool, exports, client flows)
- Modify: `crates/tensornet-iroh/tests/{transport.rs,mesh.rs,abuse.rs,real_llama.rs,multiplex.rs}` (pool config literals + pooled expectations/adaptations)
- Create: `crates/tensornet-iroh/tests/pool.rs`

**Interfaces:**
- `pool.rs` public: `ConnectionPoolConfig { idle_timeout, max_connections }` Default (20s,64) + crate validate; constants; `ConnectionPoolStats` six fields Copy/Debug/Default/PartialEq/Eq/Serialize; `ConnectionPool` internal Arc (`new(endpoint, connect_timeout, config)`, `acquire(node, addr, alpn) -> Result<PoolLease, IrohError>`, `invalidate(&lease)`, `close_all()`, `connect_unpooled(addr, alpn)`, `stats()`); `PoolLease { connection(), reused }`; pool error messages exact from spec; closed flag/AtomicBool; generation/lease rules; empty-entry cleanup; LRU eviction eligibility.
- `endpoint.rs`: `IrohClientConfig` adds `pub pool: ConnectionPoolConfig`; Default/validate; lib re-exports config/stats/constants.
- `client.rs`: `IrohClient { ..., pool: Arc<ConnectionPool> }` built in bind/bind_mesh_with_cache; `pool_stats()`; `close()` calls close_all then endpoint close; `open_mux_stream`/retry/timeout; `ClientStreamGuard`; shared exchange helpers; directory/mesh/inference/stream mux routing with exact timeout/fallback predicates; legacy unpooled helpers; no connection closes after RPC; error strings preserved.
- Existing `IrohClientConfig` literals add `pool: ConnectionPoolConfig::default()`.

**Steps:**
- [x] **Step 1: Write failing pool unit tests + `tests/pool.rs` integration tests** per spec tests 10–16:
  - pool config/stats unit; raw-endpoint pool tests: concurrent acquire same key one opened/one reused; stale-generation lease drop preserves new connection; close_all while active/connect in-flight returns closed error/no orphan; eviction vs lease-drop; failed connect removes empty entry + no replaced/evict bump; reused open retry success/message; fresh open failure no reconnect.
  - client reuse across directory/infer/stream (server accepted 3, stats opened/reused/open, close→0);
  - concurrent multiplexing one connection with two blocking streams;
  - server idle close → poll `connections_open==0` after server idle_closed → reconnect (opened2, accepted2);
  - client lazy idle replace (replaced1, opened2, old released);
  - pool max1 eviction idle + active full closed error/no legacy probe/pool_full count + retry after release;
  - RPC timeout covers queued open_bi at server max streams1 (short infer_timeout times out, connection stays, retry after release);
  - legacy fallback: raw legacy-only inference server two sequential requests unpooled connection counter2; legacy stream fallback; connect-timeout blackhole no double attempt; post-mux-connect error no downgrade; raw legacy directory/mesh existing tests; pool full does not fallback;
  - mux mesh pre-auth structured error via client directory/infer; mux client timeout/cancel sibling survives.
- [x] **Step 2: Update existing integration tests** for client mux behavior only where required: load-style waits inference_active 0 then client.close→connections 0; any metrics connection counts affected by reuse/pool; mesh auth rate test mux error message; legacy raw tests must remain unchanged/passing.
- [x] **Step 3: Run failing tests red** then implement pool + client routing/fallback/guards; fix compile/config literals.
- [x] **Step 4: Full gates** fmt/clippy/workspace tests/rustdoc; fix timing/CI-safety (poll metrics 20s deadlines, generous timeouts, no tight refill windows).
- [x] **Step 5: Fresh subagent review; fix/reconfirm; commit** `feat(iroh): add bounded client connection pool with multiplexed RPCs and legacy fallback`.

---

### Task 3: Gateway stream_options/n validation and CLI bench-net

**Files:**
- Modify: `crates/tensornet-gateway/src/lib.rs` (+ tests inline)
- Modify: `crates/tensornet-cli/src/main.rs`, `crates/tensornet-cli/Cargo.toml` (+ Cargo.lock for CLI dep/package), create `crates/tensornet-cli/tests/bench_net.rs`

**Interfaces:**
- Gateway `StreamOptions { include_usage: Option<bool> }`, request fields `stream_options`, `n`; validation `n != 1` → 400 exact message; stream_options accepted either value; tests SSE include_usage true/false, n=1/0/2 stream+non-stream, malformed type 400.
- CLI `BenchNetArgs` clap Args + `Command::BenchNet(BenchNetArgs)`; validation helper; percentile helper; `run_bench_net` with timing/retries/verification/output; workspace `tensornet-trust` dependency; use `IrohClient::pool_stats`, `decode_peer_ticket`, `SecretKey::generate`, `EndpointOptions`, `IrohClientConfig`.
- Verification function checks request id, single receipt `verify_chain(expected_layers=model.layers)`, signer==peer, manifest verify_at now, model/engine/input/output digests, completion==accepted<=max_tokens.
- Retry loop only Overloaded rate/in-flight messages, backoff 50ms*2^attempt cap500 respecting per-request deadline 150s, counters; JoinSet worker error abort_all; delta drain joined; client close always.
- Integration test `cli/tests/bench_net.rs` starts mock `serve --p2p --p2p-offline`, runs default-ish non-stream (requests20 concurrency2 warmup1 json) + streaming (requests4 concurrency2 warmup1 stream json), verifies JSON/pool stats/exit0/cleanup; validation unit tests.

**Steps:**
- [x] **Step 1: Write failing gateway tests** (stream_options/n) and CLI unit tests (parse/validation/percentile/verification helper) + integration test bench_net.
- [x] **Step 2: Implement gateway changes**; run tests; commit group gateway after review/gates: `feat(gateway): accept stream_options and reject unsupported n`.
- [x] **Step 3: Implement CLI bench-net** + Cargo dependency/lock; run unit+integration tests; fix any retry/count/output issues; run local benchmark smoke against mock node (record numbers).
- [x] **Step 4: Full gates** fmt/clippy/workspace tests/rustdoc.
- [x] **Step 5: Fresh subagent review; fix/reconfirm; commit** `feat(cli): add bench-net network benchmark with receipt verification`.

---

### Task 4: Documentation, real tests, CLI smokes, benchmark evidence, final CI

**Files:**
- Modify: `README.md`, `docs/{architecture.md,protocol.md,threat-model.md,roadmap.md}`
- Modify spec/plan: delivered status + Delivered record.

Deliverables:
- README status M4-E-2, table rows, quickstart `bench-net`, evidence (pool/mux tests, local bench numbers), residuals (lazy pool idle, legacy fallback probe, no WAN measured, n>1 rejected, per-IP cap tuning, multi-mesh research deferred).
- Architecture M4-E-2 section (mux ALPNs, legacy vs mux loop, accounting guard, stream resets/cancel, pool, stats, tuning, multi-mesh research), threading/state, extension table.
- Protocol mux ALPNs/per-stream RPC/close codes 1–5/mesh pre-auth messages/stream failure scope/client pool fallback/timeouts table/gateway stream_options+n; open items M4-E-2 removed (M5/M6 remain).
- Threat model mitigations 69+ (mux stream caps/idle/malformed churn limit/credit reset, structured pre-auth, accounting guard, pool bounds/fail-closed/generation/close_all, legacy fallback, bench verification) + updated residuals (pool idle lazy/connections_open, no WAN evidence, n>1 rejected, per-IP cap 32/NAT tuning, mux malformed stream scoped, big-frame pre-auth edge, multi-mesh research).
- Roadmap M4-E-2 done (deliverables/tests/evidence/bench numbers/deferrals), M5 next, M6; multi-mesh research note; update current totals.
- Spec/plan Delivered record: commits, exact test counts, real tests 5/5 llama + 2/2 iroh real_llama, public two-process + mesh four-node smokes, bench-net local non-stream/stream numbers, CI runs green (recorded in the follow-up verification commit after push).

Steps:
- [x] **Step 1: Docs update** consistent with code/defaults/tests; multi-mesh note; no stale “no pooling” claims.
- [x] **Step 2: Full gates**: fmt, clippy `-D warnings`, workspace tests `--locked` (record counts), rustdoc `-D warnings`.
- [x] **Step 3: Env real tests**: llama 5/5; iroh real_llama 2/2 (public+mesh now mux pooled streaming/non-stream).
- [x] **Step 4: CLI smokes + local bench**: public P2P two-process smoke; private-mesh four-node smoke; `bench-net` mock node non-stream/stream with concurrency >1 (retries if needed) and real llama node small run; record honest local numbers/no leftovers.
- [x] **Step 5: Docs review/gates/review/commit** `docs: document M4-E-2 multiplexing, pool, benchmarks and streaming options`; push; monitor CI until green; confirm `git status` clean. (Docs commit `9897431`; GitHub Actions run `51877620735` green in 2m7s; verified clean in follow-up commit.)


---

## Delivered record (2026-12-26)

- Tasks 1–4 implemented and committed:
  - `63e7dbc` server multiplexing + legacy ALPN preservation + metrics/config + 20 multiplex tests (review: 2 Medium + 8 Low fixed, re-confirmed No findings)
  - `3512496` bounded client pool + mux RPC routing/fallback + 12 pool unit/4 client unit/13 pool integration tests + mesh legacy/closed-pool tests (review: 6 Low fixed, re-confirmed No findings)
  - `a506cfa` gateway `stream_options`/`n` + tests (review: 2 Low fixed)
  - `2123eb4` CLI `bench-net` + 19 unit + 2 integration tests (review: Medium wall timer + 3 Low fixed, re-confirmed No findings)
  - docs commit: README/architecture/protocol/threat-model/roadmap + spec/plan Delivered record
- Final gates: fmt, clippy `-D warnings`, workspace tests `--locked` (**427 passed + 7 ignored**), rustdoc `-D warnings` clean; subagent review before every commit.
- Real env tests: llama 5/5; iroh `real_llama` 2/2 (public + mesh, pooled mux).
- CLI smokes: public two-process (non-stream + SSE verified Paris answer, n=2 HTTP 400, clean exit); private-mesh four-node (A real llama, B peer A, C/D peer B-only gossip lists A model; B routes A non-stream + stream; clean exits, no leftover llama-server).
- Local `bench-net` evidence (unoptimized dev build, localhost, not WAN): see spec Delivered record (mock non-stream 20 req/conc 2/warmup 1 with 22 overload rejections / 5 retries; mock stream; real SmolLM2 non-stream/stream numbers).
- CI: docs commit `9897431` pushed; GitHub Actions run `51877620735` (`fmt, clippy, test, docs`) green in 2m7s; this follow-up verification commit records the run and confirms the clean tree.
