# Roadmap

## M0 — workspace and quality gates (done)

Rust workspace (edition 2024, rustc 1.96.1), Apache-2.0 license, `#![forbid(unsafe_code)]`,
fmt/clippy/test/doc gates, CI workflow.

## M1 — trust primitives (done)

- `tensornet-core`: IDs, device/model profiles, receipt body, canonical postcard codec,
  trailing-byte rejection.
- `tensornet-crypto`: Ed25519 identity, BLAKE3 digests with domain separation, signed receipts.
- `tensornet-trust`: receipt-chain verification (signatures, request binding, chunk/layer
  linkage, digest chain, coverage), audit selector.
- `tensornet-ledger`: credits, one-time starter grant, atomic work settlement, locked stake,
  burning slashes, append-only journal.
- `tensornet-sched`: fit-first best-fit whole-model ranking.

## M2 — local swarm, gateway, CLI (done)

- `tensornet-engine`: `Engine` trait + deterministic `MockEngine`.
- `tensornet-net`: `Directory`/`NodeTransport`/`NodeService` traits + in-process loopback with
  wire-codec round trips.
- `tensornet-node`: `Worker` (signs receipts), `Coordinator` (fit-first placement, receipt and
  digest verification, no-overbilling check, atomic settlement, audit lottery), `LocalSwarm`.
- `tensornet-gateway`: `/health`, `/v1/models`, `/v1/chat/completions` (JSON + SSE), OpenAI
  error shape and status mapping.
- `tensornet-cli`: `tensornet demo [--json]`, `tensornet serve --addr`.
- Protocol refactor: requests carry `messages` (validated), receipts bind the canonical
  messages digest under `tensornet.messages.v1`.

## M3 — real engine worker (done)

- `tensornet-llama` crate:
  - bounded GGUF v2/v3 metadata parser + streaming BLAKE3 scanner (`gguf`), with unit tests
    for valid metadata, per-layer KV-head arrays, hostile/truncated inputs, and changed bytes;
  - content-addressed `ModelManifest` (format 1) pinning file digest, size, architecture,
    layers, `weights_mb`, `kv_kb_per_token`; id/file-name validation; JSON codec; `verify_file`;
  - minimal HTTP/1.1 client over Unix domain socket (Content-Length + chunked decoding,
    bounded headers/body, malformed-response rejection);
  - `LlamaServerEngine` implementing `Engine`: private `0700` runtime dir, Unix-socket-only
    `llama-server` (`--no-webui --parallel 1 --alias ... --ctx-size ... --threads ...`),
    scrubbed environment (`env_clear`, private HOME/TMPDIR/cwd), startup health polling,
    startup/request timeouts, log-tail error reports, serialized requests, one crash restart,
    orphan-killing watchdog on parent SIGKILL/crash, and engine digest from the binary BLAKE3
    plus ctx/threads.
- Deterministic greedy decoding (`temperature 0`, `top_k 1`, seed 0, `cache_prompt: false`)
  verified identical across repeated calls, after backend crash/restart, and against
  `llama-completion` on SmolLM2-135M-Instruct-Q4_K_M (greedy output
  `"The capital of France is Paris."`).
- `tensornet-node`: `build_swarm_with_engine` over any `Arc<dyn Engine>`;
  `detected_device_profile`; `NoModelsOffered` mapped through node/gateway.
- `tensornet-cli`: `demo`/`serve --model <gguf>` with real tok/s output; graceful Ctrl-C
  shutdown that stops the child and removes the runtime dir; `bench` subcommand (median,
  aggregate, per-run tok/s, JSON, greedy determinism check).
- Env-gated real test suite (llama-server + GGUF): greedy determinism/reference comparison,
  manifest rescan/verify, backend death restart, tok/s benchmark, startup failure log tail.
- Docs updated: architecture (supervision details, trust boundary), protocol (digest/manifest
  definitions), threat model (M3 mitigations and gaps), README.

Deferred honestly during M3:

- OS syscall sandbox and resource limits for llama-server (seccomp/Landlock/sandbox-exec,
  cgroups/rlimits) → **M6**. M3 has process isolation, env scrub, `0700` socket dir, timeouts,
  and watchdog only.
- True token-by-token gateway SSE from the engine → **M4-C**. M3 SSE word-splits the fully
  generated, verified text.
- Model artifact distribution/provenance and deep scanning → **M6** (signed node-manifest distribution landed in M4-B).

## M4 — real P2P transport

### M4-A — identity, signed manifests, wire contract v2 (done)

- `tensornet-core`: shared message limits (64 messages, 256 KiB/message, 1 MiB total),
  shared `validate_model_id`, and validating `RequestId` deserialization + `validate`.
- `tensornet-identity`: 38-byte `TNID` v1 key files generated in-crate with `getrandom`,
  atomic hard-link creation, `0600` file modes, owner/private-parent checks,
  `O_NOFOLLOW`/`O_NONBLOCK` + `dev`/`ino` TOCTOU guard, concurrent `load_or_create`
  convergence, no seed leakage.
- `tensornet-net::manifest`: schema-1 `NodeManifest` + `SignedNodeManifest` under
  `tensornet.manifest.v1` with TTL (`<= 7 days`, default 24 h) and clock-skew (`5 min`)
  validation; `LocalNetwork::register` verifies before insert; `Directory` returns signed
  manifests; coordinator filters invalid/tampered/expired entries before selection.
- `tensornet-net::wire`: framed version 2 contract (big-endian length prefix + version +
  postcard body) with Request/Response/Error/StreamChunk bodies, hard limits checked before
  allocation, strict field validation, remote-error sanitization, async `read_frame`/
  `write_frame` over generic `AsyncRead`/`AsyncWrite`; `LocalNetwork` round-trips request,
  response, and error frames.
- `tensornet-node`: `Worker::signed_manifest`, `verified_manifests_at` coordinator filter,
  `build_swarm_with_identities` / `build_swarm_with_worker_identity`.
- `tensornet-cli`: `demo`/`serve --identity-key <path>` for a persistent worker identity
  (client identity stays ephemeral); actionable key-file error help.
- Tests: manifest signing/expiry/tamper/skew, hostile wire frames and allocation bounds,
  identity permissions/symlinks/shared parents/concurrency, malicious directory filtering,
  automated CLI `--identity-key` integration test (`demo_identity_key_is_stable_and_private`)
  and real llama.cpp regression.

### M4-B — iroh/QUIC transport (done)

- `tensornet-identity`: `NodeKey`/`TransportSecret` bind the same Ed25519 seed to the transport
  endpoint; `Zeroizing` buffers + redacted Debug (`zeroize` 1.9.2, already transitive); existing
  `load`/`create`/`load_or_create` APIs and 38-byte TNID v1 format unchanged.
- `tensornet-net`: `ManifestSource` trait; `tensornet-node` implements it for `Worker` (fresh
  manifest per request), exposes `LocalSwarm.worker`, and adds `build_coordinator` /
  `build_coordinator_from`.
- New `tensornet-iroh` crate (iroh 1.7.0, `default-features = false`, `features = ["tls-ring"]`,
  workspace `rust-version` 1.91):
  - `IrohNode`: iroh `Router` on `tensornet.infer.v2` (wire v2 frames) and
    `tensornet.directory.v1`; start-time manifest/endpoint identity binding check; inference
    handler with `io_timeout`, `request_timeout`, `close_grace`, global + per-peer RAII
    limiter (`Overloaded`), sanitized error mapping, safe malformed-stream handling; directory
    handler serving validated fresh signed manifests; clean `shutdown`.
  - `IrohClient`: implements `Directory` + `NodeTransport`; single `peers` map
    (bootstraps + `add_peer`) for directory and dialing; concurrent bootstrap queries with
    per-query timeouts, signature/validity/own-manifest verification, invalid-extra dropping,
    dedupe by latest issue, unreachable bootstrap skip; inference over one QUIC connection per
    RPC with request-id match, error mapping, connect/infer timeouts.
  - Directory protocol v1 codec (256 KiB cap, <=64 manifests, 64-byte signatures, sanitized
    remote errors, hostile length/EOF tests); peer tickets (`tensornet-peer-v1:` + hex
    postcard `EndpointAddr`, 8 KiB cap).
  - `EndpointOptions`: online N0 relays/DNS/Pkarr (waits `endpoint.online()` up to 15 s) and
    `offline_direct()` (relays disabled, no discovery, no online wait); optional bind_addr.
- `tensornet-cli`: `serve --p2p [--p2p-offline] [--p2p-bind <addr>] [--peer <ticket>]...`;
  loads/creates `NodeKey`, starts `IrohNode` + `IrohClient` (self-bootstrap + peers), gateway
  coordinator via `build_coordinator_from`, prints copyable ticket, actionable iroh error help,
  clean Ctrl-C shutdown of client/router/worker/llama-server. Non-P2P behavior unchanged.
- Tests: 15 unit tests in `tensornet-iroh` (directory frames, tickets, limiter, config, key
  derivation/identity binding, start mismatch, wire I/O error mapping); 13 localhost QUIC
  integration tests (manifest exchange, end-to-end receipt verification + settlement, tampered
  output rejection, remote error + fallback, overload, server/client timeouts, directory
  straggler grace + overall timeout, delayed healthy bootstrap, malformed streams, malicious
  directory responses, multiple bootstraps + `add_peer`, raw wrong request id); env-gated real
  llama.cpp over QUIC test; two-process CLI P2P smoke (mock node B requested real SmolLM2 model
  on node A over QUIC, verified, cost 240, clean shutdown).

Deferred honestly during M4-B:

- Manifest gossip, sequence/freshness rules, revocation → **M4-D-1** (delivered);
  invitations/private meshes and mesh-authority revocation → **M4-D-2**.
- Token-by-token streaming + `StreamChunk` transport flow → **M4-C** (delivered); connection
  pooling/reuse → **M4-E/M6**.
- GGUF artifact download/provenance verification → **M6** (signed node manifests carry model
  digests, verified before use and bound into receipts).
- Per-IP/per-key token-bucket rate limits, max connection caps, directory concurrency caps →
  **M4-E/M6**. Relay metadata visibility and bootstrap eclipse remain open risks.

### M4-C — true streaming with verification at completion (done)

- `tensornet-engine`: `Engine::generate_stream` with bounded `DeltaSender` channel (capacity 64)
  and default full-output fallback; `MockEngine` streams deterministic word deltas;
  `LlamaServerEngine` streams from llama-server (`stream: true`,
  `stream_options: {"include_usage": true}`), incrementally parses chunked/Content-Length/
  close-delimited HTTP and SSE (`data:` events, comments, multi-line data, EOF dispatch),
  requires `[DONE]` + usage, accumulates final text `<= 2 MiB`, forwards `<= 64 KiB` deltas,
  bounds lines/headers/body, retries once only on transport/5xx/timeout before any delta, and
  stops/drops the HTTP stream when the consumer closes.
- `tensornet-llama::http`: incremental `StreamingBody` reader (chunked with extensions/trailers,
  Content-Length, close-delimited, 64 KiB headers, 16 MiB decoded body, 1 KiB chunk-size lines,
  CRLF/UTF-8/truncation checks) + `open_json_stream`.
- `tensornet-net`: `DeltaSender`, `STREAM_CHANNEL_CAPACITY`, `split_text_chunks`; default
  `NodeService::infer_stream`/`NodeTransport::infer_stream` fallbacks that split full output
  into `<= MAX_CHUNK_BYTES` chunks; `LocalNetwork::infer_stream` round-trips every chunk through
  `StreamChunk` wire v2 frames and propagates consumer-disconnect errors.
- `tensornet-node`: `Worker::handle_infer_stream` shares validation/input-digest/receipt logic
  (receipt binds assembled output + final completion tokens); `Coordinator::prepare_chat`
  (`PreparedChat::request_id`, no worker RPC) + `chat_prepared` + `chat_stream` /
  `chat_prepared_stream`: tentative deltas, zero-delta fallback only, no fallback after any
  delta emitted, verification/settlement/audit only after terminal receipt, consumer
  disconnect cancels without settlement, zero-token streams work.
- `tensornet-iroh`: new ALPN `tensornet.infer.stream.v1` (wire v2 schema unchanged) served by
  `IrohNode` (limiter permit held for the whole stream, writer task, `io_timeout` per
  chunk/terminal, `request_timeout`, terminal error mapping, connection close on write failure)
  and consumed by `IrohClient` (request-id/non-empty/cumulative 2 MiB/assembled==output checks,
  ALPN rejection is an ordinary failed attempt with no silent non-stream downgrade,
  cancellation via `deltas.closed()`/connection close).
- `tensornet-gateway`: preflight (`prepare_chat`) errors keep HTTP status before SSE; SSE is
  incremental (role chunk, content chunks as produced, final finish chunk with
  `finish_reason: "stop"`, `usage`, `x_tensornet` only after verification + settlement, then
  `[DONE]`); mid-stream failure emits one SSE error event and ends without finish chunk or
  `[DONE]`; dropping the response stream cancels generation and suppresses settlement.
- Tests: engine mock/default/cancel; llama HTTP streaming/hostile framing + SSE parser caps +
  engine stream error/cancel cases; worker/local/coordinator streaming, fallback/no-fallback,
  verification failure/no settlement, cancellation, zero-token; iroh streaming end-to-end,
  >64 KiB fallback chunking, raw protocol violations/EOF/empty chunk/oversized output, wrong
  frame kind, overload, server timeout, cancellation permit release, old-peer ALPN rejection +
  non-stream interop, tampered streaming output; gateway incremental gated-engine delivery,
  preflight HTTP errors, verified final metadata, verification-error SSE event/no `[DONE]`,
  client disconnect cancellation; env-gated real llama streaming (deltas match non-stream and
  reference; 7 token deltas over iroh) and two-process CLI P2P SSE smoke (mock B gateway
  routed real SmolLM2 from node A over QUIC as incremental SSE events, verified, cost 240,
  clean shutdown).
- Gates at delivery: fmt, clippy `-D warnings`, 212 workspace tests passing + 6 env-gated real
  tests (all run and passing), rustdoc `-D warnings`, CLI P2P SSE smoke clean.

Deferred honestly during M4-C:

- Connection pooling/reuse (still one QUIC connection per RPC) → **M4-E/M6**.
- No SSE `stream_options` handling for clients, no `n>1` streaming, and CLI `demo`/`bench`
  still use full responses.
- Streaming to an M4-B peer fails that attempt (no silent downgrade); non-streaming interop
  remains.
- Chunks before the final verified chunk are tentative/unverified; there is no per-token proof
  or cross-node mixing (one worker per stream); audit replay/tolerances → **M5/M6**.
- No WAN/scale streaming benchmark.

### M4-D-1 — directory freshness, revocation and bounded gossip (done)

- `tensornet-net::revocation`: schema-1 self-revocation record (`tensornet.revocation.v1`,
  reasons retired/compromised/superseded, permanent, 5 min skew, 64-byte Ed25519 signature),
  `RevocationError`, structural/tamper/skew/codec tests.
- `tensornet-net::directory`: `DirectoryView`, `ObserveOutcome`, bounded `DirectoryCache`
  (64 remote manifests + 64 remote revocations plus first-wins pinned own manifest and
  revocation slots). Signed `issued_unix_ms` is the monotonic freshness
  sequence: stale rejection across queries, deterministic equal-issue signature tie-break,
  expiry pruning/capacity, canonical revocation merge, revocation removes/blocks manifests,
  revocations-before-manifests merge with same-merge capacity anti-resurrection,
  `verified_manifests_at(now)` filtering. `Directory` gains default `directory_view()`;
  `LocalNetwork` gains `revoke()`/`revocations()`, filters revoked manifests, rejects direct
  inference to revoked nodes; `NetError::InvalidRevocation`.
- `tensornet-iroh`: ALPN `tensornet.directory.v2` + versioned frame codec reused with v1,
  `DirectoryMessageV2::{SyncRequest,SyncResponse,Error}` (64/64 caps, 256 KiB packing via
  `pack_directory_view` with required own record first, revocations prioritized, deterministic
  NodeId order); `tensornet-revoke-v1:` token codec (4 KiB cap); `IrohError::Revocation`.
  `IrohNode::start_with_revocations` validates/seeds revocations and rejects own-identity
  revocation; `NodeState` cache-backed v2 sync handler and v1 compatibility handler;
  runtime self-revocation drops own-manifest serving (v2 requires/serves its own revocation
  while relaying other cached non-revoked manifests; v1 errors) and rejects inference
  (non-stream + stream) with `HandlerFailed("node identity is revoked")`.
  `IrohClient` keeps a query-crossing `DirectoryCache`, offers packed caches in v2 sync,
  requires responder's own valid manifest or revocation, falls back to v1 only on v2 connect
  failure (legacy own-manifest rule preserved), `add_revocation`, and refuses known-revoked
  targets.
- `tensornet-node`: `Coordinator::models`/`prepare_chat` consume `directory_view()` +
  `verified_manifests_at(now)`, excluding revoked nodes before model/conflict/placement/preauth.
- `tensornet-cli`: `tensornet revoke --identity-key <path> [--reason
  retired|compromised|superseded]` (existing key only, prints token/node/reason without
  modifying key) and `serve --p2p --revocation <token>` (repeatable, requires `--p2p`,
  decoded/verified before binding, seeded on both node and client, banner count).
- Tests: net 53; iroh 21 unit + 31 localhost QUIC + 1 ignored real llama; node 31; CLI 10
  unit + identity-key + revoke integration; workspace 256 passed + 6 ignored real tests (all
  run and passing). New coverage: revocation signing/tamper/future/canonical merge; freshness,
  deterministic tie-break, capacity/expiry, pinned own manifest/revocation slots and hostile
  crowding; v2 codec/hostile/caps/packing; v2 sync, transitive gossip, per-record server
  rejection, revocation propagation and runtime self-revocation fail-closed (non-stream and
  stream); startup rejection (>64/future/tampered/self); anti-rollback across queries; hostile
  v2 responses; client cache validation/cap; v1 fallback and new-node v1 compatibility;
  coordinator revoked filtering; CLI token and self-revocation preflight.
- Multi-process (four-node) CLI smoke: node C bootstrapped only to B discovered A's real
  SmolLM2 model via B's gossip cache; a `tensornet revoke` token on node D filtered A (D
  `/v1/models` only `mock-tiny`, chat for A's model HTTP 404 `model_not_found`); A observed
  its own revocation (its own model disappeared from its gateway while another gossiped
  manifest remained); all nodes exited 0 with no leftover llama-server.
- Gates at delivery: fmt, clippy `-D warnings`, workspace tests, rustdoc `-D warnings`,
  env-gated real tests, CLI smoke all clean.

Deferred honestly during M4-D-1:

- Invitations/private meshes, mesh-scoped directory filtering, admission control, and
  mesh-authority revocation → **M4-D-2**.
- Persisted anti-rollback floors and revocation lists (in-memory per process; restarts forget
  until re-gossip/re-seed) → **M6 persistence**.
- Self-revocation authority limits: a compromised key cannot be revoked by a third party
  until mesh authority/device-bound keystore (M4-D-2/M6).
- Bounded 64/64 caches: new remote entries at capacity are refused; valid revocations that
  cannot be stored block same-merge resurrection but can be forgotten after the merge, and
  self-revocation spam can crowd the remote revocation cache; `add_revocation`/startup report
  capacity errors. A server pins its own identity so its own manifest cannot be evicted by
  hostile manifest crowding and its own revocation is never crowded out (still packed within
  64 manifests/revocations per wire message); no per-key/global quotas yet (M4-E/M6).
  Expired-manifest pruning under mixed TTLs can drop a remote issue floor (see threat model).
- Gossip carries manifests/revocations only (no dial addresses; offline direct discovery still
  needs tickets), single request/response per configured peer per query, no recursive fan-out,
  old v1 peers neither understand nor propagate revocations; no full eclipse/Sybil resistance.
- Connection pooling/reuse, token-bucket/connection/directory concurrency caps, and streaming
  abort budgets remain **M4-E/M6**.

### M4-D-2 — invitations and private meshes (next)

- Signed capability invites (mesh id/root, expiry, nonce/use rules), admission control at
  `IrohNode`/directory, mesh-scoped directory filtering and membership views.
- Mesh-authority revocation for members/invites (beyond self-revocation), revocation
  propagation scoped to the mesh, CLI/config for private mesh operation and tests for replay/
  expiry/revocation/cross-mesh isolation.
- Wire/directory protocol versioning decisions for mesh records; keep public M4-D-1 interop.

### M4-E — transport hardening and abuse controls (planned)

- Per-IP/per-key token buckets, max connection caps, directory request concurrency caps, and
  streaming abort/unpaid-work budgets; persisted anti-rollback and revocation state remains
  **M6**.
- Connection reuse/pooling and WAN/scale benchmarks; client SSE `stream_options`/`n>1` if
  prioritized.

## M5 — layer-sharded speculative ring

- llama.cpp shard adapter: layers `[lo, hi)`, hidden-state I/O, per-shard KV, activation codec.
- Short-fat ring, coordinator-in-region, direct return, speculative K+1 verification, async
  pipeline, rollback, hot spare + checkpoint/re-prefill.
- Multi-stage receipt chains and placement for heterogeneous devices; fit-first admission.

## M6 — privacy tiers, economics, hardening

- Public randomness beacon for audits/ring assignment; auditor pool, bonds, two-auditor rule,
  replay service, canary probes, calibrated tolerance research for quantized pipelines.
- OS-level engine sandbox (Landlock/seccomp/sandbox-exec), cgroup/rlimit memory+CPU limits,
  dedicated service user where available.
- Tiers: Verified (redundancy), Confidential (TEE), Confidential+ (masked offload),
  Crypto-2PC, Private; client-side sensitive-data guard.
- Device-bound identities, global starter pool, PoW/attestation gates, abuse controls.
- Signed model manifests with provenance, allowlists, deep model-artifact scanning.
- Persisted directory freshness floors and revocation state (survive restarts).
- Persistent replicated ledger, global credit economy, private meshes, real TUI, SDK.
