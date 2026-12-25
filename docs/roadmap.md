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
  invitations/private meshes and mesh-authority revocation → **M4-D-2** (delivered).
- Token-by-token streaming + `StreamChunk` transport flow → **M4-C** (delivered); connection
  pooling/reuse → **M4-E-2/M6**.
- GGUF artifact download/provenance verification → **M6** (signed node manifests carry model
  digests, verified before use and bound into receipts).
- Per-IP/per-key token-bucket rate limits, max connection caps, directory concurrency caps →
  **M4-E-1** (delivered). Relay metadata visibility and bootstrap eclipse remain open risks
  (M4-E-2/M6 discovery).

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

- Connection pooling/reuse (still one QUIC connection per RPC) → **M4-E-2/M6**.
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
  mesh-authority revocation → **M4-D-2** (delivered).
- Persisted anti-rollback floors and revocation lists (in-memory per process; restarts forget
  until re-gossip/re-seed) → **M6 persistence**.
- Self-revocation authority limits: a compromised public key cannot be revoked by a third
  party until device-bound keystore/authority work (M6); private-mesh members/invites gained
  mesh-authority revocation in M4-D-2.
- Bounded 64/64 caches: new remote entries at capacity are refused; valid revocations that
  cannot be stored block same-merge resurrection but can be forgotten after the merge, and
  self-revocation spam can crowd the remote revocation cache; `add_revocation`/startup report
  capacity errors. A server pins its own identity so its own manifest cannot be evicted by
  hostile manifest crowding and its own revocation is never crowded out (still packed within
  64 manifests/revocations per wire message); M4-E-1 adds transport rate/connection/concurrency
  limits but not cache quotas; cache persistence is M6. Expired-manifest pruning under mixed
  TTLs can drop a remote issue floor (see threat model).
- Gossip carries manifests/revocations only (no dial addresses; offline direct discovery still
  needs tickets), single request/response per configured peer per query, no recursive fan-out,
  old v1 peers neither understand nor propagate revocations; no full eclipse/Sybil resistance.
- M4-E-1 delivered token-bucket/connection/directory concurrency caps, mesh-auth gating and
  streaming abort budgets; connection pooling/reuse and WAN benchmarks remain **M4-E-2/M6**.

### M4-D-2 — invitations, private meshes and mesh-authority revocation (done)

- `tensornet-net::mesh`:
  - `MeshId` = authority node id; `MeshInvite`/`SignedMeshInvite` schema 1 domain
    `tensornet.mesh.invite.v1` (identity-bound invitee, 16-byte non-zero nonce, TTL <= 30
    days, 5 min future-skew, expiry, 64-byte authority signature); `MeshRevocation`/
    `SignedMeshRevocation` schema 1 domain `tensornet.mesh.revocation.v1` (frozen
    `Member(NodeId)`/`Invite(nonce)` subjects, permanent, canonical earliest `(issued,
    signature)` per subject); `MeshDelegation` domain `tensornet.mesh.delegate.v1`
    (invitee proof binding delegate endpoint id); paired `MeshMember`; `MeshDirectoryView`
    with structural validation + `verified_members_at`/`verified_manifests_at`;
    `canonicalize_mesh_revocations` (duplicates/losers accepted, >64 distinct rejected,
    subject-sorted).
  - single-mesh bounded `MeshDirectoryCache`: 64 remote members + pinned own member (first-wins
    `pin_self`, pinned invite nonce, `PinnedInviteMismatch` for other nonces); 64 remote full
    revocation records + pinned self-subject revocations (max 66 stored) + 64 local-only
    revocation-subject tombstones; deterministic member freshness/tie-break, expiry pruning
    retaining pinned member, member removal by node/invite nonce at capacity, tombstone floor
    preventing next-merge resurrection, `merge_view` whole-mesh-mismatch rejection returning
    `MeshMergeOutcome.revoked_subjects` for every valid offered revocation incl.
    capacity-rejected ones, same-merge anti-resurrection, `is_revoked` stored+tombstones,
    `is_active_member`, `pinned_member_active`.
- `tensornet-iroh`:
  - wire module `mesh`: version-1 `MeshAuth` (max 8 KiB), `MeshDirectoryMessage::{SyncRequest,
    SyncResponse, Error}` (max 256 KiB, 64/64 caps, `MeshDirectoryView::validate_structure` +
    delegation structure + invite/offers mesh tie), `pack_mesh_view` required member first /
    revocation priority / encoder-budget trim; new ALPNs `tensornet.directory.mesh.v1`,
    `tensornet.infer.mesh.v1`, `tensornet.infer.stream.mesh.v1`; public ALPNs/frames/endpoint
    public mode unchanged; mesh endpoints advertise only mesh ALPNs.
  - `MeshServerConfig`/`MeshClientConfig`/`MeshCacheHandle`; `IrohNode::start_mesh` validates
    invite (`invitee == node id`, signed/unexpired), canonicalizes/seeds initial revocations
    after pinning, rejects own revoked, observes own member; `mesh_cache_handle` exposes shared
    cache; `IrohClient::bind_mesh`/`bind_mesh_with_cache` validate delegation/endpoint/mesh/pin/
    initial revocations/own revoked; `add_mesh_revocation` mesh-only.
  - directory handler: own membership -> offers mesh mismatch `InvalidRequest("mesh id
    mismatch")` -> caller delegation admission -> merge offers -> outcome/cache caller denial +
    own denial -> refresh own `ManifestSource` filter own -> pinned member active ->
    required-own-member packed response; unauthorized callers never mutate cache.
  - inference handlers (shared public code): mesh reads `MeshAuth` + bounded wire-v2 request
    under `io_timeout` (read failures close like public), then terminal `HandlerFailed` error
    with request id before limiter/service on admission/own failure; own re-check before
    service; mesh limiter keyed by invitee id; unchanged wire-v2/receipt/settlement path.
  - client mesh directory only `ALPN_DIRECTORY_MESH`, requires bootstrap own active member +
    mesh match, shares cache in CLI, no public fallback, returns active member manifests +
    empty public revocations; inference requires own membership + target active member, sends
    auth then wire request on mesh ALPNs; runtime invite expiry/own revocation fails closed;
    `MeshCacheHandle` sharing applies observations to node server + client immediately.
  - tokens `tensornet-mesh-invite-v1:` / `tensornet-mesh-revoke-v1:` (max 4 KiB each,
    structural decode, crypto/time at use); `IrohError::Mesh`.
- `tensornet-cli`: `id --identity-key` (load/create worker key, print full node id); `mesh
  init --mesh-key` (load/create authority key, print mesh id); `mesh invite --mesh-key
  --invitee --ttl-hours` (existing authority key only, random nonce, token/mesh/invitee/invite
  id/expiry/old-invite rotation hint); `mesh revoke --mesh-key (--member|--invite-id)
  [--reason]` (existing key only, canonical earliest reason); `serve --p2p --mesh-invite`
  (manual preflight requires existing `--identity-key` with dedicated help) + repeatable
  `--mesh-revocation` (requires `--mesh-invite`); preflight before bind/engine rejects public
  `--revocation` mix, invalid/expired/wrong-mesh tokens, >64 distinct, own revoked
  member/invite, invitee mismatch, never creates keys in mesh mode; starts mesh node + signs
  ephemeral client delegation against shared node cache; private-mesh banner + Ctrl-C
  cleanup.
- Tests: net 77 (24 new mesh tests); iroh 30 unit + 16 localhost QUIC mesh tests + 31 existing
  transport tests + 2 ignored real llama tests (public + mesh; both run and pass); node 31;
  CLI 14 unit + 6 mesh integration + identity-key + revocation integration; workspace 315
  passed + 7 ignored env-gated tests (5 llama + 2 iroh real, all passing). New coverage:
  invite/revocation/delegation domains/boundaries/tamper/cross-mesh; member/view validation;
  cache freshness/tie-breaks both orders (manifest/invite/revocation)/expiry/capacity/pinning/
  tombstones/floor-full merge outcome/invite tombstone/observe-then-pin reconciliation/
  old-invite revocation/re-admission; mesh wire codecs/hostile lengths/versions/caps/packing
  with fast byte/count pre-check; delegated mesh sync/transitive gossip; shared-cache
  revocation fail-closed; invite expiry runtime (dynamic deadline); admission denials (wrong
  mesh/expired/tampered/wrong delegate/revoked caller/self-offered revocation/unauthorized
  offers/wrong directory kind/malformed auth+request frames closing without terminal);
  pinned own member/revocation under 64 hostile members + 64 stored + 64 tombstone
  revocations; cross-mesh + public ALPN isolation; hostile raw responses; startup validation/
  caps (invite-nonce self revocation, >64 distinct, cross-authority cache mismatch);
  add_mesh_revocation wrong-mesh/capacity; per-invitee limiter across delegates (non-stream +
  stream); streaming admission denial zero chunks; invite rotation over QUIC; CLI commands/
  preflight (expired/future/tampered/malformed/wrong-mesh/>64 cap/pre-bind port proof/
  canonical duplicate tokens/positive startup SIGINT)/key preservation/help; real llama over
  mesh non-stream + stream.
- Multi-process (four-node) private-mesh CLI smoke: A real SmolLM2 mesh node, B mock mesh
  peer bootstrapped to A listed both models and B's gateway returned `"The capital of France
  is Paris."` over mesh QUIC from A's real worker; C seeded with A's authority revocation
  dropped A (C models only `mock-tiny`, chat HTTP 404 `model_not_found`), B's view dropped A,
  A's gateway returned HTTP 502 (shared cache own revoked, fail closed); public node P
  bootstrapped to A saw only `mock-tiny` (public isolation); all nodes exited 0 with no
  leftover llama-server. Public M4-D-1 four-node smoke re-run clean.
- Gates at delivery: fmt, clippy `-D warnings`, workspace tests (`--locked`), rustdoc
  `-D warnings`, env-gated real tests, public + mesh CLI smoke all clean.

Deferred honestly during M4-D-2:

- Multi-mesh membership/routing per process; a node/client joins one mesh and cannot serve
  public + mesh simultaneously → future work.
- Invite consumption ledger/global one-time use: invites are identity-bound reusable
  capabilities; invitee key can mint delegations while valid; issuing a new invite does not
  cancel the old nonce until expiry or explicit `mesh revoke --invite-id`; operator hint +
  docs only → future work.
- Authority key rotation/threshold/transparency/CRL: single authority trust root; rotating
  changes the mesh id; authority compromise controls the mesh → M6 keystore/rotation.
- Persistence: mesh members/revocations/tombstones and public floors are in-memory; restart
  forgets until re-gossip/re-seed → **M6 persistence**. Mesh tombstone floor is local-only
  (no full record, not gossiped) and bounded at 64 subjects on top of 64 stored records; valid
  authority revocations beyond that are forgotten after the offering merge (merge outcome still
  honors them for that merge).
- Revocation propagation: only nodes that receive it; isolated revoked node keeps operating
  locally; no push/offline delivery; mesh gossip continues to carry no dial addresses; no
  full eclipse/Sybil resistance → M4-E-2/M6 operational/discovery controls.
- Standalone embedders binding separate mesh node/client caches enforce only observations each
  received/offered; CLI uses shared `MeshCacheHandle`; public docs/API guidance.
- Inference admission checks invite validity + revocation (not manifest expiry); active
  inference streams are not aborted on mid-stream expiry/revocation (next request fails
  closed); M4-E-1 delivered mesh pre-auth rate+concurrency gating, per-IP-aware
  concurrency/connection caps, per-invitee rate/abort buckets and prompt client/writer/timeout
  cancellation. Remaining: mid-stream expiry/revocation abort, an invite consumption ledger,
  and stronger bounds against a compromised invitee key minting delegates (per-IP/global caps,
  rate buckets and abort budgets bound it without an invite ledger) → future/M6.
- Mesh admission is access control/isolation, not anonymity; relays see connection metadata;
  private-mesh workers see plaintext prompts → M6 privacy tiers.

### M4-E-1 — abuse controls, connection caps, cancellation and metrics (done)

- `tensornet-iroh::abuse`: public `AbuseConfig`/`RateLimitConfig`/`TokenBucketConfig` and
  documented default constants; `RateLimiter` and `AbortBudget` (bounded `BucketStore` with
  4096 tracked keys, integer refill, idle-full clock reset/no banking, partial remainder
  preserved across debits, atomic two-axis debit, requested-key-excluded full-bucket pruning,
  fail-closed `TableFull`, refund refill/cap/no-reinsert); `ConnectionLimiter` global/per-IP/
  per-key RAII permits; IPv4-mapped/IPv6 `/64` normalization; `Limiter` generalized to
  global+per-IP+per-peer concurrency caps.
- `tensornet-iroh::metrics`: atomic `ServerMetrics` + public `ServerMetricsSnapshot`
  (`Copy`, `Serialize`) with limiter gauges and monotonic counters for connections
  accepted/rejected-by-reason, directory started/rate-limited/overloaded, mesh-auth attempts/
  rate-limited/overloaded/denied, and inference started/responses/rate-limited/
  abort-budget-rejected/overloaded/aborted-by-client/timed-out/write-failed; `IrohNode::metrics()`.
- `IrohServerConfig.abuse` validation before bind; CLI `serve` enables defaults with no new
  flags. Defaults: connections 64/16/8; inference concurrency 8/4/2; directory 16/8/4;
  mesh-auth 16/8/4; rate buckets directory ip 64@125ms key 32@250ms, mesh_auth ip 32@125ms
  key 16@250ms, inference ip 32@250ms key 16@500ms; abort budget ip 16@5s key 8@10s.
- `server.rs`: connection cap at handler entry; mesh pre-auth gate (concurrency then rate)
  before stream/auth read and Ed25519 admission; wrong inference frame kind rejected before
  admission; mesh directory admission split so post-auth directory gate precedes
  `merge_view`/response work; directory/inference gates concurrency-first (inference then
  abort budget then rate) so overload/abort rejections consume no rate/abort tokens; existing
  denial/overload messages preserved; latch-based non-stream/stream cancellation
  (`ClientClosed`/`WriterFailed`/`TimedOut`/`ServiceDone`) with writer-failure `Notify`,
  prompt service-future drop, timeout latched before drain, write-failure/timeout accounting,
  abort-budget reserve/refund (refund on delivered normal/service-error terminals; consumed on
  client close, timeout, stream-writer failure and terminal write failure), class permits and
  reservations released after terminal I/O and before `close_grace` (connection permit spans
  grace). App close codes 3 (`APP_CLOSE_OVERLOADED`) / 4 (`APP_CLOSE_RATE_LIMITED`); post-parse
  rejections reuse `RemoteErrorCode::Overloaded` with explicit messages; no wire/ALPN/
  `RemoteErrorCode` changes.
- Tests: iroh 53 unit (18 abuse + 2 metrics + 5 limiter incl. per-IP/IPv6 normalization),
  15 new `tests/abuse.rs` integration tests, 21 mesh tests (5 new: pre-auth rate/per-IP
  concurrency/rotating keys, per-invitee inference rate across delegates, denied-metric
  enumeration incl. wrong-frame no-admission regression, directory overload precedence over
  offered revocation), 31 transport tests; workspace **358 passed + 7 ignored**; env-gated real
  tests 5/5 llama + 2/2 iroh `real_llama` (public + mesh) passed; public two-process and
  private-mesh four-node CLI smokes re-ran clean with default abuse controls (B real Paris
  answer over mesh, C seeded authority revocation dropped A with C HTTP 404, B dropped A, A
  gateway HTTP 502 fail-closed, public P only `mock-tiny`, clean exit 0, no leftover
  llama-server).
- Gates at delivery: fmt, clippy `-D warnings`, workspace tests (`--locked`), rustdoc
  `-D warnings`, env-gated real tests, public + mesh CLI smokes all clean; feature commit
  `b82a7dd` CI green (run `51862169821`); docs commit follows with this record.

Deferred honestly during M4-E-1:

- Connection pooling/reuse, WAN/scale benchmarks and client SSE `stream_options`/`n>1` →
  **M4-E-2/M6** (still one QUIC connection per RPC; no multiplexing/WAN tuning).
- Partial billing/settlement for aborted streams and hard engine-level cancellation → **M6** /
  future engine work. Local future/HTTP stream drop is prompt, but `llama-server` may keep
  computing (notably pre-first-token prompt processing) until it observes the closed socket;
  the abort budget bounds repeated client attempts, not that backend tail.
- Pre-handshake connection/rate filtering → future/iroh transport (`ProtocolHandler::accept`
  is post-handshake; pre-handshake IPs are unvalidated/spoofable and handshake floods rely on
  iroh/noq bounds). Gateway HTTP rate limiting is not in scope.
- Per-IP controls on relay-only connections (peer IP unobservable; per-key buckets still
  apply), IPv6 `/64` and NAT-shared IP bucketing; distributed Sybil sources can still fill
  bounded rate tables/spread load beyond per-IP/key caps (tables fail closed; Sybil resistance
  M6). Metric/limiter state is in-memory/process-local (persistence M6).
- Pre-start token semantics are fixed/documented: overload/abort-budget rejection consumes no
  rate/abort tokens (rate rejections consume none either; only requests that pass the rate gate
  consume rate tokens); aborts/timeouts/writer/terminal write failures consume abort budget;
  delivered service errors/normal responses refund. Mesh pre-auth exhaustion closes the connection before auth (no structured denial);
  mesh directory offered-revocation denials after `merge_view` can be replaced by `Overloaded`
  under post-auth directory gate exhaustion. Active streams are still not aborted mid-stream on
  invite expiry/revocation (next request fails closed); public/mesh cache caps/persistence
  residuals from M4-D-1/D-2 are unchanged.

### M4-E-2 — pooling, benchmarks and gateway options (next)

- Connection reuse/pooling for directory, non-streaming and streaming RPCs; WAN/scale
  benchmarks and timeout/backpressure tuning; client SSE `stream_options`/`n>1` if prioritized;
  multi-mesh membership/routing research if prioritized. Persisted anti-rollback/revocation/
  mesh/rate state and Sybil resistance remain **M6**.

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
- Device-bound identities, global starter pool, PoW/attestation gates, Sybil/PoW-gated abuse controls beyond M4-E-1 transport limits.
- Signed model manifests with provenance, allowlists, deep model-artifact scanning.
- Persisted directory freshness floors and revocation state (survive restarts).
- Persistent replicated ledger, global credit economy, multi-mesh/private-tier economics and persisted mesh state, real TUI, SDK.
