# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M4-E-1 — transport abuse controls, prompt cancellation and server metrics.**
> M4-E-1 hardens every public and private-mesh iroh server while keeping M4-D-2 private-mesh
> records/caches, ALPNs, wire v2, `NodeManifest` schema 1 and the M2–M4-C trust loop unchanged:
> - `IrohServerConfig.abuse` (`tensornet_iroh::AbuseConfig`) configures the new bounded integer
>   per-IP/per-key token buckets for directory, mesh-auth and inference requests, global/per-IP/
>   per-key connection caps, per-IP-aware directory/mesh-auth/inference concurrency caps, and an
>   inference abort/unpaid-work budget (existing inference global/per-peer caps and timeouts
>   remain top-level `IrohServerConfig` fields). All limits are validated before binding with
>   documented defaults; the CLI needs no new flags (`serve` enables the defaults) and
>   embedders can tune `AbuseConfig`;
> - the mesh pre-auth gate (concurrency then rate, keyed by observed IP + remote endpoint) runs
>   before reading the auth frame/message or running Ed25519 admission; directory/inference
>   gates are concurrency-first (then abort budget, then rate) so overload and abort-budget
>   rejections consume no rate/abort tokens, and mesh directory admission is split so the
>   post-auth directory gate runs before merge/response work;
> - non-streaming and streaming inference select on client close, timeout and service
>   completion (streaming additionally on stream-writer failure), latch the outcome, drop the
>   service future promptly, refund abort reservations on delivered terminals, and keep them
>   consumed on client aborts, timeouts and write failures; class permits and reservations are
>   released before `close_grace` (only the connection permit waits for the peer close);
> - `ServerMetricsSnapshot` and `IrohNode::metrics()` expose counters and active gauges for
>   connections, directory, mesh auth and inference (started, responses, aborts, timeouts,
>   write failures, rate/abort/concurrency rejections);
> - wire frames, ALPNs and `RemoteErrorCode` are unchanged: new application rejections reuse
>   `RemoteErrorCode::Overloaded` after request parsing; connection-cap and pre-auth mesh gate
>   rejections close the QUIC connection with application close codes 3/4.
>
> M4-D-2 remains included: authority-signed identity-bound invitations, delegation-based
> private-mesh admission on dedicated ALPNs, mesh-authority member/invite revocation with a
> bounded local tombstone floor, shared `MeshCacheHandle`, and the `tensornet id` /
> `mesh init|invite|revoke` / `serve --mesh-invite|--mesh-revocation` CLI workflow.
>
> Still out of scope/deferred: connection pooling/reuse, WAN/scale benchmarks and client SSE
> `stream_options`/`n>1` (M4-E-2/M6); partial billing/settlement for aborted streams (M6);
> pre-handshake IP rate limiting, per-IP visibility on relay-only paths, and Sybil resistance
> beyond bounded tables/per-IP caps (M6); persisted directory/mesh/revocation state (M6);
> multi-mesh membership per process; public revocation authority/OS keystore for stolen public
> keys (M6); sharded ring (M5); privacy tiers/economics and OS sandboxing (M6). Model
> **artifacts** are not transferred: signed node manifests advertise model digests, which the
> coordinator verifies before use, and receipts bind them. Gossip carries
> manifests/revocations/invites (no dial addresses), so offline direct discovery of newly
> gossiped nodes still needs tickets; old v1 peers neither understand nor propagate
> revocations. Mesh admission is access control/isolation, not anonymity; invites are
> identity-bound reusable capabilities (not global one-time-use), and issuing a new invite
> does not cancel the old nonce until expiry or explicit `mesh revoke --invite-id`.

## Quick start

Requires Rust 1.96.1 (`rust-toolchain.toml` pins it).

```sh
# 1. Run the in-process demo with the mock engine (no model required)
cargo run -p tensornet-cli -- demo
cargo run -p tensornet-cli -- demo --json

# 2. Start an OpenAI-compatible gateway backed by the mock swarm
cargo run -p tensornet-cli -- serve --addr 127.0.0.1:8080
```

Real model (requires `llama-server` from llama.cpp in `PATH`, or `--llama-server <path>`, or
`TENSORNET_LLAMA_SERVER`, plus a GGUF v2/v3 model file):

```sh
export MODEL=/path/to/model.gguf

# Local demo through the real engine (signed receipt, credits, tok/s)
cargo run -p tensornet-cli --release -- demo --model "$MODEL" \
  --prompt "Name the capital of France in one word." --max-tokens 12

# Benchmark greedy generation speed (median/aggregate tok/s, determinism check)
cargo run -p tensornet-cli --release -- bench --model "$MODEL" --runs 3

# OpenAI-compatible gateway backed by the real engine; Ctrl-C cleans up the child
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8080 --model "$MODEL"
```

Keep a persistent worker identity (works with the mock or real engine; the key file is
created `0600` in a private directory and the worker `NodeId` stays stable across restarts):

```sh
cargo run -p tensornet-cli -- demo --identity-key "$HOME/.config/tensornet/worker.key"
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8080 --model "$MODEL" \
  --identity-key "$HOME/.config/tensornet/worker.key"
```

Do not place the key directly in a shared directory such as `/tmp`: the key file must have no
group/other permission bits (created `0600`), be owned by you, and live inside a parent
directory owned by you and not group/other writable (`chmod 700`). Loose permissions, symlinks, foreign owners, and shared parents are rejected
with an actionable error. Without `--identity-key`, identities stay ephemeral.

### Two-process P2P over QUIC (offline direct)

```sh
# Terminal 1: worker with the real model (prints `ticket tensornet-peer-v1:...`)
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8080 --model "$MODEL" \
  --identity-key "$HOME/.config/tensornet/a.key" --p2p --p2p-offline --p2p-bind 127.0.0.1:0

# Terminal 2: second node (mock engine here) bootstrapping from terminal 1's ticket
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8081 \
  --identity-key "$HOME/.config/tensornet/b.key" --p2p --p2p-offline --p2p-bind 127.0.0.1:0 \
  --peer 'tensornet-peer-v1:...'

# Ask terminal 2's gateway for terminal 1's model: manifest fetch + inference go over QUIC
curl -s http://127.0.0.1:8081/v1/models
```

Omit `--p2p-offline` to use n0 relays + DNS/Pkarr discovery (online mode; startup fails with
help if the endpoint cannot come online within 15 s). With `--p2p-offline`, tickets carry
direct addresses (use `--p2p-bind 0.0.0.0:0` to listen on a LAN; with a loopback bind both
the server and client sockets stay on loopback with ephemeral client port). Repeating `--peer` accepts
multiple bootstrap peers. Without `--p2p`, `serve` keeps using the local loopback swarm.

Directory gossip is transitive across repeated queries: peers exchange their bounded cached
manifest + revocation snapshots on `tensornet.directory.v2`, so a node bootstrapped only to B
can discover a manifest that B learned from A. Sign and publish a self-revocation (the key
file is only read, never modified):

```sh
# Print a copyable `tensornet-revoke-v1:...` token signed by the existing worker key
cargo run -p tensornet-cli -- revoke --identity-key "$HOME/.config/tensornet/a.key" \
  --reason compromised

# Seed and propagate the revocation on another node; revoked manifests are hidden and
# inference to the revoked identity is refused
cargo run -p tensornet-cli -- serve --addr 127.0.0.1:8081 \
  --identity-key "$HOME/.config/tensornet/b.key" --p2p --p2p-offline --p2p-bind 127.0.0.1:0 \
  --peer 'tensornet-peer-v1:...' --revocation 'tensornet-revoke-v1:...'
```

A node cannot start with its own identity in `--revocation`; a running node that receives a
valid owner-signed revocation for itself through gossip stops advertising its manifest and
rejects inference requests with `handler_failed: node identity is revoked`.

Abuse controls are enabled by default on every public and mesh P2P `serve` node (no CLI
flags are needed): connection caps, per-IP/per-key token buckets and concurrency caps for
directory/mesh-auth/inference, prompt inference cancellation, and the per-IP/per-key inference
abort budget. Embedders configure the new controls through `IrohServerConfig.abuse`
(`AbuseConfig`; existing inference global/per-peer caps and timeouts remain top-level config
fields) and read `IrohNode::metrics()` (`ServerMetricsSnapshot`). Application-level rate/abort/overload
errors use `RemoteErrorCode::Overloaded` with explicit messages; connection-cap and mesh
pre-auth gate rejections close the connection (app close codes 3/4). Controls apply at the
protocol handler after the QUIC/TLS handshake; relay-only connections have no observable peer
IP (per-key buckets still apply).

### Private mesh over QUIC (invitations + authority revocation)

A private mesh is a closed group identified by a mesh authority Ed25519 key (`MeshId` = the
authority's node id). The authority key file is created `0600` in a private directory and
should be kept offline; `mesh invite`/`mesh revoke` only read an existing authority key. Keep
worker keys separate so invites bind a specific worker node id:

```sh
# 1. Create mesh authority key + print mesh id (idempotent for existing key)
cargo run -p tensornet-cli -- mesh init --mesh-key "$HOME/.config/tensornet/mesh.key"

# 2. Create/load a worker key and print its full node id (64 hex)
cargo run -p tensornet-cli -- id --identity-key "$HOME/.config/tensornet/a.key"
cargo run -p tensornet-cli -- id --identity-key "$HOME/.config/tensornet/b.key"

# 3. Issue identity-bound invitations (ttl 1..=720 hours, default 24)
cargo run -p tensornet-cli -- mesh invite --mesh-key "$HOME/.config/tensornet/mesh.key" \
  --invitee '<node-id-A>' --ttl-hours 24
cargo run -p tensornet-cli -- mesh invite --mesh-key "$HOME/.config/tensornet/mesh.key" \
  --invitee '<node-id-B>' --ttl-hours 24

# 4. Start private mesh nodes (mesh mode requires an existing --identity-key; public
#    --revocation cannot be combined with --mesh-invite)
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8080 --model "$MODEL" \
  --identity-key "$HOME/.config/tensornet/a.key" --p2p --p2p-offline --p2p-bind 127.0.0.1:0 \
  --mesh-invite 'tensornet-mesh-invite-v1:...'
cargo run -p tensornet-cli --release -- serve --addr 127.0.0.1:8081 \
  --identity-key "$HOME/.config/tensornet/b.key" --p2p --p2p-offline --p2p-bind 127.0.0.1:0 \
  --mesh-invite 'tensornet-mesh-invite-v1:...' --peer 'tensornet-peer-v1:...'

# 5. Revoke a member or an invite nonce; seed the token on another mesh node to propagate it
cargo run -p tensornet-cli -- mesh revoke --mesh-key "$HOME/.config/tensornet/mesh.key" \
  --member '<node-id-A>' --reason compromised
#    (or --invite-id <32-hex> and include --mesh-revocation 'tensornet-mesh-revoke-v1:...'
#     on a running/started mesh node)
```

`mesh invite` prints the invite token, invite id (nonce hex), mesh id, and expiry. Older
invites remain valid until they expire or are explicitly revoked; rotate by revoking the old
`--invite-id`. `serve --mesh-invite` requires the matching existing `--identity-key`, rejects
wrong-mesh/expired/tampered tokens and revoked own membership/invite before binding or
starting the engine, and uses a fresh delegated ephemeral client key for its gateway so the
local coordinator can query its own worker over mesh ALPNs without iroh self-connect. Mesh
nodes are not publicly discoverable; public clients cannot query them and mesh clients never
fall back to public directory/inference.

From another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"<model-id-from-v1/models>","messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":12}'
```

Both engines generate greedily (the mock engine is deterministic; llama.cpp requests use
temperature 0, `top_k` 1, seed 0, `cache_prompt: false`). The gateway also accepts
`"stream": true`: OpenAI-compatible SSE streams the assistant role chunk, each content delta
as the worker engine produces it, then — only after the final signed receipt verifies and
credits settle — a finish chunk with `finish_reason: "stop"`, `usage`, and verified
`x_tensornet` metadata, followed by `data: [DONE]`. Preflight errors (bad request, insufficient
credits, unknown model, no placement) still return normal HTTP status codes before SSE starts.
If the stream fails after it started (for example receipt verification fails), the gateway
emits one `data: {"error":{"message","type"}}` event and ends **without** a finish chunk or
`[DONE]`; no credits move. Content received before the finish chunk is tentative/unverified.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"<model-id-from-v1/models>","messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":12,"stream":true}'
```

### Verified locally with

- llama.cpp 1.1.0 (`llama-server`, `llama-completion`) on macOS arm64 (Apple M3, 8 cores).
- `SmolLM2-135M-Instruct-Q4_K_M.gguf` (101 MiB, 30 layers, `bartowski/SmolLM2-135M-Instruct-GGUF`).
- Greedy output `"The capital of France is Paris."` (39 prompt tokens, 8 completion tokens,
  240 credits) is identical across repeated calls, after a backend crash/restart, and to
  `llama-completion -cnv -st --jinja --temp 0 --top-k 1 -s 0 -n 12 --no-display-prompt`.
- Rough local measurements across runs (not a formal benchmark, debug-build tests, 4 threads):
  startup/scan ≈ 1.6–6.7 s and generation ≈ 85–280 tok/s, depending on prompt and machine load.

- Two-process CLI P2P smoke (offline direct, localhost): mock node B with `--peer <ticket A>`
  fetched A's signed manifest, requested A's real SmolLM2 model over QUIC, and received the
  verified answer `"The capital of France is Paris."` (cost 240, node id = A); Ctrl-C cleaned
  up both endpoints and the llama-server child.
- M4-C streaming: real llama-server deltas are `"The"`, `" capital"`, `" of"`, `" France"`,
  `" is"`, `" Paris"`, `"."` (7 deltas, concatenation identical to non-streaming and to
  `llama-completion`); the env-gated `tensornet-iroh` real test streams the same 7 deltas over
  QUIC and settles verified credits.
- M4-C two-process CLI P2P SSE smoke: mock node B gateway (`curl -N`) routed
  `smollm2-135m-instruct-q4-k-m` to node A's real llama.cpp over QUIC, returning seven
  incremental content events, then a finish chunk with `usage` (`prompt_tokens` 39,
  `completion_tokens` 8, `total_tokens` 47) and `x_tensornet {verified: true, cost: 240, node:
  A}` followed by `data: [DONE]`; Ctrl-C exited both nodes cleanly with no leftover
  llama-server.
- The env-gated real llama tests also pass over iroh QUIC (`tensornet-iroh` `real_llama`
  test).
- M4-D-1 localhost QUIC tests cover v2 sync/revocation propagation, transitive gossip (two
  nodes populated through one client, a fresh client bootstrapping only one discovers the
  other), runtime self-revocation fail-closed, v1 fallback/compatibility, anti-rollback across
  queries, hostile v2 responses, cache capacity, and startup/config rejection. The
  multi-process (four-node) CLI smoke verified: node C bootstrapped only to B listed A's real
  SmolLM2 model via gossip;
  a `tensornet revoke` token on node D filtered A (only `mock-tiny` remained, chat for the
  revoked model returned HTTP 404 `model_not_found`); A observed its own revocation and its
  gateway stopped listing its own model while still showing another node's gossiped manifest;
  all nodes exited 0 with no leftover llama-server.
- M4-D-2 localhost QUIC tests cover delegated mesh directory sync, transitive gossip,
  non-streaming + streaming inference through the coordinator, shared-cache fail-closed
  revocation propagation, invite expiry runtime fail-closed, admission denial for wrong
  mesh/expired/tampered/wrong-delegate/revoked callers, unauthorized-offer non-mutation,
  pinned own member/revocation survival under 64 hostile members + 64 stored + 64 tombstoned
  revocations, cross-mesh/public ALPN isolation, hostile raw responses, startup validation/caps,
  per-invitee limiter sharing across delegates, and streaming admission denial with zero
  chunks. The env-gated real test also runs non-streaming + streaming SmolLM2 inference over a
  mesh. The four-node private-mesh CLI smoke verified: B's gateway (bootstrapped to A's real
  SmolLM2 mesh node) listed both models and returned `"The capital of France is Paris."` over
  mesh QUIC from A's real llama.cpp worker; C seeded with A's authority revocation dropped A
  (`mock-tiny` only, chat to A's model HTTP 404 `model_not_found`); B's view dropped A; A's
  gateway returned HTTP 502 (own membership revoked, kept failing closed); public node P
  bootstrapped to A saw only `mock-tiny`; all nodes exited 0 with no leftover llama-server.

- M4-E-1 localhost QUIC tests cover connection caps, directory/mesh-auth/inference token
  buckets (per-key, per-IP, refill/recovery), concurrency overload precedence, mesh pre-auth
  rate+per-IP concurrency gates before auth, per-invitee inference rate buckets across
  delegates, denied-metric sites, prompt non-stream/stream cancellation, chunk-writer failure,
  non-stream disconnect, timeout+write-failure accounting, abort-budget refund/exhaustion/
  recovery, permit lifetime before `close_grace`, and a load-style boundedness/partition
  check. Workspace: **358 passed + 7 ignored**; env-gated real tests 5/5 llama + 2/2 iroh
  `real_llama` (public + mesh) passed; public two-process and private-mesh four-node CLI
  smokes re-ran clean with default abuse controls and no leftover llama-server.

Env-gated real tests:

```sh
export TENSORNET_TEST_GGUF=/path/to/model.gguf
export TENSORNET_TEST_LLAMA_SERVER=/path/to/llama-server
cargo test -p tensornet-llama -- --ignored --nocapture
cargo test -p tensornet-iroh --test real_llama -- --ignored --nocapture
```

## What works in M4-E-1 — and what is still deferred

| Area | Status in M4-E-1 | Where |
|---|---|---|
| Canonical encoding + limits | **Real** — postcard, schema versioning, trailing bytes rejected; shared limits (64 messages, 256 KiB/content, 1 MiB total, model id `[A-Za-z0-9._-]{1,64}`); validating `RequestId` deserialization | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Persistent identity store | **Real (M4-A/B)** — 38-byte `TNID` v1 keys, atomic hard-link `0600` creation, owner/private-parent checks, `O_NOFOLLOW` + `dev`/`ino` TOCTOU guard, concurrent convergence, zeroizing/redacted `TransportSecret` (`zeroize` crate), no seed leakage | `tensornet-identity` |
| Signed node manifests | **Real (M4-A/B/D-1)** — schema 1, `tensornet.manifest.v1` signature, TTL `<= 7d` (default 24 h), 5 min skew; `issued_unix_ms` doubles as monotonic freshness sequence enforced by `DirectoryCache` (stale rejected, equal-issue signature tie-break); verified on registration/refresh, bootstrap, gossip, and coordinator view filtering | `tensornet-net::manifest`, `tensornet-net::directory`, `tensornet-node`, `tensornet-iroh` |
| Signed revocation | **Real (M4-D-1)** — `Revocation`/`SignedRevocation` schema 1 under `tensornet.revocation.v1`, self-signed only for this public record (mesh-authority revocations are separate below), reasons retired/compromised/superseded, permanent, 5 min future-skew check; canonical one-record-per-node merge; bounded 64 remote entries + pinned own-identity slot; `tensornet revoke` token + `serve --p2p --revocation`; enforced by coordinator, `LocalNetwork`, `IrohClient`, and `IrohNode` (including runtime self-revocation even when the remote revocation cache is full) | `tensornet-net::revocation`, `tensornet-net::directory`, `tensornet-iroh`, `tensornet-node`, `tensornet-cli` |
| Signed mesh invitations, authority revocations + delegation | **Real (M4-D-2)** — `tensornet-net::mesh`: `MeshId` = authority node id; `MeshInvite`/`SignedMeshInvite` (`tensornet.mesh.invite.v1`, identity-bound `invitee`, 16-byte nonce, TTL <= 30 days, 5 min skew, expiry), `MeshRevocation`/`SignedMeshRevocation` (`tensornet.mesh.revocation.v1`, subject `Member(NodeId)` or `Invite(nonce)`, permanent, frozen schema-1 order, canonical earliest `(issued, signature)`), `MeshDelegation` (`tensornet.mesh.delegate.v1`, invitee proof binding ephemeral delegate), paired `MeshMember`, `MeshDirectoryView`, canonicalization helper; tokens `tensornet-mesh-invite-v1:` / `tensornet-mesh-revoke-v1:` (max 4 KiB, structure on decode, crypto/time at use) | `tensornet-net::mesh`, `tensornet-iroh::ticket`, `tensornet-cli` |
| Private-mesh directory, admission + revocation floor | **Real (M4-D-2)** — dedicated mesh ALPNs `tensornet.directory.mesh.v1`, `tensornet.infer.mesh.v1`, `tensornet.infer.stream.mesh.v1` (public ALPNs untouched; mesh nodes advertise only mesh ALPNs and vice versa); every mesh sync/inference requires a verified delegation tied to QUIC `remote_id`; single-mesh `MeshDirectoryCache` bounded 64 remote members + 64 remote revocation records + pinned own member/up to two own-subject revocations + 64-subject local tombstone floor, expiry pruning, deterministic tie-breaks, `merge_view` whole-mesh-mismatch rejection and merge-outcome anti-resurrection; `MeshCacheHandle`/`bind_mesh_with_cache` share cache between node and client (CLI); mesh limiter/rate buckets keyed by invitee id after admission with pre-auth IP+endpoint gate; revoked/expired own membership fails closed in server + client even at full cache | `tensornet-net::mesh`, `tensornet-iroh::mesh`, `tensornet-iroh::server`, `tensornet-iroh::client` |
| iroh/QUIC P2P transport | **Real (M4-B/C/D-1/D-2/E-1)** — worker endpoint TLS key == `NodeId`; non-streaming inference over wire v2 on `tensornet.infer.v2`, streaming on `tensornet.infer.stream.v1`, directory v2 gossip on `tensornet.directory.v2` with legacy v1 fallback; private mesh on dedicated directory/infer/stream-mesh ALPNs with auth preamble; one RPC per connection; timeouts; global + per-IP + per-peer in-flight limits (mesh per invitee identity); bounded connection caps, directory/mesh-auth concurrency caps, per-IP/per-key token buckets and inference abort budgets; prompt inference cancellation; bounded peer/revocation/mesh tokens; no pooling yet | `tensornet-iroh` |
| Abuse controls + server metrics | **Real (M4-E-1)** — `AbuseConfig` defaults validated before bind (connections 64/16/8; inference 8/4/2; directory 16/8/4; mesh-auth 16/8/4; rate buckets and abort budget table in `docs/architecture.md`); integer token buckets with atomic IP+key debit, bounded fail-closed tables (`max_tracked_rate_keys` 4096), idle-full/partial-remainder semantics, request-key prune exclusion and no-reinsert refunds; mesh pre-auth gate before auth/read; concurrency-first gates preserving overload messages; abort budget reserve/refund (client abort, timeout, writer/terminal write failure consume; delivered service errors/normal responses refund); `IrohNode::metrics()`/`ServerMetricsSnapshot` serde snapshot with quiescent partition accounting; wire/ALPN unchanged | `tensornet-iroh::abuse`, `metrics`, `limiter`, `server` |
| Directory freshness + gossip | **Real (M4-D-1)** — `DirectoryCache` bounded 64 remote manifests + 64 remote revocations (plus pinned own manifest/revocation slot); v2 single request/response snapshot sync (offers merge revocations before manifests; response must contain responder's own valid manifest or own valid revocation; bounded 256 KiB frames via shared packing); client cache persists across queries, enforces anti-rollback + revocation filtering, tries v2 then falls back to v1 on connect failure; legacy v1 handler still serves cached non-revoked manifests; straggler grace 1.5 s + 6 s directory timeout preserved | `tensornet-net::directory`, `tensornet-iroh::directory`, `tensornet-iroh::server`, `tensornet-iroh::client` |
| Wire contract | **Real (M4-A/C)** — framed v2 (length + version + postcard body) for Request/Response/Error/StreamChunk (schema unchanged; chunks used on `tensornet.infer.stream.v1`, each chunk round-tripped by `LocalNetwork`); remote-error sanitization; async `read_frame`/`write_frame`; directory protocol v1 separate and v2 additive | `tensornet-net::wire`, `tensornet-iroh::directory` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage; verified across endpoints over QUIC | `tensornet-trust`, tests in `tensornet-iroh` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real (M4-D-1)** — consumes `Directory::directory_view`, verifies revocations and manifests at current time, excludes validly revoked nodes before unique-model/conflict/placement/preauthorization, then verifies receipt signer/chain/digests/token counts before settling; works over loopback or QUIC. Streaming adds `prepare_chat` preflight (no worker RPC), zero-delta-only fallback, no cross-node mixing, verification/settlement only at completion, cancellation suppresses settlement | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3) + streaming (M4-C)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog; `generate_stream` bounded deltas, llama.cpp SSE with `include_usage`, incremental chunked HTTP reader, hostile-stream caps, retry-once only before first delta, cancellation drops the HTTP stream | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real (M4-C)** — OpenAI-compatible JSON + incremental SSE (role, content deltas as produced, final finish chunk with usage + verified `x_tensornet` after verification/settlement, then `[DONE]`; mid-stream failure emits one error event with no finish/`[DONE]`; preflight HTTP errors preserved), OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real (M4-D-2/E-1)** — `demo`, `serve`, `bench`, `id`, `revoke`, `mesh init\|invite\|revoke`, `--model`, `--identity-key`, `--p2p`, `--p2p-offline`, `--p2p-bind`, `--peer`, `--revocation`, `--mesh-invite`, `--mesh-revocation`, `--json`, graceful Ctrl-C, miette errors; mesh serve requires an existing identity key, validates tokens/own revocation before bind/engine, delegates an ephemeral client endpoint against the shared mesh cache; P2P/mesh `serve` enables M4-E-1 abuse-control defaults with no new flags; `serve` gateway streams incrementally (local or P2P/mesh) | `tensornet-cli` |
| Transport | **Real iroh/QUIC (M4-B/C/D-1/D-2/E-1) + mock loopback** — non-streaming, streaming, and directory v2 ALPNs with v1 directory fallback, plus private-mesh directory/auth and mesh infer/stream ALPNs; abuse controls, metrics and prompt cancellation on all ALPNs; localhost QUIC tests with relays/DNS disabled; online mode uses n0 relays/Pkarr; no connection pooling yet | `tensornet-iroh`, `tensornet-net` |

Not in M4-E-1 / still deferred: connection pooling/reuse, WAN/scale benchmarks and SSE client
`stream_options`/`n>1` (M4-E-2/M6); partial billing/settlement for aborted streams (abort
budget only; llama.cpp backend compute may continue briefly after our local future/HTTP stream
is dropped until it observes the closed socket, notably during pre-first-token prompt
processing); pre-handshake connection/rate filtering (limits apply at the protocol handler
after QUIC/TLS; handshake floods rely on iroh/noq bounds); per-IP limits on relay-only
connections (peer IP unobservable; per-key buckets still apply) and IPv6 `/64`/NAT-shared IP
buckets; distributed Sybil sources can still fill bounded rate tables or spread load beyond
per-IP/per-key caps (tables fail closed; M6 Sybil resistance); gateway HTTP rate limits;
persisted directory/mesh/revocation state and floors (M6); multi-mesh membership per process
(one mesh per node/client); standalone embedders binding separate node/client caches without
`bind_mesh_with_cache`/`MeshCacheHandle` (each enforces only observations it has received);
mesh inference admission does not check manifest expiry and an in-flight stream is not aborted
mid-stream on expiry/revocation (next request fails closed); a compromised invitee key can
still mint delegate endpoints (per-invitee rate/abort/concurrency plus per-IP/global caps
bound it); public revocation authority/device-bound keystore for stolen public keys (M6);
GGUF artifact download/provenance; sharding/speculative ring (M5); TEE/crypto privacy tiers,
economics, global starter pool and OS syscall sandbox (M6); custom relay deployment and
multi-operator bootstrap governance. Mesh invites are identity-bound reusable capabilities,
not global one-time-use tokens; issuing a new invite does not cancel the old nonce until expiry
or explicit revocation; the authority key is a single trust root (no rotation/threshold/
transparency); valid authority revocations beyond the 64 stored + 64 tombstone remote subject
bounds are forgotten after the offering merge; mesh revocation only affects nodes that receive
it (no offline push); mesh admission does not hide connection metadata from relays. Also not
implemented: streaming output for `tensornet demo`/`bench`.

## Architecture at a glance

```
client / OpenAI SDK / CLI
        │
        ▼
tensornet-gateway (axum: /v1/models, /v1/chat/completions, JSON + incremental SSE)
        │
        ▼
tensornet-node   Coordinator ── Directory + NodeTransport (traits) ──► ┬ LocalNetwork (loopback + revocations)
        │          (verified views, no revoked nodes)                  └ IrohClient (QUIC, M4-B/C/D-2)
        │                                                                     │  │
        │ placement / verify / settle                                         │  └─ Directory ALPNs (v1; v2 gossip+revocations; mesh v1)
        ├── tensornet-sched   (fit-first ranking)                            └─ Infer ALPNs (v2; stream v1; mesh infer/stream with auth)
        ├── tensornet-trust   (receipt chain, audit)                               │
        ├── tensornet-ledger  (credits + stake)                                    ▼
        ├── tensornet-crypto  (Ed25519, BLAKE3, receipts)                   iroh Endpoint (NodeId == EndpointId)
        │        ▲                                                                 │ Router
        │        └── tensornet-identity (TNID key files, 0600, TransportSecret)    ▼
        ▼                                                          Worker ── Engine ──┬─ MockEngine
tensornet-core   (no I/O: types, postcard codec, shared limits, validation)          └─ LlamaServerEngine
                                                                                           │ Unix socket, 0700 dir
                                                                                           ▼
                                                                                     llama-server child + GGUF
```

Dependency rule: `tensornet-core` has no workspace dependencies and no I/O; everything else
depends downward. `unsafe_code = "forbid"` is set workspace-wide for TensorNet crates.
`llama-server` is third-party native code executed as a separate, supervised child process.
`tensornet-iroh` uses iroh 1.7.0 (`default-features = false`, `tls-ring`) and implements
`Directory` + `NodeTransport` (`IrohClient`) and iroh `Router` serving (`IrohNode`).

## Design invariants

1. **Fit-first.** Whole-model on the smallest node that fits; sharded rings only when a model
   cannot fit one node (M5). No sharding of models that fit.
2. **Verify before settle.** Every response must carry a receipt signed by the selected node
   whose digests bind the exact messages, output, model digest, and engine digest; credits
   move only after verification passes. Streaming deltas emitted before the final chunk are
   tentative: settlement, audit selection, and the verified finish chunk happen only after the
   complete output's receipt verifies; failures never move credits.
3. **Never overbill.** The coordinator pre-authorizes `max_tokens * layers`, rejects responses
   whose completion exceeds `max_tokens`, and settles atomically.
4. **Credits are not money.** One-time starter grant, no transfer, no cash-out; slashing burns
   credits instead of unlocking them.
5. **Honest labels.** `public` tier carries no privacy claim; error messages say what failed and
   what to do next; deferred hardening is named, not implied.

Detailed documents:

- [docs/architecture.md](docs/architecture.md) — crate graph, M4-A foundations, M4-B iroh/QUIC transport, M4-C streaming, M4-D-1 freshness/revocation/gossip, M4-D-2 private meshes, M4-E-1 abuse controls/cancellation/metrics, request lifecycle, llama.cpp supervision, limits
- [docs/protocol.md](docs/protocol.md) — wire v2 + directory v1/v2 + mesh frames, P2P ALPNs, peer/revocation/mesh tokens, signed manifests, revocations, invites, delegations, mesh cache rules, identity format, receipt schema, HTTP/SSE contract
- [docs/threat-model.md](docs/threat-model.md) — assets, M4-A/B/C/D-1/D-2/E-1 mitigations with regression tests, explicit gaps and target milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M4-E-1 delivered, M4-E-2–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
