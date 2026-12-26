# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M6-B — crash-safe local persistence and restart safety.**
> M6-B builds on M6-A without changing wire v2, shard wire v1, directory/mesh frames, schemas,
> ALPNs, gateway routes, existing CLI flags/commands or in-memory behavior when no store/state
> directory is attached:
> - New workspace crate `tensornet-store`: private `0700` state directory, single-writer
>   `File::try_lock` lock, per-snapshot `ClaimGuard`; checksummed WAL frames with an 84-byte
>   header (header + frame BLAKE3 checksums, sequence numbers, record/total caps, checked
>   arithmetic), torn-tail truncation vs fail-closed corruption; atomic snapshots with
>   generation/last-seq envelope and rename commit point (`SnapshotWrite::{Durable,
>   PublishedUnsynced}`; generation rotation is done by ledger/audit compaction); private file
>   checks (`O_NOFOLLOW`/`O_NONBLOCK`, owner/0600/`fstat` dev/ino), temp + fsync + rename + dir
>   fsync, fail-closed names/symlinks/non-regular files, sorted UTF-8 listing (no entry-count
>   cap).
> - `tensornet-ledger`: `Ledger::open(Arc<Store>)` claims `ledger.snapshot`, replays validated
>   snapshot + WAL, rejects missing/stale snapshots with non-empty higher-generation WALs,
>   validates journal/`slashed_total`, persists each mutation before applying it in memory, keeps
>   batch settlement as one WAL record, compacts before append at 128 records/64 KiB (16 MiB WAL
>   cap; new snapshot generation + new-generation WAL, old WAL removed best-effort), exposes
>   `Ledger::compact`/`is_persistent`; `Ledger::new()` remains in-memory.
> - `tensornet-audit::AuditStore`: bounded deduplicated audit evidence (defaults 256 records/
>   64 MiB; max 4096/256 MiB with 8 MiB hard record cap), FIFO eviction (retained duplicate
>   append is a no-op; duplicate WAL re-append after eviction refreshes FIFO order on replay),
>   configurable threshold compaction with generation rotation (default 64 records/16 MiB), global-cap
>   snapshot read for config shrink, query/export and explicit `verify_record`/`verify_all`,
>   claim guard, `AuditStoreError`.
> - `tensornet-node` / `tensornet-gateway`: `Coordinator::with_audit_store` appends validated
>   records before replay verification (verified, unavailable, mismatch evidence and forced
>   canaries); store failure returns `NodeError::AuditStore` without replay, slash or settlement;
>   gateway maps to HTTP 500 `audit_store_error` and sanitizes `LedgerError::Persistence|Corrupt`
>   (no local paths over HTTP); `LocalSwarmConfig`/`build_swarm_with_config` and
>   `build_coordinator*_with_ledger` builders.
> - `tensornet-net`: validated `DirectoryCache`/`MeshDirectoryCache` snapshots
>   (`from_state`/`load`/`attach_store`/`persist`) preserving expired floors, future-skew checks,
>   remote caps (mesh 64 remote + pinned member/invite revocations = up to 66), tombstone floor,
>   pinned identity/mesh mismatch fail-closed, attach never overwriting existing state, rollback
>   on pre-rename persistence errors, detached public `Clone`, `rotate_pinned_invite` renewal
>   preserving floors; snapshot claims for directory/mesh.
> - `tensornet-iroh`: `IrohError::State`; `DirectoryCacheHandle` +
>   `IrohNode::directory_cache_handle`; `start_with_state`/`start_with_revocations_and_state`/
>   `start_mesh_with_state`; `IrohClient::{bind_with_state, bind_with_cache_and_state,
>   bind_mesh_with_state, bind_mesh_with_cache_and_state}`; shared public node+client directory
>   cache; own manifest/member refresh skip (no per-request snapshot rewrite); invite rotation;
>   fixed-string persistence errors; node/standalone state loads validate read-only before bind
>   (shared-handle client attach runs after bind) with endpoint close on errors.
> - `tensornet-cli`: additive `--state-dir` on `demo`/`serve` (local and P2P) with persistent
>   `worker.key`/`client.key` (the client `NodeKey` also supplies the P2P endpoint secret),
>   `Ledger`, `AuditStore`, and P2P directory/mesh caches; default behavior unchanged; actionable
>   errors for locked/insecure/corrupt/claimed state (never auto-reset).
> - **Verification:** workspace **655 passed + 7 ignored**; env-gated real tests **5/5** llama +
>   **2/2** iroh `real_llama`; CLI/P2P state evidence: `demo --state-dir` twice (same ids,
>   persisted balances/starter-once, `LOCK`/keys/ledger/audit WAL), lock rejection, corrupt state
>   fail-closed, and a two-process mock P2P restart smoke (restarted node kept state files and
>   returned `"warm credit quiet quiet"`; no leftover processes); full fmt/clippy/test/doc gates
>   clean.
> - **Explicit M6-B residuals:** local single-writer, non-replicated state ("durable" here means
>   fsynced local WAL/snapshot files, not power-loss/disk-failure guarantees; no protection
>   against disk loss, whole-directory rollback, same-user attackers, or host compromise;
>   deleting `client.key`/the state directory resets the starter grant); audit store load validates
>   envelopes/IDs only (full replay is explicit and can cost a generation); no rate/abort/
>   connection/metrics persistence; no ledger journal pruning/replication/global starter pool;
>   no multi-mesh state; mesh invite rotation fails closed if the old invite revocation would
>   exceed the remote revocation cap; backward clock steps can fail closed; remote peers offering
>   genuinely newer valid records can still trigger snapshot writes (bounded by directory rate
>   limits); `LocalBeacon` remains single-operator; no public randomness beacon/VRF, audit wire
>   RPC, auditor pool/bonds/two-auditor rule, third-party slashing, worker-attested traces or
>   llama.cpp/quantized replay tolerance; no privacy tiers/OS sandbox/native llama sharding.
>
> M5-B residual (explicit): stock llama.cpp 1.1.0 exposes no arbitrary layer-range or hidden-state
> I/O API and the workspace forbids `unsafe`, so native llama.cpp sharded workers, mesh-mode
> sharding, generic non-reference tokenizer contracts, cross-token pipeline overlap/KV migration
> remain deferred. Earlier M4/M5/M6-A details are documented in `docs/roadmap.md`,
> `docs/architecture.md`, `docs/protocol.md` and `docs/threat-model.md`.
>
> Other deferred items remain unchanged: WAN/scale benchmark claims (local loopback only),
> `n>1` multi-choice streaming, background pool reaper/pooling of legacy peers/capability cache,
> partial billing and hard llama-server cancellation, pre-handshake filtering, relay-only per-IP
> visibility, Sybil resistance beyond bounded tables/per-IP caps, persisted rate/abort state,
> replicated ledger/global economy, multi-mesh membership, public revocation authority/OS
> keystore, GGUF artifact transfer/provenance, privacy tiers/global starter pool/OS syscall
> sandbox, and custom relay/multi-operator bootstrap governance. Mesh admission is access
> control/isolation, not anonymity.
## Quick start

Requires Rust 1.96.1 (`rust-toolchain.toml` pins it).

```sh
# 1. Run the in-process demo with the mock engine (no model required)
cargo run -p tensornet-cli -- demo
cargo run -p tensornet-cli -- demo --json

# 2. Start an OpenAI-compatible gateway backed by the mock swarm
cargo run -p tensornet-cli -- serve --addr 127.0.0.1:8080

# 3. Persist local state (0700 dir, single writer): keys, ledger, audit records, P2P caches
cargo run -p tensornet-cli -- demo --state-dir "$HOME/.config/tensornet/state"
cargo run -p tensornet-cli -- serve --addr 127.0.0.1:8080 --state-dir "$HOME/.config/tensornet/state"
```

With `--state-dir`, the CLI creates/loads `worker.key` (unless `--identity-key` is given; mesh
mode requires an existing worker key and never creates it), `client.key`, `ledger.*`/`audit.*`
snapshot/WAL state, and in P2P mode `directory.snapshot`/`mesh.snapshot` under a private `0700`
directory with `0600` files. Restarts keep the same
identities/balances/audit evidence and P2P revocation floors; a second process using the same
directory is rejected by the lock, corrupt state fails closed and is never reset automatically.
Without `--state-dir` behavior remains in-memory/ephemeral as before.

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
with an actionable error. Without `--identity-key` or `--state-dir`, identities stay ephemeral
(`--state-dir` persists `worker.key`/`client.key` and local ledger/audit/P2P state).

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

# Benchmark terminal 1 directly from an ephemeral client (verifies each signed receipt,
# retries overload backpressure with bounded backoff, reports latency/throughput/pool stats)
cargo run -p tensornet-cli --release -- bench-net --offline \
  --peer 'tensornet-peer-v1:...' --requests 20 --concurrency 2 --warmup 1 --json
# Add --stream to benchmark streaming inference; --model picks an offered model id.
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
errors use `RemoteErrorCode::Overloaded` with explicit messages; connection-cap and legacy mesh
pre-auth gate rejections close the connection (app close codes 3/4), while mux mesh pre-auth
denials return a stream-scoped structured `Overloaded` error and keep the pooled connection
open. Controls apply at the protocol handler after the QUIC/TLS handshake; relay-only
connections have no observable peer IP (per-key buckets still apply).

Clients pool multiplexed connections per `(NodeId, mux ALPN)` (defaults: idle 20 s, 64
connections; `IrohClientConfig.pool`) and multiplex concurrent directory/inference/stream RPCs
over them; pool idle is shorter than the server mux idle timeout (30 s), and server stream
backpressure (`max_concurrent_streams`, default 16) is bounded by the RPC timeouts. New clients
prefer mux ALPNs and fall back unpooled to legacy ALPNs only when the initial mux connect is
rejected; old peers keep working unchanged with legacy single-stream handlers. The gateway
accepts `stream_options.include_usage` (usage is always emitted on the verified finish chunk)
and `n: 1`; other `n` values return HTTP 400 `invalid_request_error`.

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

# 4. Start private mesh nodes (mesh mode requires an existing worker key via --identity-key
#    or a pre-existing --state-dir worker.key; mesh never creates worker.key; public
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
`--invite-id`. `serve --mesh-invite` requires the matching existing worker key
(`--identity-key` or a pre-existing `--state-dir` `worker.key`; mesh mode never creates one),
rejects wrong-mesh/expired/tampered tokens and revoked own membership/invite before binding or
starting the engine, and uses a fresh delegated client key for its gateway (persistent
`client.key` when `--state-dir` is set, ephemeral otherwise) so the local coordinator can query
its own worker over mesh ALPNs without iroh self-connect. Mesh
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
- M4-E-2 localhost QUIC tests cover mux ALPN concurrent/sequential streams, streaming idle
  close, active-stream idle suppression + timer restart, server stream-cap backpressure,
  malformed/cancelled/stopped stream scoping, churn limit and counter reset, task panic code 5
  + sibling accounting/budget, stalled-reader writer timeout + RESET/credit reclaim + sibling
  survival, mesh mux pre-auth structured denials (inference/stream/directory), legacy ALPN
  close-after-grace + cross public/mesh mux ALPN isolation, pool reuse/concurrency/stale
  generation/close_all races/failed-connect cleanup/capacity eviction/full-pool fail-closed/
  lazy idle replace/cancelled-entry purge, client open-stream retry + fresh no-retry error
  mapping, queued `open_bi` timeout coverage, legacy inference/stream/directory v2/v1 and mesh
  inference/stream fallback (unpooled, no downgrade on timeout/post-connect/pool-full/closed),
  gateway `stream_options` true/false/absent + `n` validation, and `bench-net` defaults,
  streaming, validation and mock-server integration. Workspace: **427 passed + 7 ignored**;
  env-gated real tests 5/5 llama + 2/2 iroh `real_llama` (public + mesh, now pooled mux)
  passed; public two-process and private-mesh four-node CLI smokes re-ran clean (non-stream +
  SSE verified, no leftover llama-server).
- Local `bench-net` loopback evidence (unoptimized dev build, localhost, 8 max tokens,
  mock/real nodes; local evidence only, not WAN): mock non-stream 20 requests concurrency 2
  warmup 1 → wall 2802.861 ms, 7.136 req/s, p50 0.776 ms / p95 4.857 ms / p99 5.394 ms,
  160 signed tokens, 57.085 tok/s, 22 overload rejections / 5 retried requests (default key
  burst 16 @ 500 ms), pool opened 2 / reused 42 / open 2; mock stream 4 requests concurrency 2
  warmup 1 → wall 3.143 ms, p50 0.666 ms / p99 0.774 ms, 32 signed tokens, 32 deltas, 1272.787
  req/s; real SmolLM2 non-stream 3 requests concurrency 1 warmup 1 → wall 180.402 ms, p50
  58.879 ms / p95 65.473 ms, 24 signed tokens, 133.036 tok/s; real streaming 2 requests
  concurrency 1 warmup 1 → wall 81.809 ms, p50 40.205 ms, 16 signed tokens, 14 deltas, pool
  reused 2 / opened 2.

- M5-A localhost evidence (reference shard engine only; no speedup/WAN/LLM-quality claim):
  27 `tensornet-node` ring tests cover 2/3-node LocalNetwork rings matching whole `ReferenceShardEngine`,
  heterogeneous 4+3+1 splits, fit-first whole preference, preflight/context clamp, exact oracle/wrong/
  mixed draft rollback counts, invalid/timed-out draft fatality, token0/max_tokens=1 streaming,
  consumer-close/drop and coordinator-future-abort cleanup, non-stream/streaming hot-spare retries,
  close-failure/timeout exclusion, all-node failure attempts, concurrent requests, wire-valid/invalid
  tamper and digest/signer/range attribution, and transcript link breaks; 12 `tensornet-iroh` QUIC
  `tests/shard.rs` tests cover 2/3-stage rings, streaming with oracle speculation, pooled reuse and
  server metrics, session flow incl. Rollback, overload/per-peer/global quotas, malformed sibling
  isolation, timeout reset/reuse, hot-spare, invalid reply/internal sanitization and self-revocation
  denial; engine reference tests cover goldens, whole-vs-splits and rollback; 2 tests in the
  31-test mesh suite cover shard-unavailable no-dial and cross public/mesh ALPN isolation. Local
  loopback only; env-gated real llama tests and CLI smokes are whole-model regression evidence.

Env-gated real tests:

```sh
export TENSORNET_TEST_GGUF=/path/to/model.gguf
export TENSORNET_TEST_LLAMA_SERVER=/path/to/llama-server
cargo test -p tensornet-llama -- --ignored --nocapture
cargo test -p tensornet-iroh --test real_llama -- --ignored --nocapture
```

## What works in M6-B — and what is still deferred

| Area | Status in M6-B | Where |
|---|---|---|
| Canonical encoding + limits | **Real** — postcard, schema versioning, trailing bytes rejected; shared limits (64 messages, 256 KiB/content, 1 MiB total, model id `[A-Za-z0-9._-]{1,64}`); validating `RequestId` deserialization | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Persistent identity store | **Real (M4-A/B)** — 38-byte `TNID` v1 keys, atomic hard-link `0600` creation, owner/private-parent checks, `O_NOFOLLOW` + `dev`/`ino` TOCTOU guard, concurrent convergence, zeroizing/redacted `TransportSecret` (`zeroize` crate), no seed leakage | `tensornet-identity` |
| Signed node manifests | **Real (M4-A/B/D-1)** — schema 1, `tensornet.manifest.v1` signature, TTL `<= 7d` (default 24 h), 5 min skew; `issued_unix_ms` doubles as monotonic freshness sequence enforced by `DirectoryCache` (stale rejected, equal-issue signature tie-break); verified on registration/refresh, bootstrap, gossip, and coordinator view filtering | `tensornet-net::manifest`, `tensornet-net::directory`, `tensornet-node`, `tensornet-iroh` |
| Signed revocation | **Real (M4-D-1)** — `Revocation`/`SignedRevocation` schema 1 under `tensornet.revocation.v1`, self-signed only for this public record (mesh-authority revocations are separate below), reasons retired/compromised/superseded, permanent, 5 min future-skew check; canonical one-record-per-node merge; bounded 64 remote entries + pinned own-identity slot; `tensornet revoke` token + `serve --p2p --revocation`; enforced by coordinator, `LocalNetwork`, `IrohClient`, and `IrohNode` (including runtime self-revocation even when the remote revocation cache is full) | `tensornet-net::revocation`, `tensornet-net::directory`, `tensornet-iroh`, `tensornet-node`, `tensornet-cli` |
| Signed mesh invitations, authority revocations + delegation | **Real (M4-D-2)** — `tensornet-net::mesh`: `MeshId` = authority node id; `MeshInvite`/`SignedMeshInvite` (`tensornet.mesh.invite.v1`, identity-bound `invitee`, 16-byte nonce, TTL <= 30 days, 5 min skew, expiry), `MeshRevocation`/`SignedMeshRevocation` (`tensornet.mesh.revocation.v1`, subject `Member(NodeId)` or `Invite(nonce)`, permanent, frozen schema-1 order, canonical earliest `(issued, signature)`), `MeshDelegation` (`tensornet.mesh.delegate.v1`, invitee proof binding ephemeral delegate), paired `MeshMember`, `MeshDirectoryView`, canonicalization helper; tokens `tensornet-mesh-invite-v1:` / `tensornet-mesh-revoke-v1:` (max 4 KiB, structure on decode, crypto/time at use) | `tensornet-net::mesh`, `tensornet-iroh::ticket`, `tensornet-cli` |
| Private-mesh directory, admission + revocation floor | **Real (M4-D-2)** — dedicated mesh ALPNs `tensornet.directory.mesh.v1`, `tensornet.infer.mesh.v1`, `tensornet.infer.stream.mesh.v1` (public ALPNs untouched; mesh nodes advertise only mesh ALPNs and vice versa); every mesh sync/inference requires a verified delegation tied to QUIC `remote_id`; single-mesh `MeshDirectoryCache` bounded 64 remote members + 64 remote revocation records + pinned own member/up to two own-subject revocations + 64-subject local tombstone floor, expiry pruning, deterministic tie-breaks, `merge_view` whole-mesh-mismatch rejection and merge-outcome anti-resurrection; `MeshCacheHandle`/`bind_mesh_with_cache` share cache between node and client (CLI); mesh limiter/rate buckets keyed by invitee id after admission with pre-auth IP+endpoint gate; revoked/expired own membership fails closed in server + client even at full cache | `tensornet-net::mesh`, `tensornet-iroh::mesh`, `tensornet-iroh::server`, `tensornet-iroh::client` |
| iroh/QUIC P2P transport | **Real (M4-B/C/D-1/D-2/E-1/E-2/M5-A)** — worker endpoint TLS key == `NodeId`; legacy single-stream wire v2/stream/directory/mesh ALPNs preserved; seven mux ALPNs (four public incl. `ALPN_SHARD_MUX`, three mesh) carry wire/shard frames over concurrent bidirectional streams (server `max_concurrent_streams` default 16 + QUIC bidi cap, uni streams disabled, idle close 30 s, stream-scoped malformed/cancel/reset, panic close code 5, structured mesh pre-auth denials); pooled client (`ConnectionPoolConfig` idle 20 s / max 64, one entry per node+ALPN, RAII leases, lazy idle/LRU eviction, generation-safe invalidation, fail-closed full pool, stats) with RPC-timeout-covered queued `open_bi` and Connect-only unpooled legacy fallback; bounded peer/revocation/mesh tokens | `tensornet-iroh` |
| Abuse controls + server metrics | **Real (M4-E-1/E-2)** — `AbuseConfig` defaults validated before bind (connections 64/32/8; inference 8/4/2; directory 16/8/4; mesh-auth 16/8/4; rate buckets and abort budget table in `docs/architecture.md`); integer token buckets with atomic IP+key debit, bounded fail-closed tables (`max_tracked_rate_keys` 4096), idle-full/partial-remainder semantics, request-key prune exclusion and no-reinsert refunds; legacy pre-auth gate closes codes 3/4, mux pre-auth gate returns per-stream structured Overloaded errors without closing the pooled connection; concurrency-first gates preserving overload messages; abort budget reserve/refund with `InferenceAccounting` guard (exactly-once settlement, deterministic under abort/panic), typed writer/terminal outcomes and explicit send resets; `IrohNode::metrics()`/`ServerMetricsSnapshot` (26 fields incl. `streams_active`, `streams_accepted_total`, `connections_idle_closed_total`) with quiescent partition accounting; wire frames unchanged | `tensornet-iroh::abuse`, `metrics`, `limiter`, `server`, `pool` |
| Connection pool + RPC routing | **Real (M4-E-2/M5-A)** — shard RPCs use the same pool keyed by `(node, ALPN_SHARD_MUX)` with no legacy fallback; `tensornet-iroh::pool`, `IrohClientConfig.pool`, `IrohClient::pool_stats()`; per-`(NodeId, mux ALPN)` entries with `connect_lock` single-flight, healthy reuse while leased or before idle timeout, actual-taken replacement counting, failed-connect/cancelled-connect empty-entry cleanup, LRU eviction of sole-Arc idle entries, pool-full fail-closed, `close_all` lock-ordered store/cleanup race safety, generation-safe lease drops/invalidate; client exchanges use reset/stop guard on timeout/cancel/protocol error; directory v2 → legacy v2 → v1 only on Connect, inference/stream and mesh analogous, timeout/pool-full/closed/post-connect errors never downgrade; open retry once only for reused leases | `tensornet-iroh::pool`, `client` |
| Network benchmark `bench-net` | **Real (M4-E-2)** — `tensornet bench-net --peer <ticket>` with prompt/model/max-tokens/requests/concurrency/warmup/stream/offline/bind/json; verifies every response's request id, single receipt chain (`verify_chain` with model layers), signer == peer, manifest `verify_at(now)`, model/engine/input/output digests, `completion_tokens == signed accepted_tokens <= max_tokens`; retries only rate/in-flight `Overloaded` with 50→500 ms backoff inside 150 s per-request deadline and reports retry/overload counts; latency min/p50/p95/p99/max, throughput, signed-token tok/s, deltas, directory ms, pool stats; local loopback evidence below, WAN support without WAN claims | `tensornet-cli`, `tensornet-trust` |
| Directory freshness + gossip | **Real (M4-D-1/M6-B)** — `DirectoryCache` bounded 64 remote manifests + 64 remote revocations (plus pinned own manifest/revocation slot); v2 single request/response snapshot sync (offers merge revocations before manifests; response must contain responder's own valid manifest or own valid revocation; bounded 256 KiB frames via shared packing); client cache persists across queries and optionally across restarts via validated `directory.snapshot` (`from_state`/`load`/`attach_store`/`persist`, expired floor retention, claim guard, `PublishedUnsynced` committed, rollback on pre-rename errors, shared node/client handle in CLI public P2P); enforces anti-rollback + revocation filtering, tries v2 then falls back to v1 on connect failure; legacy v1 handler still serves cached non-revoked manifests; straggler grace 1.5 s + 6 s directory timeout preserved | `tensornet-net::directory`, `tensornet-iroh::directory`, `tensornet-iroh::server`, `tensornet-iroh::client` |
| Wire contract | **Real (M4-A/C)** — framed v2 (length + version + postcard body) for Request/Response/Error/StreamChunk (schema unchanged; chunks used on `tensornet.infer.stream.v1`, each chunk round-tripped by `LocalNetwork`); remote-error sanitization; async `read_frame`/`write_frame`; directory protocol v1 separate and v2 additive | `tensornet-net::wire`, `tensornet-iroh::directory` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage; verified across endpoints over QUIC | `tensornet-trust`, tests in `tensornet-iroh` |
| Audit lottery | **Real selection function (single + chain)**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Audit seed + signed local beacon | **Real (M6-A)** — `AuditSeed`/`AuditSeedSource`, `DemoAuditSeedSource`, signed local demo `LocalBeacon` (`tensornet.beacon.v1`, monotonic round, OS seed, Ed25519, `InvalidBeacon`, seed/beacon binding), `AuditSelector::selects`; single-operator self-attested only, no public beacon/VRF/freshness/anchor | `tensornet-trust` |
| Audit records + deterministic replay + evidence store | **Real (M6-A/B)** — `tensornet-audit` bounded `AuditRecord` (schema 1, universal envelope validation, stage coverage/cost/seed checks, canonical `audit_id`), `RingTrace` forward/rollback ops, `DeterministicReplay` exact mock whole + reference whole/ring replay (speculation/rollback, transcript digests, single stage loop, replay bounds/sequence cap before engine work), canonical reserved-profile checks, error/culprit classification; **`AuditStore`** bounded deduped snapshot+WAL evidence with FIFO cap, threshold compaction, claim guard, query/export and explicit replay verification; no audit wire RPC/auditor pool | `tensornet-audit` |
| Coordinator audit gate + canary | **Real (M6-A/B)** — `audit_completion` (non-forced bps 0 skip, seed validate → Trust, selection, record validate, **optional durable audit store append before replay**, replay; `Verified`/`Unavailable`/`NotSelected`), attributed `Mismatch` slash only (single ledger lock, min(stage cost, stake), no settlement), store failure `NodeError::AuditStore` without replay/slash/settlement, streaming disconnect guard raced/rechecked before settlement, reserved-id canonical profile filtering across `models()`/resolution/candidates, contextual output-size guard, effective context record, `canary_probe` forced replay; selected unsupported settles `Unavailable` | `tensornet-node` |
| Local crash-safe store + restart safety | **Real (M6-B)** — `tensornet-store` 0700 dir/lock/claim guard, checksummed WAL (84-byte header, torn tail vs fail-closed corruption, checked sequence/caps), atomic snapshot rename commit point with caller generation/last-seq envelope, private file/TOCTOU checks, sorted UTF-8 listing (no entry-count cap); local ledger and bounded audit evidence store with compaction/generation rotation, validated directory/mesh snapshot persistence (expired floors, remote caps, tombstones, invite rotation), iroh state constructors/shared cache handles/own-manifest refresh skip, CLI `--state-dir`; local single-writer only (no replication/rate persistence; residuals in threat model) | `tensornet-store`, `tensornet-ledger`, `tensornet-audit`, `tensornet-net`, `tensornet-node`, `tensornet-gateway`, `tensornet-iroh`, `tensornet-cli` |
| Credits + stake ledger | **Real (M2/M6-B)** — atomic single and batch work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; optional local `Ledger::open(Arc<Store>)` snapshot+WAL with pre-apply persistence, one-record batch atomicity, automatic compaction thresholds with generation rotation and claim guard; `Ledger::new()` remains in-memory | `tensornet-ledger` |
| Activation + transcript | **Real (M5-A)** — private-field validated finite `ActivationTensor` (F32Le/F16Le safe-Rust RNE, NaN/Inf/F16 overflow rejected, 4096×4096/1,048,576 element caps, validating Deserialize), shared `ShardForwardInput`/`Output` validation, incremental `ShardTranscript` framing (raw domain, then `u64_be(len)`, then postcard tensor) | `tensornet-core::activation`, `shard`, `tensornet-crypto::transcript` |
| Reference shard engine + draft oracle | **Real (M5-A, deterministic toy)** — `ShardEngine` (`open/forward/rollback/close`, per-session KV, caps 256 sessions/300 s engine TTL, cancel atomicity), `DraftProposer`, `ReferenceShardEngine` exact fixed-order f32 math (no FMA/transcendentals; weights/embeddings/positional/proj derived via BLAKE3 domains), tokenizer/detokenizer/argmax, whole-vs-all-splits bit-exact, KV rollback, whole `Engine` + per-token stream, `ReferenceDraftProposer` greedy oracle; golden digest/token outputs | `tensornet-engine::shard` |
| Fit-first placement | **Real (M5-A)** — whole-model best-fit first (unchanged); when none fits, reference-compatible contiguous layer ring with checked MiB formula, largest-usable greedy cover, deterministic `(usable desc, NodeId asc)`, exclusions, dedup, `InsufficientShardedMemory` fields; non-reference no-whole-fit keeps existing `InsufficientMemory` | `tensornet-sched` |
| Worker shard sessions | **Real (M5-A)** — caller ownership (QUIC remote id via `shard_from`), global 128 / per-peer 16 quotas, call-driven 120 s TTL, `Opening/Active/Closed` phase mutex, retained Closed entries/tombstones until engine close, RAII map guards on cancellation, orphan engine session recovery, fail-closed engine/transcript/output errors, always-terminal Finalize signing `ReceiptBody` and closing engine, idempotent absent Close cleanup | `tensornet-node::shard` |
| Ring coordinator | **Real (M5-A, reference model only)** — fit-first `PreparedPlacement` (whole vs ring), preflight prompt/sequence/context clamp, Open/Prompt/Tokens/Finalize chains with producer-stage attribution, speculative K+1 (`with_speculation`, oracle/wrong/mixed/invalid draft handling, rollback K-j), token0-first streaming, cancellation race per RPC/draft, 150 s RPC/draft and 2 s cleanup timeouts, hot-spare replan excluding failed/close-failed nodes, partial-finalize close/reopen, strict chain/signer/range/model/engine/digest/token verification, per-stage batch settlement, chain audit, RAII drop Close cleanup | `tensornet-node::ring`, `lib` |
| Ledger + audit chain | **Real (M5-A)** — `settle_work_batch` atomic multi-worker settlement (empty no-op, zero/self errors, first-seen duplicate aggregation, checked total/earned overflow, one Spend(total)+Earns journal); `AuditSelector::is_selected_chain` domain `tensornet.audit-chain.v1` with same threshold math; demo seed not a beacon | `tensornet-ledger`, `tensornet-trust` |
| Public shard transport | **Real (M5-A)** — `ALPN_SHARD_MUX` public-only (4 public mux + 4 legacy = 8 public ALPNs; mesh 6 unchanged), pooled `IrohClient::shard` no legacy fallback, server shares inference admission/rate/abort-budget/request-timeout/RPC accounting/metrics, guarded replies, reader frame cap 5 MiB + churn/reset isolation, mesh unavailable/denied | `tensornet-net::shard`, `tensornet-iroh` |
| Coordinator checks | **Real (M4-D-1/M6-A/B)** — consumes `Directory::directory_view`, verifies revocations and manifests at current time, excludes validly revoked nodes and non-canonical reserved-profile entries before unique-model/conflict/placement/preauthorization, validates all-model context hints, then verifies receipt signer/chain/digests/token counts; selected completions/canary run replay before settlement (attributed `Mismatch` slash/no settlement, `Unavailable` settles, non-Mismatch errors reject without slash), streaming disconnect guard is raced/rechecked through audit, output size bounded; works over loopback or QUIC. Streaming adds `prepare_chat` preflight (no worker RPC), zero-delta-only fallback, no cross-node mixing, verification/settlement only at completion, cancellation suppresses settlement | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3) + streaming (M4-C)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog; `generate_stream` bounded deltas, llama.cpp SSE with `include_usage`, incremental chunked HTTP reader, hostile-stream caps, retry-once only before first delta, cancellation drops the HTTP stream | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real (M4-C/E-2/M5-A/M6-A/M6-B)** — OpenAI-compatible JSON + incremental SSE; multi-stage outcomes add `x_tensornet.ring` (stage order, ranges, cost, signer, accepted tokens; omitted for single-node JSON); `x_tensornet.audit_replay` (`not_selected`/`verified`/`unavailable`) always alongside `audit_selected` in JSON and SSE finish (no audit record/id exposed); `verified: true` remains receipt binding only; `NodeError::Audit` → 502 `verification_failed`; content deltas as produced, final finish chunk with usage + verified metadata after verification/settlement, then `[DONE]`; mid-stream failure emits one error event with no finish/`[DONE]`; `NodeError::Ledger` persistence/corrupt sanitized to 500 `ledger_error`, `NodeError::AuditStore` to 500 `audit_store_error` (no local paths); preflight HTTP errors preserved, OpenAI-shaped errors; accepts `stream_options.include_usage` true/false (usage always emitted) and `n` absent/1; `n != 1` rejected with HTTP 400 `invalid_request_error` exact message | `tensornet-gateway` |
| CLI | **Real (M4-D-2/E-1/E-2/M6-A/B)** — `demo`, `serve`, `bench`, `bench-net`, `id`, `revoke`, `mesh init\|invite\|revoke`, `--model`, `--identity-key`, `--state-dir`, `--p2p`, `--p2p-offline`, `--p2p-bind`, `--peer`, `--revocation`, `--mesh-invite`, `--mesh-revocation`, `--json`, graceful Ctrl-C, miette errors; `--state-dir` adds persistent worker/client keys, ledger, audit store and P2P directory/mesh caches (shared node cache handles, client NodeKey endpoint secret) with locked/insecure/corrupt/claimed-state help; demo JSON adds `audit_replay` + `audit_id` (64-hex or null), receipt line uses audit status helper, `NodeError::Audit`/`AuditStore`/`Ledger` help; mesh serve requires an existing identity key, validates tokens/own revocation before bind/engine, delegates a client endpoint against the shared mesh cache; P2P/mesh `serve` enables M4-E-1/E-2 abuse-control/mux defaults with no new flags; `serve` gateway streams incrementally (local or P2P/mesh) | `tensornet-cli` |
| Transport | **Real iroh/QUIC (M4-B/C/D-1/D-2/E-1/E-2/M5-A) + mock loopback** — legacy non-streaming/stream/directory-v1/v2/mesh ALPNs plus seven multiplex ALPNs (public shard public-only); pooled multiplexed client with timeouts covering queueing/open/retry/exchange; Connect-only unpooled legacy fallback; abuse controls, metrics, stream-scoped cancellation/reset and prompt cancellation on all ALPNs; localhost QUIC tests with relays/DNS disabled; online mode uses n0 relays/Pkarr; `bench-net` local loopback evidence only (no WAN claim) | `tensornet-iroh`, `tensornet-net` |

Not in M6-B / still deferred: WAN/scale benchmark claims (the tool supports WAN; only local
loopback numbers are claimed); `n>1` multi-choice streaming (rejected explicitly); a
background client pool reaper (idle replacement is lazy on acquire plus server idle close 30 s
and explicit `close_all`), pooling for legacy peers (unpooled fallback only), and capability
caching for legacy peers; partial billing/settlement for aborted streams (abort budget only;
llama.cpp backend compute may continue briefly after our local future/HTTP stream is dropped
until it observes the closed socket, notably during pre-first-token prompt processing);
pre-handshake connection/rate filtering (limits apply at the protocol handler after QUIC/TLS;
handshake floods rely on iroh/noq bounds); per-IP limits on relay-only connections (peer IP
unobservable; per-key buckets still apply) and IPv6 `/64`/NAT-shared IP buckets; distributed
Sybil sources can still fill bounded rate tables or spread load beyond per-IP/per-key caps
(tables fail closed; M6 Sybil resistance); gateway HTTP rate limits; persisted
rate/abort/connection/metrics state (M6; directory/mesh/revocation/ledger/audit state is now
persisted locally under `--state-dir`); replicated ledger/global economy and global starter
pool; multi-mesh membership per process (one mesh per node/client; research note in
`docs/roadmap.md`); standalone embedders binding separate node/client caches without
`bind_mesh_with_cache`/shared `MeshCacheHandle`/`DirectoryCacheHandle` (each enforces only
observations it has received; snapshot claims fail closed within one store); mesh inference
admission does not check manifest expiry and an in-flight stream is not aborted mid-stream on
expiry/revocation (next request fails closed); a compromised invitee key can still mint delegate
endpoints (per-invitee rate/abort/concurrency plus per-IP/global caps bound it); public
revocation authority/device-bound keystore for stolen public keys (M6); GGUF artifact
download/provenance; native llama.cpp shard adapter, mesh-mode sharding, generic non-reference
tokenizer contract, cross-token overlap, KV checkpoint migration (M5-B); llama.cpp/quantized
replay tolerance, public randomness beacon/VRF, audit wire RPC, auditor pool/bonds/two-auditor
rule and third-party slashing (M6); TEE/crypto privacy tiers, economics and OS syscall sandbox
(M6); M5-A ring evidence/limitations and M6-A/M6-B audit/persistence residuals (single-operator
self-attested local beacon, coordinator-local trace/slashing, `Unavailable` settles without
compute verification, untrusted record decoding needs caller size caps, local single-writer
non-replicated state, no disk-loss/whole-directory rollback/same-user protection, deleting
`client.key`/state dir resets starter, audit load envelope/ID validation only, remote-offer
snapshot write amplification, backward-clock fail-closed, invite-rotation cap failure) are
documented in `docs/roadmap.md` and `docs/threat-model.md`; custom relay deployment and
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
tensornet-node   Coordinator (whole + ring/speculation) ── Directory + NodeTransport ──► ┬ LocalNetwork (loopback)
        │          (verified views, no revoked nodes; ring/shard coordinator)             └ IrohClient (QUIC, mux + pool, M4-B..M5-A)
        │                                                                     │  │
        │ placement / verify / settle                                         │  └─ Directory ALPNs (legacy + mux; gossip/revocations; mesh)
        ├── tensornet-sched   (fit-first whole-model + ring placement)      └─ Infer ALPNs (legacy + mux; stream; mesh with auth)
        ├── tensornet-trust   (receipt chain, seed/beacon, single/chain audit)  └─ Shard ALPN (public-only ALPN_SHARD_MUX; pooled)
        ├── tensornet-audit   (audit record + deterministic replay/canary)
        ├── tensornet-ledger  (credits + stake + batch settlement)                 │
        ├── tensornet-crypto  (Ed25519, BLAKE3, receipts, ShardTranscript)         ▼
        │        ▲                                                          iroh Endpoint (NodeId == EndpointId)
        │        └── tensornet-identity (TNID key files, 0600, TransportSecret)    │ Router
        ▼                                                          Worker ── Engine ──┬─ MockEngine
tensornet-core   (no I/O: types/activation/shard I/O, postcard, limits, validation)  ├─ LlamaServerEngine
                                                                                     └─ ReferenceShardEngine (deterministic toy)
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

- [docs/architecture.md](docs/architecture.md) — crate graph, M4-A..M4-E-2 foundations, M5-A ring, M6-A audit seed/beacon/records/replay/coordinator gate/canary/gateway status, **M6-B `tensornet-store`/durable ledger/audit store/directory+mesh snapshot persistence/iroh handles/CLI state dir**, request lifecycle, llama.cpp supervision, limits
- [docs/protocol.md](docs/protocol.md) — wire v2 + directory v1/v2 + mesh frames, M5-A activation/transcript/shard wire/ring/receipts/batch settlement/chain audit/gateway ring metadata, M6-A audit records/seed/beacon/replay gate/canary/audit_replay metadata, **M6-B local store/WAL/snapshot formats, ledger/audit/directory/mesh state files and claim generation rules (no wire change)**, legacy/mux ALPNs, pool/fallback/timeouts, peer/revocation/mesh tokens, manifests, revocations, invites, delegations, mesh cache, identity, receipt schema, HTTP/SSE
- [docs/threat-model.md](docs/threat-model.md) — assets, M4-A..M6-B mitigations with regression tests, explicit M5-B/M6 gaps and milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M5-A + M6-A/M6-B delivered, M5-B/M6 plan and multi-mesh research note

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
