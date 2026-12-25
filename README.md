# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M4-D-1 — directory freshness, signed revocation and bounded gossip.**
> M4-D-1 hardens the directory layer while keeping `NodeManifest` schema 1, wire v2,
> directory v1, streaming, and the M2–M4-C trust loop:
> - bounded `DirectoryCache`/`DirectoryView` in `tensornet-net` keep freshness and revocation
>   state across queries: signed `issued_unix_ms` is the monotonic sequence (older manifests
>   are rejected as stale, equal-issue conflicts resolve deterministically by signature
>   bytes), caches hold at most 64 remote manifests + 64 remote revocations (plus a pinned
>   own-identity slot for the node's own manifest/revocation that can never be crowded out),
>   and expiry is enforced;
> - signed self-revocations (`tensornet.revocation.v1`, permanent, self-signed only) remove a
>   node's manifest, block its re-advertisement, and propagate via gossip; coordinators,
>   `LocalNetwork`, `IrohClient`, and a running `IrohNode` all fail closed once a revocation
>   is known (a revoked running node drops its own manifest, serves its own revocation in v2
>   snapshots, and rejects inference);
> - new directory ALPN `tensornet.directory.v2` exchanges one bounded snapshot
>   request/response per peer (offers merge revocations before manifests; responses must
>   include the responder's own valid manifest or own valid revocation; frames stay within
>   256 KiB via shared packing) so records spread transitively through peer caches while old
>   v1 peers keep working through automatic v1 fallback;
> - CLI `tensornet revoke --identity-key <path> [--reason retired|compromised|superseded]`
>   prints a copyable `tensornet-revoke-v1:...` token; `serve --p2p --revocation <token>`
>   (repeatable) verifies and seeds it on both the node server and client.
>
> Still out of scope: invitations/private meshes and mesh-authority revocation (M4-D-2),
> persisted directory/revocation state, public revocation authority/OS keystore for stolen
> keys (M6), connection pooling/reuse and abuse controls (M4-E/M6), sharded ring (M5),
> privacy tiers/economics and OS sandboxing (M6). Model **artifacts** are not transferred:
> signed node manifests advertise model digests, which the coordinator verifies before use,
> and receipts bind them. Gossip carries manifests and revocations only (no dial addresses), so
> offline direct discovery of newly gossiped nodes still needs tickets; old v1 peers neither
> understand nor propagate revocations.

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

Env-gated real tests:

```sh
export TENSORNET_TEST_GGUF=/path/to/model.gguf
export TENSORNET_TEST_LLAMA_SERVER=/path/to/llama-server
cargo test -p tensornet-llama -- --ignored --nocapture
cargo test -p tensornet-iroh --test real_llama -- --ignored --nocapture
```

## What works in M4-D-1 — and what is still deferred

| Area | Status in M4-D-1 | Where |
|---|---|---|
| Canonical encoding + limits | **Real** — postcard, schema versioning, trailing bytes rejected; shared limits (64 messages, 256 KiB/content, 1 MiB total, model id `[A-Za-z0-9._-]{1,64}`); validating `RequestId` deserialization | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Persistent identity store | **Real (M4-A/B)** — 38-byte `TNID` v1 keys, atomic hard-link `0600` creation, owner/private-parent checks, `O_NOFOLLOW` + `dev`/`ino` TOCTOU guard, concurrent convergence, zeroizing/redacted `TransportSecret` (`zeroize` crate), no seed leakage | `tensornet-identity` |
| Signed node manifests | **Real (M4-A/B/D-1)** — schema 1, `tensornet.manifest.v1` signature, TTL `<= 7d` (default 24 h), 5 min skew; `issued_unix_ms` doubles as monotonic freshness sequence enforced by `DirectoryCache` (stale rejected, equal-issue signature tie-break); verified on registration/refresh, bootstrap, gossip, and coordinator view filtering | `tensornet-net::manifest`, `tensornet-net::directory`, `tensornet-node`, `tensornet-iroh` |
| Signed revocation | **Real (M4-D-1)** — `Revocation`/`SignedRevocation` schema 1 under `tensornet.revocation.v1`, self-signed only, reasons retired/compromised/superseded, permanent, 5 min future-skew check; canonical one-record-per-node merge; bounded 64 remote entries + pinned own-identity slot; `tensornet revoke` token + `serve --p2p --revocation`; enforced by coordinator, `LocalNetwork`, `IrohClient`, and `IrohNode` (including runtime self-revocation even when the remote revocation cache is full) | `tensornet-net::revocation`, `tensornet-net::directory`, `tensornet-iroh`, `tensornet-node`, `tensornet-cli` |
| iroh/QUIC P2P transport | **Real (M4-B/C/D-1)** — worker endpoint TLS key == `NodeId`; non-streaming inference over wire v2 on `tensornet.infer.v2`, streaming on `tensornet.infer.stream.v1`, directory v2 gossip on `tensornet.directory.v2` with legacy v1 fallback; one RPC per connection; timeouts; global + per-peer in-flight limits; bounded peer + revocation tokens | `tensornet-iroh` |
| Directory freshness + gossip | **Real (M4-D-1)** — `DirectoryCache` bounded 64 remote manifests + 64 remote revocations (plus pinned own manifest/revocation slot); v2 single request/response snapshot sync (offers merge revocations before manifests; response must contain responder's own valid manifest or own valid revocation; bounded 256 KiB frames via shared packing); client cache persists across queries, enforces anti-rollback + revocation filtering, tries v2 then falls back to v1 on connect failure; legacy v1 handler still serves cached non-revoked manifests; straggler grace 1.5 s + 6 s directory timeout preserved | `tensornet-net::directory`, `tensornet-iroh::directory`, `tensornet-iroh::server`, `tensornet-iroh::client` |
| Wire contract | **Real (M4-A/C)** — framed v2 (length + version + postcard body) for Request/Response/Error/StreamChunk (schema unchanged; chunks used on `tensornet.infer.stream.v1`, each chunk round-tripped by `LocalNetwork`); remote-error sanitization; async `read_frame`/`write_frame`; directory protocol v1 separate and v2 additive | `tensornet-net::wire`, `tensornet-iroh::directory` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage; verified across endpoints over QUIC | `tensornet-trust`, tests in `tensornet-iroh` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real (M4-D-1)** — consumes `Directory::directory_view`, verifies revocations and manifests at current time, excludes validly revoked nodes before unique-model/conflict/placement/preauthorization, then verifies receipt signer/chain/digests/token counts before settling; works over loopback or QUIC. Streaming adds `prepare_chat` preflight (no worker RPC), zero-delta-only fallback, no cross-node mixing, verification/settlement only at completion, cancellation suppresses settlement | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3) + streaming (M4-C)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog; `generate_stream` bounded deltas, llama.cpp SSE with `include_usage`, incremental chunked HTTP reader, hostile-stream caps, retry-once only before first delta, cancellation drops the HTTP stream | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real (M4-C)** — OpenAI-compatible JSON + incremental SSE (role, content deltas as produced, final finish chunk with usage + verified `x_tensornet` after verification/settlement, then `[DONE]`; mid-stream failure emits one error event with no finish/`[DONE]`; preflight HTTP errors preserved), OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real (M4-D-1)** — `demo`, `serve`, `bench`, `revoke`, `--model`, `--identity-key`, `--p2p`, `--p2p-offline`, `--p2p-bind`, `--peer`, `--revocation`, `--json`, graceful Ctrl-C, miette errors; `serve` gateway streams incrementally (local or P2P) | `tensornet-cli` |
| Transport | **Real iroh/QUIC (M4-B/C/D-1) + mock loopback** — non-streaming, streaming, and directory v2 ALPNs with v1 directory fallback; localhost QUIC tests with relays/DNS disabled; online mode uses n0 relays/Pkarr; no connection pooling yet | `tensornet-iroh`, `tensornet-net` |

Not in M4-D-1: invitations/private meshes and mesh-authority revocation (M4-D-2), persisted
directory/revocation floors, public revocation authority / device-bound keystore for stolen
keys (M6), connection pooling/reuse and abuse controls/rate limits (M4-E/M6), GGUF artifact
download/provenance, sharding/speculative ring (M5), TEE/crypto privacy tiers and economics
(M6), OS syscall sandbox for the engine (M6), persistence, Sybil resistance, global starter
pool, custom relay deployment/multi-operator bootstrap governance. Also not implemented: SSE
client `stream_options`, `n>1` streaming, streaming output for `tensornet demo`/`bench`, and
WAN/scale streaming benchmarks.

## Architecture at a glance

```
client / OpenAI SDK / CLI
        │
        ▼
tensornet-gateway (axum: /v1/models, /v1/chat/completions, JSON + incremental SSE)
        │
        ▼
tensornet-node   Coordinator ── Directory + NodeTransport (traits) ──► ┬ LocalNetwork (loopback + revocations)
        │          (verified views, no revoked nodes)                  └ IrohClient (QUIC, M4-B/C/D)
        │                                                                     │  │
        │ placement / verify / settle                                         │  └─ Directory ALPN (v1 manifest; v2 gossip+revocations)
        ├── tensornet-sched   (fit-first ranking)                            └─ Infer ALPN (v2; stream v1)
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

- [docs/architecture.md](docs/architecture.md) — crate graph, M4-A foundations, M4-B iroh/QUIC transport, M4-C streaming, M4-D-1 freshness/revocation/gossip, request lifecycle, llama.cpp supervision, limits
- [docs/protocol.md](docs/protocol.md) — wire v2 + directory v1/v2 frames, P2P transport/ALPNs, peer/revocation tokens, signed manifests and revocations, freshness/cache rules, identity format, receipt schema, HTTP/SSE contract
- [docs/threat-model.md](docs/threat-model.md) — assets, M4-A/B/C/D-1 mitigations with regression tests, explicit gaps and target milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M4-D-1 delivered, M4-D-2–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
