# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M4-B — real iroh/QUIC P2P transport (signed manifest bootstrap + wire v2 inference).**
> M4-B makes TensorNet peer-to-peer while keeping the M2–M4-A trust loop:
> - a worker runs an iroh/QUIC endpoint whose TLS identity **is** its TensorNet `NodeId` (same
>   Ed25519 seed via the zeroizing `TransportSecret`); server startup refuses any manifest /
>   endpoint identity mismatch;
> - coordinators fetch signed node manifests from one or more bootstrap peers over a separate
>   directory ALPN (v1 frames, 256 KiB cap, at most 64 manifests; every manifest signature and
>   validity window is verified, invalid extras are ignored, the bootstrap's own manifest is
>   required), then send wire v2 inference over QUIC;
> - per-operation connect / manifest / infer / I/O timeouts, global and per-peer in-flight
>   limits (`Overloaded`), response `request_id` matching, and one RPC per QUIC connection;
> - `tensornet serve --p2p` runs a real node + gateway; `--p2p-offline --p2p-bind ... --peer
>   <ticket>` is direct/LAN mode, while the default online mode uses n0 relays + DNS/Pkarr
>   discovery and waits up to 15 s to come online before printing a ticket. Directory queries
>   use a 1.5 s straggler grace after the first answer and a 6 s overall deadline.
>
> Still out of scope: manifest gossip/revocation/invitations (M4-D), token-by-token gateway
> streaming (M4-C), sharded ring (M5), privacy tiers/economics (M6), and OS syscall sandboxing
> for the engine (M6). Model **artifacts** are not transferred in M4-B: signed node manifests
> advertise model digests, which the coordinator verifies before use, and receipts bind them.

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

From another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"<model-id-from-v1/models>","messages":[{"role":"user","content":"Name the capital of France in one word."}],"max_tokens":12}'
```

Both engines generate greedily (the mock engine is deterministic; llama.cpp requests use
temperature 0, `top_k` 1, seed 0, `cache_prompt: false`). The gateway also accepts
`"stream": true` (SSE ending with `data: [DONE]`); chunks are currently word deltas emitted
after the full verified generation, not token-by-token engine streaming (M4-C).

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
- The env-gated real llama test also passes over iroh QUIC (`tensornet-iroh` `real_llama`
  test).

Env-gated real tests:

```sh
TENSORNET_TEST_GGUF=/path/to/model.gguf \
TENSORNET_TEST_LLAMA_SERVER=/path/to/llama-server \
cargo test -p tensornet-llama -- --ignored --nocapture
```

## What works in M4-B — and what is still deferred

| Area | Status in M4-B | Where |
|---|---|---|
| Canonical encoding + limits | **Real** — postcard, schema versioning, trailing bytes rejected; shared limits (64 messages, 256 KiB/content, 1 MiB total, model id `[A-Za-z0-9._-]{1,64}`); validating `RequestId` deserialization | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Persistent identity store | **Real (M4-A/B)** — 38-byte `TNID` v1 keys, atomic hard-link `0600` creation, owner/private-parent checks, `O_NOFOLLOW` + `dev`/`ino` TOCTOU guard, concurrent convergence, zeroizing/redacted `TransportSecret` (`zeroize` crate), no seed leakage | `tensornet-identity` |
| Signed node manifests | **Real (M4-A/B)** — schema 1, `tensornet.manifest.v1` signature, TTL `<= 7d` (default 24 h), 5 min skew; verified on registration/refresh and at every bootstrap response; servers sign fresh manifests per request | `tensornet-net::manifest`, `tensornet-node`, `tensornet-iroh` |
| iroh/QUIC P2P transport | **Real (M4-B)** — worker endpoint TLS key == `NodeId`; inference over wire v2 on `tensornet.infer.v2`; one RPC per connection; connect/manifest/infer/io timeouts; global + per-peer in-flight limits; bounded peer tickets | `tensornet-iroh` |
| Directory bootstrap | **Real (M4-B)** — separate `tensornet.directory.v1` ALPN, 256 KiB/64-manifest caps, client queries peers concurrently, verifies signatures/validity, drops invalid extras, requires each bootstrap's own manifest, dedupes by latest issue; unreachable bootstraps skipped with 1.5 s straggler grace after first success + 6 s overall directory timeout | `tensornet-iroh`, `tensornet-net::ManifestSource` |
| Wire contract | **Real (M4-A)** — framed v2 (length + version + postcard body) for Request/Response/Error/StreamChunk; remote-error sanitization; async `read_frame`/`write_frame` used by loopback and iroh; directory protocol v1 separate | `tensornet-net::wire`, `tensornet-iroh::directory` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage; verified across endpoints over QUIC | `tensornet-trust`, tests in `tensornet-iroh` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real** — verifies signed manifests, signer, chain, model/engine/messages/output digests, token counts, `completion_tokens <= max_tokens` before settling; works over loopback or QUIC | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real** — OpenAI-compatible JSON + SSE (word-split, post-hoc), OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real** — `demo`, `serve`, `bench`, `--model`, `--identity-key`, `--p2p`, `--p2p-offline`, `--p2p-bind`, `--peer`, `--json`, graceful Ctrl-C, miette errors | `tensornet-cli` |
| Transport | **Real iroh/QUIC (M4-B) + mock loopback** — localhost QUIC tests with relays/DNS disabled; online mode uses n0 relays/Pkarr; no manifest gossip/revocation yet | `tensornet-iroh`, `tensornet-net` |

Not in M4-B: manifest gossip/freshness/revocation/invitations (M4-D), token-by-token gateway
streaming (M4-C), GGUF artifact download/provenance, sharding/speculative ring (M5), TEE/crypto
privacy tiers and economics (M6), OS syscall sandbox for the engine (M6), persistence, Sybil
resistance, global starter pool, custom relay deployment/multi-operator bootstrap governance.

## Architecture at a glance

```
client / OpenAI SDK / CLI
        │
        ▼
tensornet-gateway (axum: /v1/models, /v1/chat/completions, JSON + SSE)
        │
        ▼
tensornet-node   Coordinator ── Directory + NodeTransport (traits) ──► ┬ LocalNetwork (loopback)
        │          (verifies signed manifests)                         └ IrohClient (QUIC, M4-B)
        │                                                                     │  │
        │ placement / verify / settle                                         │  └─ Directory ALPN (manifest v1 frames)
        ├── tensornet-sched   (fit-first ranking)                            └─ Infer ALPN (wire v2 frames)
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
   move only after verification passes.
3. **Never overbill.** The coordinator pre-authorizes `max_tokens * layers`, rejects responses
   whose completion exceeds `max_tokens`, and settles atomically.
4. **Credits are not money.** One-time starter grant, no transfer, no cash-out; slashing burns
   credits instead of unlocking them.
5. **Honest labels.** `public` tier carries no privacy claim; error messages say what failed and
   what to do next; deferred hardening is named, not implied.

Detailed documents:

- [docs/architecture.md](docs/architecture.md) — crate graph, M4-A foundations, M4-B iroh/QUIC transport, request lifecycle, llama.cpp supervision, limits
- [docs/protocol.md](docs/protocol.md) — wire v2 + directory v1 frames, P2P transport/ALPNs, peer tickets, signed manifests, identity format, receipt schema, HTTP contract
- [docs/threat-model.md](docs/threat-model.md) — assets, M4-A/B mitigations with regression tests, explicit gaps and target milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M4-B delivered, M4-C–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
