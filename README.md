# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M4-A — persistent identities, signed node manifests, framed wire contract v2.**
> M4-A lays the transport-independent foundation for peer-to-peer TensorNet while keeping the
> real local llama.cpp worker and the M2/M3 trust loop:
> - `tensornet-identity` stores a node's Ed25519 key in an atomic `0600` `TNID` file
>   (`--identity-key` on `demo`/`serve` keeps the worker `NodeId` stable across restarts);
> - `NodeManifest` is signed (`tensornet.manifest.v1`) with a bounded validity window and is
>   verified at directory registration and again by the coordinator before selection;
> - wire v2 frames (length prefix + version + request/response/error/stream-chunk bodies) with
>   hard size limits, shared message bounds, validated `RequestId` deserialization, and async
>   `read_frame`/`write_frame` over any byte stream; loopback `LocalNetwork` round-trips
>   Request/Response/Error frames through `encode_frame`/`decode_frame` (stream chunks and
>   async framing are unit-tested with in-memory duplex streams).
>
> It is still a **single-node, in-process swarm**: there is **no P2P transport yet** (iroh/QUIC
> is M4-B), no layer-sharded ring (M5), and no privacy tiers/economics hardening (M6).
> OS-level syscall sandboxing (seccomp/Landlock/sandbox-exec) is deferred to M6; the llama.cpp
> engine runs in a separate process with a scrubbed environment, a `0700` runtime directory,
> Unix-socket-only IPC, timeouts, crash restart, and an orphan-killing watchdog.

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

Env-gated real tests:

```sh
TENSORNET_TEST_GGUF=/path/to/model.gguf \
TENSORNET_TEST_LLAMA_SERVER=/path/to/llama-server \
cargo test -p tensornet-llama -- --ignored --nocapture
```

## What works in M4-A — and what is still local or deferred

| Area | Status in M4-A | Where |
|---|---|---|
| Canonical encoding + limits | **Real** — postcard, schema versioning, trailing bytes rejected; shared limits (64 messages, 256 KiB/content, 1 MiB total, model id `[A-Za-z0-9._-]{1,64}`); validating `RequestId` deserialization | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Persistent identity store | **Real (M4-A)** — 38-byte `TNID` v1 keys, atomic hard-link `0600` creation, owner/private-parent checks, `O_NOFOLLOW` + `dev`/`ino` TOCTOU guard, concurrent convergence, no seed leakage | `tensornet-identity` |
| Signed node manifests | **Real (M4-A)** — schema 1, `tensornet.manifest.v1` signature, TTL `<= 7d` (default 24 h), 5 min skew; verified on registration/refresh, filtered again by the coordinator; local swarm refreshes every 12 h | `tensornet-net::manifest`, `tensornet-node` |
| Framed wire contract v2 | **Real (M4-A)** — length-prefix + version header before allocation/decode, request/response/error/stream-chunk frames, remote-error sanitization, async `read_frame`/`write_frame`; loopback `LocalNetwork` round-trips Request/Response/Error, `StreamChunk` + async I/O are unit-tested | `tensornet-net::wire` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage | `tensornet-trust` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real** — verifies signed manifests, signer, chain, model/engine/messages/output digests, token counts, `completion_tokens <= max_tokens` before settling | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real** — OpenAI-compatible JSON + SSE (word-split, post-hoc), OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real** — `demo`, `serve`, `bench`, `--model`, `--identity-key`, `--json`, graceful Ctrl-C, miette errors | `tensornet-cli` |
| Transport | **Mock loopback only** — in-process registry; request, response, and error frames round-trip wire v2; iroh/QUIC is M4-B | `tensornet-net` |

Not in M4-A: iroh/QUIC transport, NAT traversal, real P2P swarm, manifest gossip/revocation
(M4-B/M4-D), token-by-token gateway streaming (M4-C), sharding/speculative ring (M5),
TEE/crypto privacy tiers (M6), OS syscall sandbox for the engine (M6), persistence, Sybil
resistance, global starter pool, signed model provenance.

## Architecture at a glance

```
client / OpenAI SDK / CLI
        │
        ▼
tensornet-gateway (axum: /v1/models, /v1/chat/completions, JSON + SSE)
        │
        ▼
tensornet-node   Coordinator ── Directory + NodeTransport (traits) ──► LocalNetwork (loopback)
        │          (verifies signed manifests)            │              ├─ SignedNodeManifest
        │ placement / verify / settle                     ▼              └─ wire v2 frames
        ├── tensornet-sched   (fit-first ranking)   Worker ── Engine ──┬─ MockEngine
        ├── tensornet-trust   (receipt chain, audit)                  └─ LlamaServerEngine (M3)
        ├── tensornet-ledger  (credits + stake)                              │ Unix socket, 0700 dir
        ├── tensornet-crypto  (Ed25519, BLAKE3, receipts)                    ▼
        │        ▲                                                   llama-server child + GGUF
        │        └── tensornet-identity (TNID key files, 0600)       [--identity-key]
        ▼
tensornet-core   (no I/O: types, postcard codec, shared limits, validation)
```

Dependency rule: `tensornet-core` has no workspace dependencies and no I/O; everything else
depends downward. `unsafe_code = "forbid"` is set workspace-wide for TensorNet crates.
`llama-server` is third-party native code executed as a separate, supervised child process.
Wire v2 (`tensornet-net::wire`) is transport-ready (`AsyncRead`/`AsyncWrite`) but only
`LocalNetwork` uses it until the iroh/QUIC transport lands in M4-B.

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

- [docs/architecture.md](docs/architecture.md) — crate graph, M4-A identity/manifest/wire foundations, request lifecycle, llama.cpp supervision, limits
- [docs/protocol.md](docs/protocol.md) — wire v2 frame layout, signed node manifest, identity file format, receipt schema, shared limits, HTTP contract
- [docs/threat-model.md](docs/threat-model.md) — assets, M4-A mitigations with regression tests, explicit gaps and target milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M4-A delivered, M4-B–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
