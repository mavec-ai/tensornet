# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M3 — real llama.cpp worker behind the `Engine` trait, running locally.**
> M3 replaces the mock engine with a supervised `llama-server` child process that serves a
> real GGUF model over a private Unix domain socket. Receipts bind the BLAKE3 digest of the
> GGUF file and the engine build/config; the coordinator verifies them before settling
> in-memory credits. It is still a **single-node, in-process swarm**: there is no P2P network
> yet (M4), no layer-sharded ring (M5), and no privacy tiers/economics hardening (M6).
> OS-level syscall sandboxing (seccomp/Landlock/sandbox-exec) is deferred to M6; M3 isolates
> the engine in a separate process with a scrubbed environment, a `0700` runtime directory,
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
after the full verified generation, not token-by-token engine streaming (M4).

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

## What works in M3 — and what is still local or deferred

| Area | Status in M3 | Where |
|---|---|---|
| Canonical wire encoding | **Real** — postcard, schema-versioned, trailing bytes rejected | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage | `tensornet-trust` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production needs a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real** — verifies signer, chain, model/engine/messages/output digests, token counts, `completion_tokens <= max_tokens` before settling | `tensornet-node` |
| Engine | **Real llama.cpp worker (M3)** + deterministic mock — process-isolated `llama-server`, GGUF manifest pinned to BLAKE3, greedy decoding, crash restart, watchdog | `tensornet-llama`, `tensornet-engine` |
| Gateway | **Real** — OpenAI-compatible JSON + SSE (word-split, post-hoc), OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real** — `demo`, `serve`, `bench`, `--model`, `--json`, graceful Ctrl-C, miette errors | `tensornet-cli` |
| Transport | **Mock loopback** — in-process registry; every message still round-trips the wire codec | `tensornet-net` |

Not in M3: OS syscall sandbox for the engine (M6), sockets/QUIC/iroh, NAT traversal, real P2P
swarm, token-by-token gateway streaming (M4), sharding/speculative ring (M5), TEE/crypto
privacy tiers, invitations/private meshes, persistence, Sybil resistance, global starter pool,
signed/provenance-checked model manifests.

## Architecture at a glance

```
client / OpenAI SDK / CLI
        │
        ▼
tensornet-gateway (axum: /v1/models, /v1/chat/completions, JSON + SSE)
        │
        ▼
tensornet-node   Coordinator ── Directory + NodeTransport (traits) ──► LocalNetwork
        │                                             │
        │ placement / verify / settle                 ▼
        ├── tensornet-sched   (fit-first ranking)   Worker ── Engine ──┬─ MockEngine
        ├── tensornet-trust   (receipt chain, audit)                  └─ LlamaServerEngine (M3)
        ├── tensornet-ledger  (credits + stake)                              │ Unix socket, 0700 dir
        └── tensornet-crypto  (Ed25519, BLAKE3, receipts)                    ▼
                    │                                              llama-server child + GGUF
                    ▼
              tensornet-core   (no I/O: types, postcard codec, validation)
```

Dependency rule: `tensornet-core` has no workspace dependencies and no I/O; everything else
depends downward. `unsafe_code = "forbid"` is set workspace-wide for TensorNet crates.
`llama-server` is third-party native code executed as a separate, supervised child process.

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

- [docs/architecture.md](docs/architecture.md) — crate graph, request lifecycle, llama.cpp supervision, M3 boundaries
- [docs/protocol.md](docs/protocol.md) — wire encoding, receipt schema, digest definitions, manifest format, HTTP contract
- [docs/threat-model.md](docs/threat-model.md) — assets, M3 mitigations with regression tests, explicit gaps and target milestones
- [docs/roadmap.md](docs/roadmap.md) — M0–M3 delivered, M4–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
