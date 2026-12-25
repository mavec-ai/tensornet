# TensorNet

**Fit-first, verifiable, credit-reciprocal P2P inference swarm.** Rust workspace, Apache-2.0.

> **Status: M2 — local loopback demo + OpenAI-compatible gateway, deterministic mock engine.**
> M2 is not a real P2P network yet. It runs one in-process mock worker and one coordinator with
> real Ed25519 receipts, receipt-chain verification, audit selection, and an in-memory credit
> ledger. The iroh transport, llama.cpp worker, layer-sharded ring, TEE/crypto tiers, and
> persistence land in M3+ (see [docs/roadmap.md](docs/roadmap.md)).

## Quick start

Requires Rust 1.96.1 (`rust-toolchain.toml` pins it).

```sh
# 1. Run the in-process demo: mock worker, signed receipt, credit settlement
cargo run -p tensornet-cli -- demo

# Same as machine-readable JSON
cargo run -p tensornet-cli -- demo --json

# 2. Start an OpenAI-compatible gateway backed by the in-process mock swarm
cargo run -p tensornet-cli -- serve --addr 127.0.0.1:8080

# 3. From another terminal
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"mock-tiny","messages":[{"role":"user","content":"hello tensornet"}],"max_tokens":24}'
```

The gateway also accepts `"stream": true` (SSE, ending with `data: [DONE]`).

## What works in M2 — and what is still mocked

| Area | Status in M2 | Where |
|---|---|---|
| Canonical wire encoding | **Real** — postcard, schema-versioned, trailing bytes rejected | `tensornet-core` |
| Ed25519 identities + signed receipts | **Real** — domain-separated Ed25519 signatures | `tensornet-crypto` |
| Receipt-chain verification | **Real** — signatures, request binding, chunk order, layer contiguity, digest chain, layer coverage | `tensornet-trust` |
| Audit lottery | **Real selection function**; demo seed is derived from the request id, production uses a public beacon revealed after commitment | `tensornet-trust` |
| Credits + stake ledger | **Real arithmetic** — atomic work settlement, one-time starter grant, locked stake, slashing burns credits, append-only journal; **in-memory only** | `tensornet-ledger` |
| Placement | **Real fit-first scheduler** — best-fit whole-model first; sharded placement is M5 | `tensornet-sched` |
| Coordinator checks | **Real** — verifies signer, chain, model/engine/input/output digests, token counts, `completion_tokens <= max_tokens` before settling | `tensornet-node` |
| Engine | **Mock** — deterministic 24-word output, no model weights | `tensornet-engine` |
| Transport | **Mock loopback** — in-process registry; every message still round-trips the wire codec | `tensornet-net` |
| Gateway | **Real** — OpenAI-compatible JSON + SSE, OpenAI-shaped errors | `tensornet-gateway` |
| CLI | **Real** — `demo`, `serve`, `--json`, helpful errors via miette | `tensornet-cli` |

Not in M2: sockets/QUIC/iroh, NAT traversal, real llama.cpp inference, sharding, TEE/crypto
privacy tiers, invitations/private meshes, persistence, Sybil resistance, global starter pool.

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
        ├── tensornet-sched   (fit-first ranking)   Worker ── Engine ── MockEngine
        ├── tensornet-trust   (receipt chain, audit)
        ├── tensornet-ledger  (credits + stake)
        └── tensornet-crypto  (Ed25519, BLAKE3, receipts)
                    │
                    ▼
              tensornet-core   (no I/O: types, postcard codec, validation)
```

Dependency rule: `tensornet-core` has no workspace dependencies and no I/O; everything else
depends downward. `unsafe_code = "forbid"` is set workspace-wide.

## Design invariants

1. **Fit-first.** Whole-model on the smallest node that fits; sharded rings only when a model
   cannot fit one node (M5). No sharding of models that fit.
2. **Verify before settle.** Every response must carry a receipt signed by the selected node
   whose digests bind the exact prompt, output, model digest, and engine digest; credits move
   only after verification passes.
3. **Never overbill.** The coordinator pre-authorizes `max_tokens * layers`, rejects responses
   whose completion exceeds `max_tokens`, and settles atomically.
4. **Credits are not money.** One-time starter grant, no transfer, no cash-out; slashing burns
   credits instead of unlocking them.
5. **Honest labels.** `public` tier carries no privacy claim; error messages say what failed and
   what to do next.

Detailed documents:

- [docs/architecture.md](docs/architecture.md) — crate graph, request lifecycle, extension points, M2 simplifications
- [docs/protocol.md](docs/protocol.md) — wire encoding, receipt schema, verification rules, audit selection, HTTP error mapping
- [docs/threat-model.md](docs/threat-model.md) — assets, mitigations, what is tested, what is explicitly out of scope in M2
- [docs/roadmap.md](docs/roadmap.md) — M0–M2 delivered, M3–M6 plan

## Quality gates

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## License

Apache-2.0. See [LICENSE](LICENSE).
