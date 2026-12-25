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

## M3 — real engine worker (next)

- llama.cpp worker behind the same `Engine` trait, in a separate sandboxed process (Unix
  socket IPC, no network egress, resource limits, crash-only supervision).
- GGUF model loading, deterministic greedy comparison against `llama-cli`, tok/s benchmark.
- Content-addressed model manifests, model scanners, signed model digests in receipts.
- Gateway streaming becomes token-by-token from the engine instead of word-splitting.

## M4 — real P2P transport

- iroh/QUIC transport implementing `Directory` + `NodeTransport`; Ed25519-bound connections,
  NAT hole-punching, relay fallback.
- Signed node manifests and gossip; multiple bootstrap/relay operators.
- Request-level receipt verification across two machines; tamper tests over the wire.
- Invitations/private meshes (signed capability invites, admission control, revocation).

## M5 — layer-sharded speculative ring

- llama.cpp shard adapter: layers `[lo, hi)`, hidden-state I/O, per-shard KV, activation codec.
- Short-fat ring, coordinator-in-region, direct return, speculative K+1 verification, async
  pipeline, rollback, hot spare + checkpoint/re-prefill.
- Multi-stage receipt chains and placement for heterogeneous devices; fit-first admission.

## M6 — privacy tiers, economics, hardening

- Public randomness beacon for audits/ring assignment; auditor pool, bonds, two-auditor rule,
  replay service, canary probes, calibrated tolerance research for quantized pipelines.
- Tiers: Verified (redundancy), Confidential (TEE), Confidential+ (masked offload),
  Crypto-2PC, Private; client-side sensitive-data guard.
- Device-bound identities, global starter pool, PoW/attestation gates, abuse controls.
- Persistent replicated ledger, global credit economy, private meshes, real TUI, SDK.
