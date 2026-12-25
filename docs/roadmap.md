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
- True token-by-token gateway SSE from the engine → **M4**. M3 SSE word-splits the fully
  generated, verified text.
- Model manifest distribution/signatures and deep model scanning → **M4/M6**.

## M4 — real P2P transport (next)

- iroh/QUIC transport implementing `Directory` + `NodeTransport`; Ed25519-bound connections,
  NAT hole-punching, relay fallback.
- Signed node manifests and gossip; multiple bootstrap/relay operators; model manifests
  fetched with digest verification before use.
- Request-level receipt verification across two machines; tamper tests over the wire.
- Invitations/private meshes (signed capability invites, admission control, revocation).
- Streaming `Engine` handle + token-by-token gateway SSE with receipt verification at
  completion.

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
- Persistent replicated ledger, global credit economy, private meshes, real TUI, SDK.
