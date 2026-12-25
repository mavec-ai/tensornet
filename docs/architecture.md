# Architecture (M3)

## Scope of M3

M3 keeps the local trust loop from M2 and adds a real inference worker:

1. a worker generates text with a supervised `llama-server` child process serving a GGUF model
   over a private Unix domain socket, or with the deterministic mock engine;
2. the worker pins the model before launch: bounded GGUF metadata scan + streaming BLAKE3
   digest -> content-addressed `ModelManifest` -> `ModelProfile`;
3. the worker signs a receipt binding request messages, output, model digest (GGUF BLAKE3),
   and engine digest (binary BLAKE3 + context/thread configuration);
4. the coordinator, ledger, audit lottery, loopback transport, CLI, and gateway work as in M2;
5. the CLI can run `demo`, `serve`, and `bench` against a real GGUF model; `demo`/`serve`
   accept `--model` and keep the same Engine trait boundary.

Still local: one worker and one coordinator in one process, loopback transport, in-memory
ledger, public tier only.

## Crate graph

```
tensornet-core          types, postcard codec, receipt body, validation (no I/O)
tensornet-crypto        Ed25519 identities, BLAKE3 digests, SignedReceipt
tensornet-trust         verify_chain, AuditSelector, audit_seed_for
tensornet-ledger        credits + stake + append-only journal (in-memory)
tensornet-sched         fit-first whole-model ranking
tensornet-engine        Engine trait + deterministic MockEngine
tensornet-llama         GGUF scanner, ModelManifest, Unix HTTP client, LlamaServerEngine (M3)
tensornet-net           Directory/NodeTransport/NodeService traits + LocalNetwork loopback
tensornet-node          Worker, Coordinator, LocalSwarm demo builder
tensornet-gateway       axum router: /health, /v1/models, /v1/chat/completions
tensornet-cli           `tensornet` binary: demo, serve, bench
```

Rules:

- `tensornet-core` is pure data: it has no workspace dependencies and performs no I/O.
- Dependencies point downward in the list above (plus crypto/trust/ledger are leaves of node).
- `unsafe_code = "forbid"` workspace-wide; every crate also has `#![forbid(unsafe_code)]`.
  `tensornet-llama` currently requires Unix (Unix domain sockets); other platforms fail at
  compile time with an explicit message.
- `postcard` is the only wire/signed encoding: deterministic field order, explicit schema
  version fields, trailing bytes rejected on decode.
- Only `tensornet-llama` performs process supervision; the rest of the workspace depends on
  the `Engine` trait, not on llama.cpp.

## Request lifecycle

```
client ──► gateway: validate messages + max_tokens (1..=256), estimate context tokens
              │
              ▼
Coordinator::chat
  1. read manifests from Directory
  2. find the model by id; reject conflicting digests
  3. filter candidate nodes that host the model (id + digest)
  4. pre-authorize credits: max_cost = max_tokens * model.layers
  5. choose_whole_model: best fit by smallest sufficient usable memory
  6. send InferRequest to the worker via NodeTransport (up to 3 fitting nodes)
       Worker: run Engine, build ReceiptBody, sign with Ed25519, return InferResponse
  7. finish_request (no further I/O):
       - response.request_id matches
       - receipt signer == selected node
       - verify_chain(receipt, Some(layers))
       - model/engine/messages/output digests match
       - accepted_tokens == completion_tokens <= max_tokens
       - settle_work atomically (client available -> worker earned)
       - AuditSelector::is_selected(seed, receipt)
  8. return ChatOutcome
```

On transport/handler error the coordinator tries the next fitting node (max 3 attempts) and
reports `NoHealthyNode { attempts, last }` if all fail. A failed request never moves credits.

## llama.cpp engine supervision (M3)

`LlamaServerEngine::start(LlamaConfig)` performs:

1. **Config validation** — `ctx_size` in `256..=1_048_576`, threads `1..=256`, positive
   timeouts, and `runtime_root` short enough for the Unix socket path (see below).
2. **Binary resolution** — explicit path (must be an executable file) or PATH lookup; the
   resolved path is canonicalized and BLAKE3-hashed for the engine digest.
3. **Model pinning** — `gguf::scan_gguf` parses the GGUF v2/v3 metadata region with hard
   bounds and hashes the same open file; `ModelManifest::from_scan` validates the model id and
   base file name and derives `weights_mb = ceil(size / 1 MiB)` and
   `kv_kb_per_token = ceil(sum_layers(kv_heads * (key_len + value_len) * 2 bytes) / 1024)`.
4. **Engine digest** — `BLAKE3("tensornet.engine.llama.v1" || "llama-server|<binary blake3 hex>|ctx=<ctx>|threads=<threads>")`.
5. **Launch** — creates a fresh runtime directory `<runtime_root>/tensornet-llama-<uuid>`
   with mode `0700` (atomic `DirBuilder` mode, then enforced), and spawns
   `llama-server --model <gguf> --host <runtime>/llama.sock --no-webui --alias <model-id>
   --ctx-size <ctx> --threads <threads> --parallel 1` with:
   - `env_clear()`; only `HOME` and `TMPDIR` set to the runtime directory;
   - `current_dir(runtime_dir)`; stdin null; stdout/stderr redirected to a private log file;
   - `kill_on_drop(true)`.
   `--host` with a path creates a Unix domain socket; no TCP listener is opened. The log
   file is only read for error tails (last 20 lines / 4000 chars).
6. **Readiness** — polls `GET /health` over the Unix socket (800 ms per probe, 100 ms
   interval) until `{"status":"ok"}` or `startup_timeout` (default 120 s). If the child exits
   early or the timeout expires, startup fails with the exit status and log tail, and the
   runtime directory is removed.
7. **Watchdog** — right after spawn a `/bin/sh` watchdog is started with a pipe on stdin.
   `RunningServer` holds the write end. Normal `Drop` kills the child, kills and reaps the
   watchdog while the pipe is still open, then removes the runtime directory. If the parent
   dies without unwinding (SIGKILL / crash / abrupt SIGINT), the kernel closes the pipe; the
   watchdog then checks `ps -p <pid> -o comm=` contains the expected binary name before
   sending `kill -9`, and removes the runtime directory. The name check prevents killing an
   unrelated process if the pid was recycled.
8. **Socket path budget** — macOS `SUN_LEN` is 104 bytes and `TMPDIR` under `/var/folders` is
   long, so the default runtime root falls back to `/tmp` when
   `len(root) + 1 + len("tensornet-llama-<36>/llama.sock") > 100`. An explicit overlong
   `runtime_root` is rejected as a config error before any I/O.

### Generation path

`LlamaServerEngine::generate` validates the model id, messages, and `max_tokens <= ctx_size`,
then builds a deterministic OpenAI-compatible chat body:
`temperature: 0`, `top_k: 1`, `top_p: 1.0`, `min_p: 0.0`, `repeat_penalty: 1.0`, `seed: 0`,
`stream: false`, `cache_prompt: false`. An async mutex serializes ensure-running + request
because the child runs with `--parallel 1`. The HTTP/1.1 client (`tensornet-llama::http`)
connects to the Unix socket, sends `Connection: close`, bounds headers to 64 KiB and the whole
response to 16 MiB, parses `Content-Length` or chunked bodies, and enforces a per-request
timeout (default 120 s). The response must contain `choices[0].message.content` and
`usage.prompt_tokens` / `usage.completion_tokens` (both `u32`).

On a transport error, timeout, or HTTP 5xx, the engine drops the current server (killing it
and removing the runtime directory), relaunches once, and retries; a second failure is
returned as `EngineError::GenerationFailed`. HTTP 4xx and malformed 200 bodies are not
retried. Engine start failures are mapped to `GenerationFailed` for the worker.

### Trust boundary and limits (explicit)

- Process isolation is **not** a syscall sandbox. `llama-server` runs as the same OS user with
  the same filesystem view minus a scrubbed environment and a private cwd/HOME/TMPDIR. OS
  sandboxing (seccomp/Landlock/sandbox-exec) and resource limits are M6.
- The socket lives in a `0700` directory owned by the process user; other OS users cannot
  traverse it. Same-user processes can connect; the local operator is trusted in M3.
- `llama-server` itself is third-party native code; the workspace `forbid(unsafe_code)` rule
  applies to TensorNet crates, not to this supervised child.
- The GGUF scanner is a bounded metadata parser, not a full tensor validator or malware
  scanner. It checks magic/version/counts/lengths/required fields and rejects overlong or
  malformed inputs; `llama-server` is the final loader and rejects unsupported models.
- The manifest digest pins the file at scan time. A local writer could still change the file
  between scan and llama-server's read (TOCTOU); M4's download layer must verify digests on
  fetch, and M6 adds sandboxing/provenance.
- `llama-server`'s `usage` token counts are trusted by the worker when signing receipts, as
  with the mock engine; replay/audits arrive in M5/M6.

## Threading and state

- `Coordinator` is `Send + Sync`: immutable `Arc` dependencies plus `Mutex<Ledger>`.
- The ledger lock is never held across an `.await`; `finish_request` is synchronous and runs
  after the worker response has been fully received.
- `LocalNetwork` keeps `RwLock<BTreeMap<NodeId, RegisteredNode>>`; the read guard is dropped
  before awaiting the handler, so a slow handler never blocks registration or listing.
- `Worker::handle_infer` is stateless apart from its identity, engine, and device profile.
- `LlamaServerEngine` is `Clone + Send + Sync`: `Arc<Inner>` with an async supervisor mutex.
  Generation is serialized per engine instance; restart happens under the same lock.
- `LocalSwarm` is built with `build_local_swarm` (mock) or `build_swarm_with_engine`
  (any `Arc<dyn Engine>`); the CLI uses `detected_device_profile()` for real models.

## Extension points (why this is reusable)

| Trait / type | M3 implementation | Next implementation |
|---|---|---|
| `Engine` (`tensornet-engine`) | `MockEngine`, `LlamaServerEngine` | streaming engine handle for token-by-token gateway SSE (M4); sharded layer adapter (M5) |
| `Directory`, `NodeTransport`, `NodeService` (`tensornet-net`) | `LocalNetwork` | iroh/QUIC transport (M4) |
| `Ledger` | in-memory map + journal | persistent ledger, global starter pool (M6) |
| `AuditSelector` seed | deterministic demo seed from request id | public randomness beacon revealed after commitment (M6) |
| `Placement` | whole-model fit-first | sharded ring planner (M5) |
| `Tiers` | `Public` only at the gateway | Verified / Confidential / Private (M6) |
| `ModelManifest` (`tensornet-llama`) | local GGUF scan + BLAKE3 pin, JSON codec | signed manifests fetched/gossiped in M4/M6 |

## M3 simplifications (explicit, not hidden)

- No network sockets between TensorNet nodes: loopback means same-process routing. The only
  socket in M3 is the worker's private Unix socket to its `llama-server` child.
- Identities are generated per process and never persisted; demo only.
- One shared in-memory ledger per `LocalSwarm`.
- The engine API is request/response (`generate`); gateway SSE splits the verified text into
  word chunks after completion. True token streaming needs an engine stream API plus
  verification at completion and is scheduled for M4.
- Single model per engine, single worker per local swarm, `--parallel 1` on llama-server.
- No OS sandbox, no seccomp/Landlock/sandbox-exec, no cgroups/rlimits; no signed model
  provenance; no auditor replay service; no sharding, invitations, TEE, or persistence.
