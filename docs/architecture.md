# Architecture (M4-A)

## Scope of M4-A

M4-A adds the transport-independent foundations for the peer-to-peer milestone without opening
any network socket:

1. **Persistent node identity** (`tensornet-identity`): Ed25519 key files with atomic `0600`
   creation and strict private-directory/symlink/owner/TOCTOU checks; the CLI opts in with
   `--identity-key`.
2. **Signed node manifests** (`tensornet-net::manifest`): schema-versioned body with issue /
   expiry times, signed under `tensornet.manifest.v1`; `LocalNetwork::register` verifies
   before insert and the coordinator filters invalid entries returned by any `Directory`.
3. **Framed wire contract v2** (`tensornet-net::wire`): length-prefixed, versioned frames with
   request/response/remote-error/stream-chunk bodies, hard size limits checked before
   allocation, bounded message/content validation shared from `tensornet-core`, and async
   `read_frame`/`write_frame` over any `AsyncRead`/`AsyncWrite` (ready for iroh in M4-B).
4. `LocalNetwork` now round-trips request, response, **and error** frames through this exact
   contract locally; `RequestId` is validated on deserialization.

The M2/M3 local trust loop and the real llama.cpp worker are unchanged in behavior:

- a worker generates text with a supervised `llama-server` child process serving a GGUF model
  over a private Unix domain socket, or with the deterministic mock engine;
- the worker pins the model before launch: bounded GGUF metadata scan + streaming BLAKE3
  digest -> content-addressed `ModelManifest` -> `ModelProfile`;
- the worker signs a receipt binding request messages, output, model digest (GGUF BLAKE3),
  and engine digest (binary BLAKE3 + context/thread configuration);
- the coordinator, ledger, audit lottery, CLI, and gateway work as before; the CLI adds
  `demo`/`serve --identity-key` (`bench` is unchanged from M3).

Still local: one worker and one coordinator in one process, loopback transport, in-memory
ledger, public tier only. No iroh/QUIC transport yet (M4-B).

## Crate graph

```
tensornet-core          types, postcard codec, receipt body, shared limits, validation (no I/O)
tensornet-crypto        Ed25519 identities, BLAKE3 digests, SignedReceipt
tensornet-identity      file-backed identity store (TNID key files, atomic 0600 creation) (M4-A)
tensornet-trust         verify_chain, AuditSelector, audit_seed_for
tensornet-ledger        credits + stake + append-only journal (in-memory)
tensornet-sched         fit-first whole-model ranking
tensornet-engine        Engine trait + deterministic MockEngine
tensornet-llama         GGUF scanner, ModelManifest, Unix HTTP client, LlamaServerEngine (M3)
tensornet-net           Directory/NodeTransport/NodeService traits, signed manifests, wire v2, LocalNetwork
tensornet-node          Worker, Coordinator, LocalSwarm builders
tensornet-gateway       axum router: /health, /v1/models, /v1/chat/completions
tensornet-cli           `tensornet` binary: demo, serve, bench, --identity-key
```

Rules:

- `tensornet-core` is pure data: it has no workspace dependencies and performs no I/O.
- Dependencies point downward in the list above (plus crypto/trust/ledger are leaves of node).
  `tensornet-identity` depends only on `tensornet-crypto` (plus small syscall/file helpers);
  `tensornet-net` owns signed manifests and the wire contract because they are network
  directory objects; it does not depend on node/gateway/CLI.
- `unsafe_code = "forbid"` workspace-wide; every crate also has `#![forbid(unsafe_code)]`.
  `tensornet-llama` currently requires Unix (Unix domain sockets); other platforms fail at
  compile time with an explicit message.
- `postcard` is the only wire/signed encoding: deterministic field order, explicit schema
  version fields, trailing bytes rejected on decode. Wire frames add a fixed big-endian
  length prefix and version header around the postcard body.
- Only `tensornet-llama` performs process supervision; the rest of the workspace depends on
  the `Engine` trait, not on llama.cpp.

## Request lifecycle

```
client ──► gateway: validate model id + messages + max_tokens (1..=256), estimate context tokens
              │
              ▼
Coordinator::chat
  1. read signed manifests from Directory; verify signature + validity at now and discard
     invalid/tampered/expired/future-dated entries
  2. find the model by id; reject conflicting digests among verified manifests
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

## M4-A foundations

### Persistent identity (`tensornet-identity`)

`load(path)`, `create(path)`, and `load_or_create(path)` operate on 38-byte `TNID` v1 key
files (`magic || u16 BE version || 32-byte Ed25519 seed`). The seed is generated directly in
`tensornet-identity` with `getrandom::fill` and handed to `Identity::from_seed`; the crypto
crate gains no seed-export API. On Unix:

- `load` rejects symlinks/non-regular files, requires the file owner to be the effective UID
  and no group/other permission bits (created `0600`), requires the parent directory to be owned by the
  effective UID and not group/other writable, opens with `O_NOFOLLOW | O_NONBLOCK`, and
  compares the opened descriptor's `dev`/`ino` against the `lstat` metadata to close
  swap/FIFO races.
- `create` refuses an existing target, creates missing parent directories with mode `0700`,
  writes the key to a unique same-directory temp file opened `create_new` with mode `0600`,
  `fsync`s it, and publishes it with `hard_link` (atomic, never overwrites). Temp files are
  removed on every path and the parent directory is `fsync`ed best-effort.
- `load_or_create` retries `load` if it loses a creation race, so concurrent callers converge
  on one identity.
- Errors never contain seed bytes; `Identity`'s `Debug` prints only the node id.

`create`/`load_or_create` require a private parent directory (`0700` recommended); pointing
`--identity-key` directly into a shared directory such as `/tmp` is rejected.

### Signed node manifests (`tensornet-net::manifest`)

`NodeManifest` (`schema = 1`) contains `node_id`, device profile, offered models, engine
digest, `issued_unix_ms`, and `expires_unix_ms`. `SignedNodeManifest::sign` requires the
identity to match `node_id` and signs `tensornet.manifest.v1 || postcard(manifest)` with
Ed25519. `verify_at(now)` checks schema, device/model invariants, TTL (`<= 7 days`, default
24 hours), clock skew (`issued <= now + 5 min`), expiry (`now <= expires`), and the 64-byte
signature.

`Worker::signed_manifest()` builds and signs the manifest at current time (with
`manifest_body_at(now)` / `signed_manifest_at(now)` helpers for deterministic tests).
`LocalNetwork::register` verifies the signed manifest at current time before inserting,
`LocalNetwork::refresh_manifest` verifies and replaces a registered node's manifest when it is
renewed (same `node_id`, handler preserved), and `Directory::manifests()` returns
`Vec<SignedNodeManifest>`. `Coordinator::models()` and
`Coordinator::chat()` re-verify at current time via `verified_manifests_at` and silently drop
invalid/tampered/expired/future entries before model lookup, placement, and digest-conflict
checks, so a malicious directory cannot inject nodes or cause bogus conflicts.

### Wire contract v2 (`tensornet-net::wire`)

A frame is `[u32 BE frame_len][u16 BE version = 2][postcard(WireBody)]`. `WireBody` carries
`Request(InferRequest)`, `Response(Box<InferResponse>)`, `Error(RemoteError)`, or
`StreamChunk { request_id, delta }`. `WireFrame::validate` checks version, embedded request
ids, request field bounds (shared model-id/message validation, `max_tokens`,
`context_tokens`), output/delta sizes, and remote-error message rules (non-blank, no control
characters, `<= 4096` bytes). `RemoteError::new` sanitizes and truncates; `RemoteErrorCode` is
an explicit enum (`invalid_request`, `model_not_offered`, `generation_failed`, `overloaded`,
`handler_failed`, `internal_error`).

`encode_frame`/`decode_frame` handle complete frames; `read_frame`/`write_frame` are async
over any `AsyncRead`/`AsyncWrite`. `decode_frame` validates prefix/length/version before
decoding the body and rejects trailing/mismatched bytes. `read_frame` distinguishes clean EOF
(`Ok(None)`) from partial prefixes/bodies (`UnexpectedEof`) and rejects zero/oversized
declared lengths before allocating. Per-operation timeouts are owned by the transport (M4-B).

`LocalNetwork::infer` encodes the request as a frame, decodes it, calls the handler, wraps the
result as `Response` or `Error` (handler `NetError::Handler` maps to `HandlerFailed`, other
handler errors to `Internal`, with the request id attached), round-trips that frame through the
codec, and returns `NetError::Remote(RemoteError)` on the error path. `NetError` also gains
`InvalidManifest` and `Wire`.

### Local swarm and CLI identity

`tensornet-node::local::build_swarm_with_identities(engine, worker_identity, client_identity,
device, starter_credit, audit_bps)` is the core builder;
`build_swarm_with_worker_identity` generates only a fresh client identity and uses the supplied
worker identity; `build_swarm_with_engine` generates both ephemerally. Registration signs a
fresh worker manifest, and a detached background task with only weak references re-signs and
refreshes it every `MANIFEST_REFRESH_INTERVAL` (12 hours, half the 24-hour TTL) via
`LocalNetwork::refresh_manifest` while the swarm lives; this keeps long-running `serve`
processes valid without restarting. `tensornet demo --identity-key <path>` and `tensornet
serve --identity-key <path>` load or create the worker identity at `<path>` (client identity
stays ephemeral), so the worker `NodeId` and receipt signer stay stable across restarts.
Without the flag behavior is unchanged.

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
  traverse it. Same-user processes can connect; the local operator is trusted in M4-A.
- `llama-server` itself is third-party native code; the workspace `forbid(unsafe_code)` rule
  applies to TensorNet crates, not to this supervised child.
- The GGUF scanner is a bounded metadata parser, not a full tensor validator or malware
  scanner. It checks magic/version/counts/lengths/required fields and rejects overlong or
  malformed inputs; `llama-server` is the final loader and rejects unsupported models.
- The manifest digest pins the file at scan time. A local writer could still change the file
  between scan and llama-server's read (TOCTOU); M4-B's verified model fetch must verify digests on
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
- `LocalSwarm` is built with `build_local_swarm` (mock), `build_swarm_with_engine` (any
  `Arc<dyn Engine>`, fresh identities), or `build_swarm_with_identities` /
  `build_swarm_with_worker_identity` when a persistent worker key is supplied; the CLI uses
  `detected_device_profile()` for real models.

## Extension points (why this is reusable)

| Trait / type | M4-A implementation | Next implementation |
|---|---|---|
| `Engine` (`tensornet-engine`) | `MockEngine`, `LlamaServerEngine` | streaming engine handle for token-by-token gateway SSE (M4-C); sharded layer adapter (M5) |
| `Directory`, `NodeTransport`, `NodeService` (`tensornet-net`) | `LocalNetwork` over signed manifests + wire v2 frames | iroh/QUIC transport implementing the same traits (M4-B) |
| `Identity` store | `tensornet-identity` TNID key files (CLI `--identity-key`) | OS keystore/revocation (M6); iroh key binding (M4-B) |
| Node manifest | `SignedNodeManifest` verified at register + use | signed manifest gossip/freshness/revocation (M4-B/M4-D) |
| Wire contract | framed v2 + async `read_frame`/`write_frame` | QUIC stream framing + per-op timeouts/rate limits (M4-B) |
| `Ledger` | in-memory map + journal | persistent ledger, global starter pool (M6) |
| `AuditSelector` seed | deterministic demo seed from request id | public randomness beacon revealed after commitment (M6) |
| `Placement` | whole-model fit-first | sharded ring planner (M5) |
| `Tiers` | `Public` only at the gateway | Verified / Confidential / Private (M6) |
| `ModelManifest` (`tensornet-llama`) | local GGUF scan + BLAKE3 pin, JSON codec | fetched/gossiped with provenance in M4-B/M6 |

## M4-A simplifications (explicit, not hidden)

- No network sockets between TensorNet nodes: loopback means same-process routing. The only
  socket is the worker's private Unix socket to its `llama-server` child. `read_frame` /
  `write_frame` are transport-ready but no transport uses them over a socket yet.
- Persistent worker identities are opt-in (`--identity-key`); client identities and swarms
  without the flag remain ephemeral. Key files are not passphrase-protected and are protected
  by Unix permissions/ownership only.
- Manifests are signed at swarm build and renewed locally every 12 hours while the swarm is
  alive; there is no gossip, sequence number, or revocation list yet. If a process is
  suspended past the 24-hour TTL, requests fail closed (`ModelNotHosted`) until the next
  refresh tick succeeds. Network-wide manifest refresh/gossip lands in M4-B/M4-D.
- `WireBody::StreamChunk` is defined and validated, but the engine API is still
  request/response; gateway SSE still splits verified text into word chunks after completion
  (M4-C).
- One shared in-memory ledger per `LocalSwarm`; no persistence.
- No OS sandbox, no seccomp/Landlock/sandbox-exec, no cgroups/rlimits; no signed model
  provenance; no auditor replay service; no sharding, invitations, TEE, or persistence.
