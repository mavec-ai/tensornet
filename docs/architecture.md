# Architecture (M4-C)

## Scope of M4-C

M4-C makes token streaming real end-to-end while keeping the M2–M4-A trust loop, wire v2 /
directory v1 schemas, receipt schema, manifest protocol, and ledger unchanged:

1. **Streaming engines**: `Engine::generate_stream` forwards bounded text deltas
   (`tokio::sync::mpsc::Sender<String>`, capacity 64) and returns the same final `Generation`
   (complete text + token counts). `MockEngine` streams per word; `LlamaServerEngine` requests
   `stream: true` + `stream_options: {"include_usage": true}` from llama-server and parses the
   chunked SSE response incrementally. Retry-once and timeout rules match non-streaming but
   never retry after any delta was forwarded.
2. **Streaming worker and transports**: `Worker::handle_infer_stream` shares validation and
   receipt logic and signs the same receipt over the complete assembled output;
   `NodeService::infer_stream` / `NodeTransport::infer_stream` gain default full-output
   fallbacks split into legal `<= 64 KiB` chunks; `LocalNetwork` round-trips each chunk through
   wire `StreamChunk` frames; `tensornet-iroh` adds ALPN `tensornet.infer.stream.v1` while
   keeping non-streaming `tensornet.infer.v2` unchanged.
3. **Coordinator streaming**: `prepare_chat` runs all validation/manifest/placement/credit
   preflight without any worker RPC; `chat_prepared_stream` forwards deltas tentatively, may
   fall back to another candidate only while zero deltas were emitted, verifies the final
   receipt/settles/audits only at completion, and suppresses settlement on verification
   failure or consumer disconnect.
4. **Incremental gateway SSE**: preflight errors keep their HTTP status codes before SSE
   starts; content chunks are delivered as produced; the final chunk with `finish_reason:
   "stop"`, `usage`, and `x_tensornet` (`verified: true`) plus `[DONE]` is emitted only after
   verification and settlement. A failure after streaming started emits one SSE error event
   and ends without a finish chunk or `[DONE]`.

M4-B delivered the real iroh/QUIC P2P transport (same Ed25519 key for `NodeId` and endpoint,
signed manifest directory bootstrap on `tensornet.directory.v1`, wire v2 inference on
`tensornet.infer.v2`, timeouts/limiter, peer tickets, `serve --p2p`). M4-A's
transport-independent foundations remain in place and are used by both `LocalNetwork` and
`tensornet-iroh`:

1. **Persistent node identity** (`tensornet-identity`): Ed25519 key files with atomic `0600`
   creation and strict private-directory/symlink/owner/TOCTOU checks; the CLI opts in with
   `--identity-key`.
2. **Signed node manifests** (`tensornet-net::manifest`): schema-versioned body with issue /
   expiry times, signed under `tensornet.manifest.v1`; `LocalNetwork::register` verifies
   before insert and the coordinator filters invalid entries returned by any `Directory`.
3. **Framed wire contract v2** (`tensornet-net::wire`): length-prefixed, versioned frames with
   request/response/remote-error/stream-chunk bodies, hard size limits checked before
   allocation, bounded message/content validation shared from `tensornet-core`, and async
   `read_frame`/`write_frame` over any `AsyncRead`/`AsyncWrite` (used by loopback and iroh).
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
  `demo`/`serve --identity-key` (`bench` is unchanged from M3). M4-C adds streaming through
  the gateway and coordinator while leaving non-streaming behavior unchanged.

Still local/in-memory: ledger, audit lottery, public tier only; no manifest gossip/revocation
(M4-D), no connection pooling/reuse, no sharded ring (M5), no TEE/crypto tiers or OS sandbox
(M6).

## Crate graph

```
tensornet-core          types, postcard codec, receipt body, shared limits, validation (no I/O)
tensornet-crypto        Ed25519 identities, BLAKE3 digests, SignedReceipt
tensornet-identity      TNID key files, atomic 0600 creation, NodeKey/TransportSecret (M4-A/B)
tensornet-trust         verify_chain, AuditSelector, audit_seed_for
tensornet-ledger        credits + stake + append-only journal (in-memory)
tensornet-sched         fit-first whole-model ranking
tensornet-engine        Engine trait (incl. streaming deltas) + deterministic MockEngine
tensornet-llama         GGUF scanner, ModelManifest, Unix HTTP client (incl. incremental streaming), SSE engine, LlamaServerEngine
tensornet-net           Directory/NodeTransport/NodeService/ManifestSource traits (incl. streaming), signed manifests, wire v2, LocalNetwork
tensornet-iroh          iroh/QUIC transport: IrohNode server, IrohClient (Directory+NodeTransport), directory v1, streaming ALPN, tickets
tensornet-node          Worker (sync + streaming), Coordinator (prepare/stream), LocalSwarm builders, build_coordinator helpers
tensornet-gateway       axum router: /health, /v1/models, /v1/chat/completions (JSON + incremental SSE)
tensornet-cli           `tensornet` binary: demo, serve (--p2p), bench, --identity-key
```

Rules:

- `tensornet-core` is pure data: it has no workspace dependencies and performs no I/O.
- Dependencies point downward in the list above (plus crypto/trust/ledger are leaves of node).
  `tensornet-identity` depends only on `tensornet-crypto` (plus small syscall/file helpers);
  `tensornet-net` owns transport-agnostic signed manifests, traits, and the inference wire
  contract; `tensornet-iroh` depends on `tensornet-net` + iroh and implements the traits;
  `tensornet-node` depends on traits, not on iroh; `tensornet-cli` wires iroh into `serve`.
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
Coordinator::prepare_chat (no worker RPC)
  1. validate request
  2. read signed manifests from Directory; verify signature + validity at now and discard
     invalid/tampered/expired/future-dated entries
  3. find the model by id; reject conflicting digests among verified manifests
  4. filter candidate nodes that host the model (id + digest) into a node→manifest map
  5. pre-authorize credits: max_cost = max_tokens * model.layers
  6. choose_whole_model: best fit by smallest sufficient usable memory
  7. rank candidates (max 3 attempts) and allocate the RequestId
              │
              ├── non-streaming: chat_prepared / Coordinator::chat
              │     send InferRequest via NodeTransport::infer (one connection per RPC);
              │     on error try next fitting node; then finish_request
              └── streaming: chat_prepared_stream / Coordinator::chat_stream
                    per attempt: forwarder task moves non-empty deltas from an attempt
                    channel to the caller channel while tracking `emitted`;
                    transport.infer_stream(node, request) streams deltas;
                    on error: fall back only if `emitted == false`; once any delta was
                    forwarded return NoHealthyNode without retry; caller disconnect returns
                    Transport("stream consumer disconnected") without settlement;
                    on Ok(response): finish_request once
Worker (streaming): Engine::generate_stream forwards deltas to the transport while
  building the final Generation; Worker signs the same ReceiptBody over the complete
  output/token counts and returns InferResponse
finish_request (no further I/O):
       - response.request_id matches
       - receipt signer == selected node
       - verify_chain(receipt, Some(layers))
       - model/engine/messages/output digests match
       - accepted_tokens == completion_tokens <= max_tokens
       - settle_work atomically (client available -> worker earned)
       - AuditSelector::is_selected(seed, receipt)
return ChatOutcome
```

On transport/handler error the coordinator tries the next fitting node (max 3 attempts) and
reports `NoHealthyNode { attempts, last }` if all fail. A failed request never moves credits.
Streaming follows the same settlement rule: verification and settlement happen only after the
terminal response arrives, and chunks forwarded before that are tentative.

## M4-C streaming

### Engine streaming (`tensornet-engine`, `tensornet-llama`)

`Engine::generate_stream(&self, request, deltas: DeltaSender) -> Result<Generation, EngineError>`
is object-safe, uses a bounded `tokio::sync::mpsc` channel (`DELTA_CHANNEL_CAPACITY = 64`), and
returns the same final `Generation` as `generate`. The default trait implementation calls
`generate` and emits the full output as one delta. `MockEngine` streams the first word bare
and later words with a leading space (concatenation equals `generate` text) and fails with
`GenerationFailed("stream consumer closed")` if the receiver is dropped.

`LlamaServerEngine::generate_stream` uses the same validation helper and supervisor mutex as
`generate`, sending `stream: true` and `stream_options: {"include_usage": true}` (llama-server
omits usage from stream chunks without this). The HTTP client (`tensornet-llama::http`) adds
`open_json_stream` / `StreamingBody`: headers are read incrementally (64 KiB cap), and
`next_line(max)` incrementally decodes chunked (extensions ignored, CRLF checked, trailers
consumed, 1 KiB size-line cap), Content-Length, or close-delimited bodies (16 MiB decoded cap)
into UTF-8 lines trimmed of `\r`. Non-200 bodies are readable bounded for error extraction.

The engine's `SseParser`/`SseConsumer` parse `data:` events (comments and other fields
ignored; multiple `data:` lines joined with `\n`; EOF dispatches pending data; line/event cap
1 MiB; event data is accumulated in a single buffer so the 1 MiB event cap bounds memory).
Payload handling forwards each non-empty `choices[0].delta.content`, ignores null/empty
role/finish deltas, extracts `usage.prompt_tokens`/`completion_tokens`, treats JSON `error`
objects, invalid JSON, and output `> 2 MiB` as failures, stops reading at `[DONE]` (trailing
bytes are not read), and requires both usage and `[DONE]` before returning. The whole
streaming attempt runs under
`request_timeout`; transport errors/timeouts/HTTP 5xx retry once only on the first attempt and
only if **no delta was emitted** (dropping/relaunching the server); failures after a delta
never retry. Dropping the delta receiver is observed via `deltas.closed()` or a failed send:
the attempt errors, the HTTP stream is dropped (cancelling llama-server generation), and the
supervisor stays usable for the next request.

### Worker and transport streaming (`tensornet-net`, `tensornet-node`, `tensornet-iroh`)

`NodeService::infer_stream` and `NodeTransport::infer_stream` default to calling `infer` and
forwarding the full output split by `split_text_chunks(..., MAX_CHUNK_BYTES)` (UTF-8 boundary
safe, non-empty, `<= 64 KiB`), so custom services/transports and outputs up to 2 MiB produce
legal chunks. `Worker::handle_infer_stream` shares model/message/input-digest preparation and
receipt signing with `handle_infer`; the receipt binds the assembled `Generation` text and
final completion tokens. `LocalNetwork::infer_stream` routes the framed request, spawns a
forwarder that skips empty deltas, splits oversized deltas, accumulates forwarded bytes (capped
at `MAX_OUTPUT_BYTES`), round-trips every chunk through `encode_frame`/`decode_frame` as
`WireBody::StreamChunk`, and forwards it to the caller. The forwarder selects on caller
closure (`forward_deltas.closed()`) as well as the delta channel, and the service future is
raced against forwarder completion so a caller that disconnects before the first delta cancels
a pending service immediately instead of waiting for it. Caller disconnect (including an
already-closed receiver or zero-delta disconnect) yields
`NetError::Transport("stream consumer disconnected")`; if the service returns a response whose
`output` differs from the assembled chunks, `infer_stream` fails with
`NetError::Transport("streamed chunks do not match final output")`; handler errors map to the
same remote error codes as non-streaming.

`IrohNode` serves streaming on ALPN `tensornet.infer.stream.v1` (wire v2 schema unchanged;
non-streaming `tensornet.infer.v2` is untouched). The handler reads/validates one `Request`
under `io_timeout`, takes a global+per-peer limiter permit for the whole attempt (overload →
terminal `Overloaded` with no chunks), starts a writer task owning the send stream, and runs
`service.infer_stream` under `request_timeout`. The writer selects on `connection.closed()` and
the delta channel, splits oversized deltas, writes each chunk under `io_timeout`, and exits on
write error or connection close (dropping the receiver, cancelling the service). After the
service finishes or times out, the writer drains remaining deltas, and the handler writes
exactly one terminal `Response` or mapped `Error` (on `io_timeout`), finishes, and waits
`close_grace`. `IrohClient::infer_stream` connects on the streaming ALPN (ALPN rejection from an
M4-B peer is an ordinary failed attempt; there is no silent downgrade to non-streaming
`infer`), sends one validated `Request`, and reads under `infer_timeout`: each chunk must match
`request_id` and be non-empty, cumulative bytes stay `<= MAX_OUTPUT_BYTES` (2 MiB), each chunk
is forwarded to the caller channel as it arrives; terminal `Response` must match `request_id`
and its output must equal the concatenation of chunks (`"streamed chunks do not match final
output"`); `Error` maps to `NetError::Remote`; EOF/unexpected frames map to `Transport`.
`deltas.closed()` or a failed send returns `"stream consumer disconnected"` and closes the
connection.

### Coordinator streaming

`Coordinator::prepare_chat(ChatRequest) -> PreparedChat` performs validation, manifest fetch/
verification, unique-model check, candidate filtering into a `BTreeMap<NodeId, NodeManifest>`,
credit pre-authorization, scheduler no-fit check, ranking, and request-id allocation without
contacting workers; `PreparedChat::request_id()` exposes the id for the gateway. `chat` is
`prepare_chat` + `chat_prepared` (non-streaming loop), preserving behavior. `chat_stream` is
`prepare_chat` + `chat_prepared_stream`.

`chat_prepared_stream` tries ranked candidates up to `max_attempts`. Each attempt creates a
bounded attempt channel and a forwarder task that selects on caller closure
(`caller_deltas.closed()`) and the attempt channel, skips empty deltas, accumulates forwarded
bytes in a `String` capped at `MAX_OUTPUT_BYTES`, sets an `AtomicBool` `emitted` before
forwarding a non-empty delta to the caller channel, and fails on caller closure. While waiting
on `transport.infer_stream`, the coordinator races the attempt future against `deltas.closed()`
(biased) so a caller disconnect before the first token drops the pending attempt immediately
and waits only for the forwarder to exit. After the attempt future returns, the coordinator
awaits the forwarder (join failure → transport error); caller closure or a forwarder failure
returns `NodeError::Transport(NetError::Transport("stream consumer disconnected"))` without
settlement. On `Ok(response)` the assembled forwarded text must equal `response.output` (and
stay within the size cap), otherwise it returns
`NodeError::ReceiptMismatch("streamed chunks do not match final output")` (or
`"streamed output exceeds maximum size"`) without settlement; only then does it run
`finish_for` (same checks/settlement/audit as non-streaming). On `Err(err)`: if `emitted` is
true it returns `NoHealthyNode { attempts, last }` with no fallback; otherwise it records the
error and tries the next candidate. After unique-model conflict detection, duplicate
manifests for one node are deduplicated deterministically by newest `issued_unix_ms` (ties
keep the first), matching the iroh directory client; conflicting digests for the requested
model still fail even from one node because the conflict check runs before deduplication.
Empty-output zero-delta streams succeed normally (free if cost 0). There is no partial
settlement state.

### Gateway SSE (`tensornet-gateway`)

`chat_completions_inner` validates JSON/messages/model/max_tokens, then calls
`prepare_chat` before branching on `stream`, so 400/402/404/409/503 preflight failures return
their normal JSON HTTP error responses even for `stream: true`. Non-streaming uses
`chat_prepared` and the existing JSON body. Streaming spawns `chat_prepared_stream` on a
bounded channel (capacity 64) and returns an axum `Sse` stream driven by a small state machine:

- role chunk `{"role":"assistant","content":""}`;
- a content chunk per non-empty delta as it arrives from the coordinator;
- once the delta channel closes and the task resolves `Ok(outcome)`: one finish chunk
  (`delta: {}`, `finish_reason: "stop"`, `usage`, `x_tensornet {node, cost, verified: true,
  audit_selected}`) and then `data: [DONE]`;
- on `Err(error)`: one error event `data: {"error":{"message","type"}}` using the existing
  `NodeError` → `ApiError` mapping, then the stream ends with no finish chunk and no `[DONE]`;
- on a join error: an `internal_error` error event with no `[DONE]`.

The SSE stream holds the delta receiver and the task handle; dropping the response body drops
the receiver, so the coordinator's forwarder/send fails or `is_closed()` is observed, the
request errors with consumer-disconnected, and no settlement occurs. Content before the finish
chunk is tentative; `verified: true` appears only in the final chunk after verification and
settlement.

## M4-B P2P transport (iroh/QUIC)

### Identity binding and endpoints

`tensornet-identity::load_or_create_node_key` / `generate_node_key` return `NodeKey { identity,
transport_secret }`: the same 38-byte TNID v1 seed file backs both the signing identity and
the zeroizing `TransportSecret` handed to iroh (`iroh::SecretKey::from_bytes`). Because both
use Ed25519 with the same derivation, `EndpointId` bytes equal `NodeId` bytes (verified by
test). `IrohNode::start` validates the manifest source before serving: every manifest must
verify at current time and include a valid manifest whose `node_id` equals the endpoint id;
otherwise startup closes the endpoint and fails with `IrohError::Config`. A node can therefore
never advertise manifests signed by a different key than its QUIC identity.

`EndpointOptions` controls binding: `relay_mode` (default `RelayMode::Default`),
`use_n0_discovery` (default true → iroh `presets::N0` with relays + DNS/Pkarr lookup; false →
`presets::Minimal` with no address lookup), optional `bind_addr`, and `online_timeout`
(default 15 s). In any mode with relays enabled (`relay_mode != Disabled`), `bind_endpoint`
awaits `endpoint.online()` under `online_timeout` before returning; timeout closes the
endpoint and returns `IrohError::Timeout`. `EndpointOptions::offline_direct()` uses
`RelayMode::Disabled`, no discovery, and skips the online wait. When `bind_addr` is set,
`clear_ip_transports()` runs first so only the requested IP socket is bound (no implicit
IPv6 wildcard); CLI `--p2p-bind` applies only to the server endpoint, and in offline mode the
client reuses the same IP with an ephemeral port (so a loopback bind confines both sockets;
online mode keeps wildcard client sockets for relay access). Both server and client
endpoints offer ALPNs `tensornet.infer.v2` (non-streaming wire v2),
`tensornet.infer.stream.v1` (streaming wire v2 chunks), and `tensornet.directory.v1`
(directory v1). Tests bind offline endpoints to `127.0.0.1:0` so no external network is
touched.

### Directory protocol (`tensornet-iroh::directory`, ALPN `tensornet.directory.v1`)

Frame layout: `[u32 BE frame_len][u16 BE version = 1][postcard(DirectoryMessage)]`, with
`frame_len` (version + body) in `2..=256 KiB` checked before allocation; trailing bytes
rejected; `read_directory_frame` distinguishes clean EOF (`Ok(None)`) from partial
prefix/body (`UnexpectedEof`), and `encode_directory_frame`/`decode_directory_frame` reuse
`tensornet_net::WireError` variants. Messages:

- `ManifestRequest` (unit)
- `ManifestResponse(Vec<SignedNodeManifest>)` — at most 64 manifests, each structurally valid
  with a 64-byte signature; time/signature verification is done by handlers with current
  time
- `Error(RemoteError)` — sanitized/truncated error reused from wire v2

`ManifestSource::manifests()` (in `tensornet-net`, implemented for `Worker`) returns freshly
signed manifests at current time, so long-running servers never serve expired manifests.
`IrohNode`'s directory handler reads one `ManifestRequest` per bi-directional stream, fetches
and validates the outbound list (count, `verify_at(now)`, own manifest present), writes
`ManifestResponse` or a sanitized `Error`, finishes the stream, and waits up to `close_grace`
for the peer to close.

`IrohClient` keeps a single `RwLock<BTreeMap<NodeId, EndpointAddr>>` of peers, seeded from
`bind(..., bootstraps)`; `add_peer(addr)` atomically registers/replaces a peer as both
directory bootstrap and inference dial address. `Directory::manifests()` snapshots peers and
queries all of them concurrently (`FuturesUnordered`); each query uses `connect_timeout` for
connect and `manifest_timeout` for the stream/frame exchange. After the first successful
response, it waits at most `straggler_grace` (default 1.5 s) for stragglers, and the whole
query is bounded by `directory_timeout` (default 6 s), so a stalled bootstrap cannot delay
every gateway request until its connect timeout and slower WAN peers still have a WAN-safe
window to answer. For each response, manifests failing
`verify_at(now)` are dropped, the bootstrap's own valid manifest is required, and responses
with too many manifests or missing/remote-error frames fail that bootstrap. Successful
results merge by `node_id` (newest `issued_unix_ms` wins); if no bootstrap succeeds,
`NetError::Transport` summarizes errors; an unreachable bootstrap does not block healthy ones.

### Non-streaming inference over QUIC (`ALPN tensornet.infer.v2`)

One RPC uses one QUIC connection and one bi-directional stream. `IrohClient::infer` validates
the request frame locally before dialing, connects with `connect_timeout`, opens a stream
under `infer_timeout`, writes `WireBody::Request`, finishes the send side, reads one frame,
requires `WireBody::Response` with matching `request_id` (or maps `WireBody::Error` to
`NetError::Remote`), closes the connection, and maps I/O/timeout failures plus
clean-EOF/request-id/unexpected-frame checks to `NetError::Transport` (timeouts include
"timed out"); local validation and non-I/O frame decode errors surface as `NetError::Wire`.

`IrohNode`'s inference handler accepts one bi stream under `io_timeout`, reads a frame with
`io_timeout`, and requires `WireBody::Request`. It tries to acquire a `Limiter` permit
(`max_in_flight_requests` globally, `max_in_flight_per_peer` per remote endpoint id); failure
returns `WireBody::Error(Overloaded)` immediately. With a permit (RAII drop releases both
counters on every path) it runs `tokio::time::timeout(request_timeout, service.infer(req))`:
success → `Response`, `NetError::Handler` → `HandlerFailed`, other errors → `Internal`,
timeout → `GenerationFailed("inference request timed out")`. It writes the response under
`io_timeout`, `finish()`es, waits up to `close_grace` for `connection.closed()`, then closes.
Wrong frame variants return a sanitized `InvalidRequest` error; decode/IO failures close the
connection with an application error code without panicking. Directory and inference
handlers share a small state object; `Router::shutdown` closes the endpoint.

### Peer tickets

`encode_peer_ticket(&EndpointAddr)` produces `tensornet-peer-v1:` + lowercase hex of
`postcard(EndpointAddr)` (endpoint id + direct IP/relay addresses), capped at 8 KiB.
`decode_peer_ticket` validates prefix/length/hex and uses `codec::decode` (trailing bytes
rejected; invalid Ed25519 ids rejected by `EndpointAddr` deserialization).

### CLI `serve --p2p`

`serve` adds `--p2p`, `--p2p-offline` (requires `--p2p`), `--p2p-bind <addr>` (requires
`--p2p`), and repeatable `--peer <ticket>` (requires `--p2p`). In P2P mode: parse tickets and
bind the TCP listener first; load/create a `NodeKey` (`--identity-key`) or generate an
ephemeral one; start the engine and `Worker`; start `IrohNode` with the worker as both
`NodeService` and `ManifestSource`; bind an `IrohClient` with an ephemeral iroh key and
bootstraps `[own node addr, peer tickets...]`; build the coordinator with
`build_coordinator_from` (ephemeral TensorNet client identity, in-memory ledger, 250 bps
audit); print model, worker/endpoint id, ticket, peer count, gateway URL; serve the gateway.
Ctrl-C prints shutdown, drops the gateway coordinator, closes the client, shuts down the
router/endpoint, and drops the worker/engine (stopping llama-server). Setup failures after
the node starts explicitly shut down the node before returning; `CliError::from_iroh` maps
config/bind/connect/timeout/protocol/ticket errors to actionable help. Non-P2P `serve` and
`demo` are unchanged.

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
retried. Engine start failures are mapped to `GenerationFailed` for the worker. The streaming
path (`generate_stream`) reuses the same supervisor, validation, and retry policy but uses
`stream: true` + `stream_options.include_usage`, incremental HTTP/SSE parsing, and never
retries after a delta was forwarded (details in "M4-C streaming" above).

### Trust boundary and limits (explicit)

- Process isolation is **not** a syscall sandbox. `llama-server` runs as the same OS user with
  the same filesystem view minus a scrubbed environment and a private cwd/HOME/TMPDIR. OS
  sandboxing (seccomp/Landlock/sandbox-exec) and resource limits are M6.
- The socket lives in a `0700` directory owned by the process user; other OS users cannot
  traverse it. Same-user processes can connect; the local operator is trusted in M4-C.
- `llama-server` itself is third-party native code; the workspace `forbid(unsafe_code)` rule
  applies to TensorNet crates, not to this supervised child.
- The GGUF scanner is a bounded metadata parser, not a full tensor validator or malware
  scanner. It checks magic/version/counts/lengths/required fields and rejects overlong or
  malformed inputs; `llama-server` is the final loader and rejects unsupported models.
- The manifest digest pins the file at scan time. A local writer could still change the file
  between scan and llama-server's read (TOCTOU); M6's verified model/artifact fetch must verify digests on
  fetch, and M6 adds sandboxing/provenance.
- `llama-server`'s `usage` token counts are trusted by the worker when signing receipts, as
  with the mock engine; replay/audits arrive in M5/M6.

## Threading and state

- `Coordinator` is `Send + Sync`: immutable `Arc` dependencies plus `Mutex<Ledger>`.
- The ledger lock is never held across an `.await`; `finish_request` is synchronous and runs
  after the worker response has been fully received. Streaming only calls it after the
  forwarder task finished and the terminal response arrived.
- `LocalNetwork` keeps `RwLock<BTreeMap<NodeId, RegisteredNode>>`; the read guard is dropped
  before awaiting the handler, so a slow handler never blocks registration or listing. Its
  streaming forwarder is a detached task joined before returning; it holds no locks.
- `Worker::handle_infer` / `handle_infer_stream` are stateless apart from identity, engine, and
  device profile; both sign the same receipt shape.
- `LlamaServerEngine` is `Clone + Send + Sync`: `Arc<Inner>` with an async supervisor mutex.
  Generation is serialized per engine instance; restart happens under the same lock. The
  streaming path holds the supervisor mutex for the whole stream (including waiting on the
  delta sink), so only one generation runs per engine. `consume_sse_stream` selects on
  `deltas.closed()` to notice consumer cancellation promptly.
- Bounded delta channels (capacity 64) exist between engine→worker/transport,
  `LocalNetwork` forwarder→caller, coordinator attempt→caller, iroh server writer→service, and
  gateway coordinator→SSE stream; slow consumers exert backpressure through every `send().await`.
- `LocalSwarm` is built with `build_local_swarm` (mock), `build_swarm_with_engine` (any
  `Arc<dyn Engine>`, fresh identities), or `build_swarm_with_identities` /
  `build_swarm_with_worker_identity` when a persistent worker key is supplied; the CLI uses
  `detected_device_profile()` for real models. `build_coordinator` /
  `build_coordinator_from` construct coordinators over arbitrary `Directory`/`NodeTransport`
  (used by CLI P2P mode).
- `IrohNode` handlers share `Arc<NodeState>`; the `Limiter` uses a short-lived `std::sync::Mutex`
  around integer counters and RAII permits (no lock held across `.await`, poison recovered).
  Each connection is handled by its own Router task; one request per connection. Streaming
  hands the send stream to a writer task that owns the delta receiver; the handler keeps the
  permit until the terminal frame (or writer failure) completes.
- `IrohClient` snapshots its `RwLock<BTreeMap<NodeId, EndpointAddr>>` peer map before awaiting
  network I/O; `add_peer` is a brief synchronous write. No lock is held across `.await`.
- `tensornet-gateway` streaming state owns the coordinator `JoinHandle` and delta receiver;
  dropping the SSE response drops the receiver, which cancels the coordinator request; the
  detached task exits after reporting consumer-disconnected without settling.

## Extension points (why this is reusable)

| Trait / type | M4-C implementation | Next implementation |
|---|---|---|
| `Engine` (`tensornet-engine`) | `MockEngine`, `LlamaServerEngine` + `generate_stream` bounded delta streaming | sharded layer adapter (M5) |
| `Directory`, `NodeTransport`, `NodeService` (`tensornet-net`) | `LocalNetwork` (loopback) and `IrohClient`/`IrohNode` (QUIC) for non-streaming + streaming (`infer_stream`) | gossip directory (M4-D); connection pooling/reuse (M4-D/M6) |
| `ManifestSource` (`tensornet-net`) | `Worker` signs fresh manifests; served by `IrohNode` | signed gossip/revocation (M4-D) |
| `Identity` store | `tensornet-identity` TNID key files + `TransportSecret`; CLI `--identity-key`; iroh key binding | OS keystore/revocation (M6) |
| Node manifest | `SignedNodeManifest` verified at register, refresh, server send, bootstrap client, and coordinator | signed manifest gossip/freshness/revocation (M4-D) |
| Wire contract | framed v2 inference (non-stream + `StreamChunk` on `tensornet.infer.stream.v1`) + directory v1 over QUIC; timeouts + global/per-peer in-flight caps | connection reuse (M4-D/M6); token-bucket/connection caps (M4-D/M6) |
| `Ledger` | in-memory map + journal | persistent ledger, global starter pool (M6) |
| `AuditSelector` seed | deterministic demo seed from request id | public randomness beacon revealed after commitment (M6) |
| `Placement` | whole-model fit-first | sharded ring planner (M5) |
| `Tiers` | `Public` only at the gateway | Verified / Confidential / Private (M6) |
| `ModelManifest` (`tensornet-llama`) | local GGUF scan + BLAKE3 pin; model digests advertised in signed node manifests | artifact fetch/provenance/allowlists (M6) |

## M4-C simplifications (explicit, not hidden)

- **One RPC per QUIC connection** (no pooling/multiplexing yet), for directory, non-streaming,
  and streaming RPCs. Streaming cancellation closes the connection. Pooling is deferred to
  M4-D/M6.
- **Tentative streaming with verification at completion**: content chunks before the finish
  chunk are unverified; the final receipt still binds the complete output and token count, and
  settlement/audit selection happen only after the terminal response. There is no per-token
  proof, activation replay, or cross-node mixing (fallback only while zero deltas were
  emitted).
- **Streaming requires a streaming-capable peer**: `tensornet.infer.stream.v1` is negotiated
  by ALPN; an M4-B peer's rejection is an ordinary failed attempt, never a silent downgrade to
  post-hoc non-streaming output. Non-streaming requests keep using `tensornet.infer.v2`.
- **SSE feature scope**: gateway always emits usage + `x_tensornet` on the finish chunk;
  client `stream_options`, `n>1` streaming, and CLI `demo`/`bench` streaming output are not
  implemented. The `serve` gateway streams automatically.
- **No WAN/scale streaming benchmark**: verified locally against llama.cpp and over loopback
  QUIC; production performance tuning (pooling, backpressure knobs, SSE compression) is later.
- **Bootstrap-only directory**: clients query the peers they were configured with (or added
  via `add_peer`); there is no transitive gossip, sequence number, revocation list, or
  invitation/admission system (M4-D). In internet online mode a client still needs at least
  one bootstrap peer id/ticket.
- **Model artifacts are not transferred**: signed node manifests carry model ids/digests and
  those digests are checked before use and bound into receipts; GGUF file download/provenance
  verification is not implemented.
- **Public tier only**: QUIC encrypts transport in transit, but iroh relays can observe
  connection metadata, and workers still see plaintext prompts; no TEE/crypto tiers yet.
- **Rate limiting is concurrency-based**: global and per-peer in-flight caps + operation
  timeouts + frame size caps; no token-bucket per-IP/per-key rate limit or max-connection
  limit yet.
- **Same Ed25519 key for signing and transport**: bound via `TransportSecret` (zeroized,
  redacted); key files remain Unix-permission protected, not passphrase-encrypted.
- **Local identity/lifecycle**: keys are local `TNID` files; TLS certificates are iroh's
  self-authenticated endpoint keys, no PKI. In online mode the endpoint waits up to 15 s for a
  relay at startup; a ticket is a startup snapshot.
- **Local demo**: without `--p2p`, identities/client swarms are ephemeral unless
  `--identity-key`, transport is in-process loopback, ledger is in-memory, single worker per
  node, no OS sandbox for llama-server, no sharding/invitations/TEE/persistence. Gateway
  streaming goes through the same coordinator streaming path over loopback.
