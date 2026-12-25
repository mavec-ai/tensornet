# M4-C: true token streaming with verification at completion

Status: implemented/delivered (user approved: "gas lanjut dan lakukan yg terbaik ..."); see
the delivered record in `docs/superpowers/plans/2026-12-26-m4c-streaming.md`.
Date: 2026-12-26
Milestone: M4-C (streaming)

## Intent and why

M4-B delivered authenticated P2P inference and signed receipts, but the gateway still waits for
the complete verified answer and then word-splits it into SSE chunks. M4-C makes streaming
real end-to-end: llama.cpp token deltas flow from the worker engine through the worker,
transport, coordinator, and OpenAI-compatible SSE gateway as they are produced, while the
receipt still binds the complete final output and credits settle only after the final receipt
verifies.

## Goals

- `Engine` gains an object-safe streaming method using a bounded async delta channel:
  `generate_stream(&self, request, deltas: DeltaSender) -> Result<Generation, EngineError>`.
  - `MockEngine` streams the same deterministic words/tokens as `generate`.
  - `LlamaServerEngine` sends `stream: true` + `stream_options: {"include_usage": true}` to
    llama-server over its Unix socket, incrementally parses HTTP chunked/SSE responses, forwards
    each non-empty `choices[0].delta.content` piece, accumulates final text, and reads
    `usage.prompt_tokens` / `usage.completion_tokens` from the usage chunk. Retry-once rules
    match non-stream generation but never retry after any delta was emitted.
- Worker streaming: `Worker::handle_infer_stream` runs the same validation/receipt logic as
  `handle_infer` via `engine.generate_stream`; receipt `output_digest` and
  `accepted_tokens` bind the complete assembled output and final completion tokens.
- Transport streaming traits: `NodeService::infer_stream` and `NodeTransport::infer_stream`
  with default fallbacks (call non-stream `infer`, forward full output as one delta) so
  existing custom services/tests keep working; `Worker`, `LocalNetwork`, and `IrohClient`
  override them.
- Wire v2 `StreamChunk` frames carry deltas over a dedicated streaming ALPN
  `tensornet.infer.stream.v1`; existing inference ALPN `tensornet.infer.v2` and wire v2 schema
  stay unchanged (no version bump). LocalNetwork `infer_stream` also round-trips each chunk
  through `encode_frame`/`decode_frame`.
- Coordinator split into `prepare_chat` (validation, verified manifests, placement,
  pre-authorization) and execute (`chat_prepared`, `chat_prepared_stream`, plus convenience
  `chat`, `chat_stream`) so the gateway returns real HTTP errors (400/402/404/409/503) for
  preflight failures before opening an SSE stream.
- Streaming fallback semantics: coordinator may retry another candidate only if the failed
  attempt emitted zero deltas. Once any delta reached the caller, a failure or receipt
  mismatch ends the stream with an error (no transparent node switch, no settlement).
- Client-side stream integrity: `IrohClient::infer_stream` enforces chunk `request_id`
  equality, cumulative chunk bytes <= `MAX_OUTPUT_BYTES`, and assembled chunks == final
  `InferResponse.output` before accepting the final response.
- Gateway SSE is truly incremental: role chunk first, then content deltas as they arrive, then
  (after final receipt verification + settlement + audit selection) a final finish chunk
  carrying `finish_reason: "stop"`, `usage`, and `x_tensornet` (`node`, `cost`, `verified`,
  `audit_selected`), then `data: [DONE]`. On a failure after streaming started, emit a single
  SSE error event `data: {"error":{"message":...,"type":...}}` and end the stream WITHOUT a
  finish chunk or `[DONE]`; no credits move. Streaming output before the final event is
  tentative/unverified.
- Cancellation: dropping the SSE stream / delta receiver propagates backpressure/closure:
  transport returns an error, connection closes, server writer drops the delta receiver, the
  engine's `delta.send().await` fails and generation stops (llama-server HTTP stream dropped);
  coordinator skips settlement and reports stream closure.
- Tests: engine streaming unit tests (mock + llama SSE parser), HTTP streaming chunked reader
  tests, worker/local/iroh streaming, coordinator fallback/no-retry/verification/cancellation,
  gateway incremental SSE/preflight HTTP errors/error-event/no-DONE, ignored real llama
  streaming equality with non-stream/`llama-completion`, and manual CLI P2P SSE smoke.

## Non-goals

- No connection pooling/reuse (still one QUIC connection per RPC). Deferred to M4-D/M6.
- No change to receipt schema, wire v2 schema, model digests, audit selection, ledger, or
  manifest protocol.
- No streaming for `tensornet demo`/`bench` output (they keep using full responses); CLI
  `serve --p2p` gateway gets streaming automatically through the gateway.
- No SSE `stream_options` request handling from OpenAI clients (gateway always emits the final
  usage/x_tensornet metadata chunk; unknown client fields remain ignored).
- No audit/replay service, gossip, revocation, OS sandbox, or artifact fetch (M4-D/M6).
- No multi-choice (`n>1`) streaming; `n` stays unsupported/ignored as before.

## Anti-goals (failure modes)

- Settling credits or emitting `[DONE]` for a stream whose final receipt failed verification.
- Letting a partial stream from one node be silently concatenated with another node's retry.
- Displaying chunks that differ from the final signed `response.output`.
- Blocking/hanging on a stalled llama-server stream, unbounded SSE line/chunk memory, or
  retrying after deltas already reached the client.
- Breaking non-streaming inference, wire v2 tests, or M4-B transport behavior.
- Leaking unverified output as verified (gateway must not include `verified: true` metadata on
  failure; success final chunk is only sent after verification).

## Constraints

- Rust 1.96.1, edition 2024, `#![forbid(unsafe_code)]`, no new external crates (tokio sync
  channels and existing futures-util already available; tensornet-engine gains tokio dep for
  `DeltaSender` alias / mpsc).
- llama-server streaming facts verified locally against llama.cpp 1.1.0:
  - response headers: `HTTP/1.1 200 OK`, `Content-Type: text/event-stream`,
    `Transfer-Encoding: chunked`, `Keep-Alive` (HTTP/1.1 chunked body);
  - events are `data: <json>\n\n`; role-only initial chunk has `delta.content: null`; content
    chunks have `delta.content` strings; final choice chunk has `finish_reason:"stop"` and
    `delta:{}`; with `stream_options: {"include_usage": true}` an extra chunk with
    `choices: []` and `usage: {prompt_tokens, completion_tokens, total_tokens}` precedes
    `data: [DONE]`;
  - without `include_usage`, streaming chunks contain no `usage` field (only timings), so
    `stream_options.include_usage` is required for reliable token accounting;
  - deltas for the reference prompt concatenate to `"The capital of France is Paris."`,
    usage `{prompt_tokens:39, completion_tokens:8}`, identical to non-streaming.
- Limits: SSE line <= 1 MiB; accumulated streamed text <= 2 MiB (same as wire
  `MAX_OUTPUT_BYTES`); HTTP headers <= 64 KiB; decoded response body <= 16 MiB; delta channel
  capacity 64.
- All existing gates + env-gated real tests pass; review-before-commit with subagents.

## Approaches considered

### 1. How to request streaming on the wire

- **New ALPN `tensornet.infer.stream.v1` using existing wire v2 frames (chosen)**: streaming
  requests are normal `WireBody::Request` frames sent on a separate ALPN; server responds with
  zero or more `WireBody::StreamChunk` then terminal `Response`/`Error`. Non-streaming ALPN
  `tensornet.infer.v2` stays exactly as M4-B. Capability is negotiated by ALPN; old peers reject
  streaming connections cleanly while non-streaming keeps working. No wire schema/version
  churn. An ALPN rejection from an M4-B peer is an ordinary failed streaming attempt: since
  zero deltas were emitted, the coordinator may try the next candidate; if every candidate
  rejects streaming, the request fails with a normal error (HTTP status before SSE if
  preflight/route selection allows, otherwise an SSE error event). `IrohClient::infer_stream`
  does not silently downgrade to non-streaming `infer`, because that would hide missing
  streaming capability and turn one delta into a post-hoc replay behind a streaming API.
  Non-streaming requests continue to use `tensornet.infer.v2` and interop with M4-B peers.
- **Add `stream: bool` to `InferRequest` and bump wire to v3**: changes signed/wire schema and
  forces docs/tests/version churn for every peer; rejected.
- **Always stream on the existing ALPN and have non-stream clients discard chunks**: simpler
  routing but forces all non-streaming inference through the new engine SSE path, weakening
  regression isolation and breaking M4-B frame expectations; rejected.

### 2. Engine streaming API

- **`async fn generate_stream(&self, request, deltas: mpsc::Sender<String>) -> Result<Generation, EngineError>` (chosen)**:
  object-safe through `async_trait`, bounded channel gives natural backpressure, cancellation
  is just receiver drop / send error, and the final `Generation` still carries complete text +
  token counts for receipt signing. Default trait implementation falls back to `generate` and
  emits the full output as one delta.
- **Return `Stream<Item = Result<Delta>> + Final`**: complex lifetimes/object safety and harder
  to propagate final token counts/errors; rejected.
- **Callback closure**: borrow/lifetime friction across async tasks; rejected.

### 3. Verification vs streaming ordering

- **Tentative streaming, verify at completion (chosen)**: chunks are forwarded as produced;
  coordinator verifies the final receipt and settles before emitting the final successful
  finish event. Failure after streaming starts yields an SSE error event, no `[DONE]`, no
  settlement. Client/coordinator additionally checks assembled chunks equal the signed final
  output so displayed text cannot diverge from the receipt. Preflight errors happen before SSE
  starts (HTTP status codes preserved).
- **Buffer until verified then replay chunks**: not true streaming (current M4-B behavior);
  rejected as the goal.
- **Settle on chunks/partial**: violates verify-before-settle; rejected.

### 4. Connection pooling

Deferred: reusing QUIC connections requires multiplexing multiple bi streams per connection
with per-stream handler tasks, connection health/retry semantics, and new tests. One RPC per
connection is correct and sufficient for M4-C; defer to M4-D/M6.

## Design

### 1. `tensornet-engine`

- Export `pub type DeltaSender = tokio::sync::mpsc::Sender<String>;` and
  `pub const DELTA_CHANNEL_CAPACITY: usize = 64;` (engine crate adds `tokio.workspace = true`).
- `Engine` trait adds:
  ```rust
  async fn generate_stream(
      &self,
      request: &GenerateRequest,
      deltas: DeltaSender,
  ) -> Result<Generation, EngineError> {
      let generation = self.generate(request).await?;
      if !generation.text.is_empty() {
          let _ = deltas.send(generation.text.clone()).await;
      }
      Ok(generation)
  }
  ```
- `MockEngine`: factor validation + seed/word/prompt-token computation into a private helper;
  `generate` joins words as before; `generate_stream` sends `word` for the first word and
  `" word"` for subsequent words (await; if receiver closed returns
  `EngineError::GenerationFailed("stream consumer closed")`), returning the identical
  `Generation`.
- `LlamaServerEngine`:
  - factor request validation into a helper shared by `generate`/`generate_stream`.
  - `generate_stream` body adds `"stream": true` and `"stream_options": {"include_usage": true}`.
  - stream operation wrapped in `tokio::time::timeout(request_timeout, ...)`, under the same
    supervisor mutex as `generate`; failure before any delta and on attempt 0 (transport/HTTP
    5xx/timeout) drops the server, relaunches and retries once; any failure after `emitted` is
    true (AtomicBool set before sending a delta) returns `EngineError::GenerationFailed`
    without retry; sink closed → error, HTTP stream dropped.
  - SSE parser (`SseParser` incremental: collects `data:` lines, dispatches on blank line,
    ignores comments/other fields, joins multi-line data with `\n`; EOF with pending data
    dispatches it). Payload handling: `[DONE]` ends stream; JSON error object → error; gather
    `usage.prompt_tokens`/`completion_tokens`; forward non-empty
    `choices[0].delta.content`; accumulate text <= 2 MiB; require both `[DONE]` and usage;
    assemble `Generation { text, prompt_tokens, completion_tokens }`.
  - HTTP streaming reader in `tensornet-llama::http`: `open_json_stream(path, body) ->
    StreamingHttpResponse { status, body: StreamingBody }`; parses status/headers
    incrementally (64 KiB header cap, shared header parser), supports incremental chunked
    transfer (size line <= 1 KiB, chunk extensions ignored, trailers consumed, CRLF checked),
    Content-Length and close-delimited modes, total decoded cap 16 MiB; `next_line(max)` yields
    UTF-8 lines with `\r` trimmed and bounded line length; clean EOF returns `Ok(None)`;
    truncated chunked/Content-Length returns protocol `LlamaError::Http`. Non-200 responses are
    still readable bounded for error message extraction.
  - Unit tests: Mock streaming equality/cancel; SseParser events/usage/DONE/multi-line/errors;
    Llama SSE consume with fake lines (including sink closed, missing usage/DONE, error object,
    oversized output); HTTP streaming fake UnixListener chunked split across reads, trailers,
    close/content-length, truncated, oversized headers; ignored real test collects deltas,
    verifies >1 delta, concatenation == non-stream output and token counts, and matches
    `llama-completion` greedy output.

### 2. `tensornet-net` traits and LocalNetwork

- `pub type DeltaSender = tokio::sync::mpsc::Sender<String>;`,
  `pub const STREAM_CHANNEL_CAPACITY: usize = 64;`, and a shared UTF-8 chunking helper
  `split_text_chunks(text: &str, max_bytes: usize) -> Vec<&str>` (splits on char boundaries
  so every chunk is non-empty and <= `max_bytes`; returns empty for empty input) in
  tensornet-net (same concrete sender type as the engine alias). `MAX_CHUNK_BYTES` from wire
  v2 (64 KiB) is the transport chunk cap.
- Default `infer_stream` on both `NodeService` and `NodeTransport`: call `infer(request)`,
  then forward `response.output` split with `split_text_chunks(&output, MAX_CHUNK_BYTES)` via
  `deltas.send(...).await` (skip if output empty; if the receiver closes, stop sending and
  still return the computed response). This makes the zero-delta fallback valid for every
  legal output up to `MAX_OUTPUT_BYTES` (2 MiB), never one oversized frame.
- `LocalNetwork::infer_stream` (inherent + NodeTransport impl): framed Request validation as
  in `infer`; creates `(delta_tx, delta_rx)` channel; forwarder task reads deltas, skips empty
  deltas, splits each delta with `split_text_chunks(&delta, MAX_CHUNK_BYTES)` (defensive for
  engines/services emitting a large delta), wraps each piece as
  `WireFrame::StreamChunk(StreamChunk { request_id, delta })`, round-trips through
  `encode_frame`/`decode_frame` (validates chunk bounds), forwards to caller `DeltaSender`
  (stops if caller closed); calls `service.infer_stream(request, delta_tx)`; awaits
  forwarder; wraps final outcome as Response/Error frame round-tripped as before and returns
  `NetError::Remote` on error. `infer` non-stream unchanged. Tests cover a >64 KiB fallback
  output crossing many chunks.

### 3. `tensornet-node`

- `Worker`: refactor validation/model lookup/input digest into helper;
  `handle_infer_stream(request, deltas)` calls `engine.generate_stream`, then signs the same
  receipt body from the final `Generation`; `handle_infer` calls `engine.generate`; shared
  receipt signing helper. `impl NodeService for Worker` overrides `infer_stream` to call
  `handle_infer_stream`.
- `Coordinator`:
  - `pub struct PreparedChat` (fields private) holding validated request, client id, verified
    model, ranked candidate `NodeId`s, verified manifests map (node→`NodeManifest`), and
    generated `RequestId`; `pub fn request_id(&self) -> &RequestId`.
  - `pub async fn prepare_chat(&self, request: ChatRequest) -> Result<PreparedChat, NodeError>`:
    current preflight from `chat` (validation, manifests fetch/filter, unique model, candidate
    list, preauth balance, scheduler no-fit check, ranking). No network RPC to workers.
  - `pub async fn chat(&self, request) -> Result<ChatOutcome, NodeError>`: prepare + non-stream
    execute (behavior unchanged).
  - `pub async fn chat_prepared(&self, prepared) -> Result<ChatOutcome, NodeError>`:
    non-stream execute loop (`transport.infer`, fallback on error, `finish_request`).
  - `pub async fn chat_stream(&self, request, deltas) -> Result<ChatOutcome, NodeError>`:
    prepare + `chat_prepared_stream`.
  - `pub async fn chat_prepared_stream(&self, prepared, deltas) -> Result<ChatOutcome, NodeError>`:
    for each candidate up to max attempts, create attempt channel `(attempt_tx,
    attempt_rx)` and spawn forwarder from attempt deltas to caller `deltas`, recording an
    `AtomicBool emitted` for non-empty deltas (skip empty). Call
    `transport.infer_stream(node, req, attempt_tx)`, await forwarder (JoinError → error).
    If caller closed → return `NodeError::Transport(NetError::Transport("stream consumer
    disconnected"))` without settlement. On `Ok(response)` → `finish_request` (receipt verify,
    settle, audit) and return outcome; verification error returns immediately without
    settlement. On `Err(err)`: if `emitted` → return `NoHealthyNode` (no fallback after
    emitting); else record last error and try next candidate. If all fail →
    `NoHealthyNode { attempts, last }`.
  - `finish_request` unchanged (single receipt, no partial states); streaming outcome is
    identical to non-streaming for the same final output/tokens.

### 4. `tensornet-iroh`

- Add `pub const ALPN_INFERENCE_STREAM: &[u8] = b"tensornet.infer.stream.v1";`; endpoint
  builder `alpns` includes infer v2, infer stream v1, directory v1; server Router accepts a
  `StreamInferHandler` on the new ALPN. Non-stream handler/client behavior unchanged.
- Server `NodeState::handle_infer_stream`: accept one bi stream under `io_timeout`; read one
  frame; require `WireBody::Request` (wrong variant → sanitized `InvalidRequest` Error as
  before); try limiter permit (none → `Overloaded` Error, no chunks); create channel capacity
  64 and spawn writer task owning the `SendStream`: reads deltas, writes each non-empty as
  `WireBody::StreamChunk { request_id, delta }` under `io_timeout`, stops on write error and
  drops receiver (cancelling the service sink); await `timeout(request_timeout,
  service.infer_stream(request, delta_tx))`; await writer to recover `SendStream` and write
  status (writer write failure → close connection, no terminal frame); map outcome to terminal
  `Response`/`Error` and write under `io_timeout`, finish, close grace. Permit held for whole
  attempt; timeout dropping service drops sender → writer finishes → terminal
  `GenerationFailed("inference request timed out")`.
- Client `NodeTransport::infer_stream`: connect on `ALPN_INFERENCE_STREAM` with
  `connect_timeout`; open bi, write `WireBody::Request` (validated locally), finish send side;
  loop reading frames under `infer_timeout`: `StreamChunk` requires matching `request_id`,
  non-empty delta appended to assembled text and forwarded to caller sender, cumulative bytes
  <= `MAX_OUTPUT_BYTES`, caller send failure closes connection and returns
  `Transport("stream consumer disconnected")`; terminal `Response` requires matching
  `request_id` AND `assembled == response.output` (else `Transport("streamed chunks do not
  match final output")`); `Error` → `NetError::Remote`; EOF/unexpected frames → Transport.
  Close connection after completion/timeout.

### 5. Gateway (`tensornet-gateway`)

- Preflight in `chat_completions_inner`: validate JSON/messages/model/max_tokens as today,
  then `coordinator.prepare_chat(ChatRequest)` before choosing JSON vs SSE; preflight errors
  map to real HTTP status codes (existing `From<NodeError>`), no SSE started.
- Non-stream: `coordinator.chat_prepared(prepared)` → existing JSON body unchanged.
- Stream: take `prepared.request_id()` for `chatcmpl-<id>`, generate `created`, build SSE
  `Event` stream via `futures_util::stream::unfold` state:
  - create `(delta_tx, delta_rx) = mpsc::channel::<String>(64)`; spawn task running
    `coordinator.chat_prepared_stream(prepared, delta_tx)` returning `Result<ChatOutcome,
    NodeError>`.
  - events: (1) role chunk `{"role":"assistant","content":""}`; (2) for each delta from
    `delta_rx` (non-empty), a content chunk as before; (3) once `delta_rx` closes, await task:
    - `Ok(outcome)`: emit final finish chunk (`choices[0].delta={}`, `finish_reason:"stop"`,
      plus `usage` and `x_tensornet` fields on the chunk object), then `data: [DONE]`;
    - `Err(error)`: emit `data: {"error":{"message":...,"type":...}}` using the same NodeError→
      ApiError mapping, then end stream (no finish chunk, no `[DONE]`);
    - task JoinError: emit `internal_error` error event, no `[DONE]`.
  - dropping the response stream drops `delta_rx` → coordinator/transport/engine cancellation
    as above; SSE sets no new headers; content-type `text/event-stream` via axum `Sse`.
- Remove post-hoc `split_deltas` and `streaming_response`; keep `chunk_json` helper extended
  for optional metadata fields. `ChatOutcome` fields used for final metadata.
- Tests: existing `streaming_reconstructs_the_same_text` (mock deltas), preflight HTTP errors
  with stream=true (402/404), gateway incremental delivery using a gated test Engine (first
  delta arrives before release of second half), streaming verification failure (tampered
  output → SSE error event, no `[DONE]`, no finish chunk, ledger balances unchanged),
  final chunk contains verified usage/x_tensornet on success, client disconnect cancellation
  (optional node-level cancellation test).

### 6. Docs and gates

- Update README, docs/architecture.md, docs/protocol.md, docs/threat-model.md, docs/roadmap.md:
  new streaming ALPN and flow, engine SSE/`include_usage`, tentative-before-verify semantics,
  SSE final metadata/error event/no `[DONE]` on failure, cancellation/no-settlement, fallback
  rule, connection pooling deferral, M4-C done/M4-D next, honest limits (chunks visible before
  verification; no stream_options client support; no pooling).
- Gates: fmt check, clippy workspace `-D warnings`, workspace tests, rustdoc `-D warnings`,
  real llama ignored tests (M3 + M4-B + new streaming real test), CLI two-process SSE smoke
  (mock B + real A streaming model output over QUIC via curl `-N`).

## Security analysis (summary)

- Verification before settlement preserved: coordinator only calls `finish_request` on final
  `InferResponse`; streaming failure/cancel/verification failure never moves credits; final
  success SSE chunk with `x_tensornet.verified=true` emitted only after verification.
- Honesty: chunks before finish are tentative; failure yields an SSE error event with no
  finish/[DONE]; assembled chunks are checked to equal the final signed output at both the
  iroh client (streaming RPC) and the LocalNetwork/coordinator path (Worker deltas assemble to
  generation text; Engine mock/llama final text is built from forwarded deltas; iroh client
  compares assembled chunks with final response.output).
- No cross-node mixing: fallback only before any delta forwarded; once emitted, any failure
  ends the stream with an error.
- DoS bounds: bounded mpsc channels (backpressure), SSE line 1 MiB, output 2 MiB, HTTP
  headers 64 KiB, decoded body 16 MiB, chunk-size line 1 KiB, request/infer timeouts, RAII
  limiter permits, one connection per RPC; cancellation drops sinks/connections promptly.
- No unsafe; no new crates; no seed/secret exposure changes; wire v2 schema unchanged.

## Open questions / left to the builder

None blocking. Builder may refine internal module layout, exact error strings, and test
helpers, provided the public behavior, ALPN/wire framing, limits, verification/cancellation
semantics, and invariants above are preserved.
