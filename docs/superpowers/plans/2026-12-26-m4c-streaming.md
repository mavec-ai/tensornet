# M4-C True Streaming with Verification at Completion — Implementation Plan

Status: delivered 2026-12-26 (all tasks complete; see Delivered record below).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Token deltas stream from llama.cpp (or mock) engine through worker, transport and coordinator to OpenAI-compatible SSE gateway as they are produced, while the signed receipt still binds the complete output and credits settle only after final verification.

**Architecture:** `Engine::generate_stream` with bounded `mpsc::Sender<String>` deltas; `LlamaServerEngine` incrementally parses chunked HTTP/SSE from llama-server using a reusable streaming HTTP reader; `NodeService`/`NodeTransport` gain `infer_stream` with chunk-splitting fallbacks; `LocalNetwork` round-trips each `StreamChunk` frame; `IrohClient`/`IrohNode` serve a new ALPN `tensornet.infer.stream.v1`; coordinator splits preflight (`prepare_chat`) from execution (`chat_prepared_stream`) with zero-delta fallback rules and verification-before-settlement; gateway emits real incremental SSE with preflight HTTP errors, tentative content, final verified metadata chunk + `[DONE]`, or an SSE error event with no `[DONE]` on failure.

**Tech Stack:** Rust 1.96.1, edition 2024, tokio (mpsc, select, timeout), async-trait, iroh 1.7.0, axum SSE, futures-util unfold, serde_json, postcard wire v2 (unchanged schema).

**Spec:** `docs/superpowers/specs/2026-12-26-m4c-streaming-design.md`

## Global Constraints

- `#![forbid(unsafe_code)]`; no `unwrap`/`expect` on network/engine input; no new external crates (tensornet-engine adds `tokio.workspace = true`).
- Wire v2 schema/version unchanged. `StreamChunk` frames are used on the new ALPN `tensornet.infer.stream.v1`; non-streaming ALPN `tensornet.infer.v2` behavior unchanged.
- Existing M4-B tests/API stay compatible: default `infer_stream` impls on `NodeService` and `NodeTransport`; `Engine::generate_stream` default falls back to `generate`.
- Limits: SSE line <= 1 MiB; HTTP headers <= 64 KiB; decoded response body <= 16 MiB; chunk-size line <= 1 KiB; chunked trailer lines bounded; streamed output <= `MAX_OUTPUT_BYTES` (2 MiB); single wire chunk <= `MAX_CHUNK_BYTES` (64 KiB); delta channel capacity 64 (`DELTA_CHANNEL_CAPACITY`/`STREAM_CHANNEL_CAPACITY`).
- Verification-before-settlement invariant: `finish_request` only after terminal `InferResponse`; any stream error/cancel/mismatch/verification failure => no settlement, no audit record.
- No cross-node mixing: coordinator fallback to another candidate only while zero deltas forwarded. Once a non-empty delta reached caller, failure ends the request with error. `IrohClient::infer_stream` never silently downgrades to non-streaming `infer` (ALPN rejection is an ordinary failed attempt).
- Gateway: preflight failures return real HTTP status codes before SSE; SSE emits role chunk, incremental content chunks, final finish chunk with `usage` + `x_tensornet` only after verified settlement, then `[DONE]`; failure after SSE started emits one SSE error event `{"error":{"message":...,"type":...}}` and ends WITHOUT finish chunk or `[DONE]`; chunks before finish are tentative.
- Cancellation: dropping caller delta receiver/SSE stream propagates: coordinator reports consumer disconnected and skips settlement; transport closes connection/returns error; server writer stops and drops receiver; engine send fails and stops generation / closes llama HTTP stream.
- Before every commit: subagent review; fix findings; gates clean: fmt check, clippy workspace `-D warnings`, `cargo test --workspace`, rustdoc `-D warnings`, env-gated real llama tests (M3 + M4-B + new streaming), CLI two-process SSE smoke.
- Disk is tight (~3.4 GiB free, target cleaned): build with `CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4`; clean as needed.

## Review Focus

1. Verification/settlement: tampered final output/receipt in streaming path produces error event, no `[DONE]`, no finish chunk, ledger balances unchanged; final chunks forwarded to caller assemble to the signed `InferResponse.output`; coordinator never retries after any non-empty delta was forwarded; fallback across nodes only on zero-delta failures.
2. Cancellation/backpressure: dropping delta receiver stops engine generation (mock returns error immediately, llama HTTP stream dropped), releases limiter permit on server, closes connection, leaves server healthy; bounded channels prevent unbounded buffering.
3. Hostile/large inputs: oversized SSE line / HTTP headers / decoded body / chunk-size line / accumulated output / output > 2 MiB; malformed chunked framing / truncated Content-Length / malformed JSON / missing usage or `[DONE]` / non-UTF8 lines fail cleanly as errors, no panic or unbounded allocation; fallback output > 64 KiB splits into legal chunks.
4. llama.cpp streaming correctness: `stream: true` + `stream_options.include_usage`; final text built from forwarded deltas == non-stream output; usage token counts correct; retry-once only before first delta; timeout bounds entire stream; supervisor mutex held across stream; server relaunch on early failure.
5. iroh streaming protocol: server sends only `StreamChunk`s then exactly one terminal `Response`/`Error`; wrong frame kind => sanitized `InvalidRequest`, overload => `Overloaded` with no chunks; client enforces request_id match, non-empty chunks, cumulative byte cap, assembled == final output; EOF/unexpected frames => Transport errors; old-peer ALPN rejection fails attempt cleanly; non-stream path untouched.

---

### Task 1: `tensornet-engine` streaming API

**Files:**
- Modify: `crates/tensornet-engine/Cargo.toml`, `crates/tensornet-engine/src/lib.rs`

**Interfaces:**
- Produces:
  - `pub type DeltaSender = tokio::sync::mpsc::Sender<String>;`
  - `pub const DELTA_CHANNEL_CAPACITY: usize = 64;`
  - `Engine::generate_stream(&self, request: &GenerateRequest, deltas: DeltaSender) -> Result<Generation, EngineError>` default: call `generate`, send full text as one delta if non-empty (ignore closed receiver), return generation.
  - `MockEngine::generate_stream`: sends first word bare, later words with leading space (matching `split_deltas` behavior / final joined text); awaited; closed receiver => `EngineError::GenerationFailed("stream consumer closed")`; final `Generation` identical to `generate`.
- Consumes: existing `Engine`, `MockEngine`, `GenerateRequest`, `Generation`, `EngineError`.

- [x] **Step 1: Tests**: mock stream collects deltas == generate text, >1 delta, token counts equal; closed receiver => error and no panic; default trait impl on a custom non-overriding engine emits full output once (and handles empty output with zero deltas).
- [x] **Step 2: Implement** private helper in `MockEngine` for validation + words/prompt tokens; trait default; `tokio` dependency.
- [x] **Step 3: `cargo test -p tensornet-engine`; clippy clean.**

### Task 2: `tensornet-llama` HTTP streaming + SSE + `LlamaServerEngine::generate_stream`

**Files:**
- Modify: `crates/tensornet-llama/src/http.rs`, `src/engine.rs`, `src/lib.rs` (exports if needed), `Cargo.toml` (tokio `sync` already via workspace tokio likely full features — verify)
- Tests: inline unit tests in `http.rs` and `engine.rs`, ignored real test in existing tests file

**Interfaces:**
- Produces in `http.rs`:
  - `open_json_stream(path, body, header_timeout) -> Result<StreamingHttpResponse, LlamaError>` where `StreamingHttpResponse { status: u16, body: StreamingBody }`; response headers parsed incrementally (<= 64 KiB), status line + headers validated; `Connection: close`, `Content-Type: application/json`, `Content-Length`.
  - `StreamingBody::next_line(&mut self, max: usize) -> Result<Option<String>, LlamaError>`: incremental HTTP body decoder for chunked / Content-Length / close-delimited; chunk-size line <= 1 KiB, extensions ignored, CRLF validated, trailers consumed; decoded total <= 16 MiB; yields UTF-8 lines trimmed of trailing `\r`; line > max => protocol error (`LlamaError::Http`); clean EOF `Ok(None)`; truncated chunked/Content-Length => `LlamaError::Http`. For non-200 status, caller reads bounded body for error message via same streaming interface.
- Produces in `engine.rs`:
  - `SseParser` internal incremental parser (feed line -> optional data payload; `data:` lines joined with `\n`; blank line dispatches; comments/other fields ignored; EOF dispatches pending data).
  - `LlamaServerEngine::generate_stream` using shared validation helper, body with `stream: true`, `stream_options: {"include_usage": true}`, under supervisor mutex + `timeout(request_timeout, ...)`; parses payloads: `[DONE]`, JSON error object, `usage.prompt_tokens`/`completion_tokens`, non-empty `choices[0].delta.content`; accumulates text <= 2 MiB; requires `[DONE]` and usage; sends each piece to delta sink (`emitted` AtomicBool before send); sink closed => `GenerationFailed`; retry-once only when `emitted == false` and attempt 0 on transport/HTTP 5xx/timeout (drop server, relaunch, retry); returns `Generation` with assembled text + usage tokens.
- Consumes: existing supervisor, engine error mapping, `MAX_OUTPUT_BYTES` (from tensornet-net? llama currently may not depend on net — define local `MAX_STREAM_OUTPUT_BYTES = 2 * 1024 * 1024` or add net dep only if already present; check Cargo.toml and avoid cycles).

- [x] **Step 1: Tests**: HTTP fake `UnixListener` serving chunked SSE split across arbitrary writes with extensions/trailers/Content-Length/close-delimited/truncated/oversized header/oversized line/oversized body; SseParser multi-line data, comments, CRLF, EOF dispatch; engine SSE payload handling with fake line source: multiple deltas forwarded in order, null/empty content ignored, usage parsed, missing `[DONE]`/missing usage => error, JSON error object => error, oversized output => error, sink closed => error; ignored real test: collect deltas (>1), concat == non-stream output and token counts, matches `llama-completion` greedy text, and cancellation drops stream (optional).
- [x] **Step 2: Implement** HTTP streaming reader, SSE parser, `generate_stream`.
- [x] **Step 3: `cargo test -p tensornet-llama`; real ignored tests run; clippy clean.**

### Task 3: `tensornet-net` streaming traits + `LocalNetwork::infer_stream`

**Files:**
- Modify: `crates/tensornet-net/src/lib.rs`

**Interfaces:**
- Produces:
  - `pub type DeltaSender = tokio::sync::mpsc::Sender<String>;`
  - `pub const STREAM_CHANNEL_CAPACITY: usize = 64;`
  - `pub fn split_text_chunks(text: &str, max_bytes: usize) -> Vec<&str>` (UTF-8 boundary split; non-empty chunks <= max_bytes; empty input => empty vec; max_bytes must be > 0—if 0 return empty or assert? design: return Vec::new for 0 or handle safely; builder decides, documented).
  - `NodeService::infer_stream(&self, request, deltas: DeltaSender)` default: `infer`, then forward output split via `split_text_chunks(..., MAX_CHUNK_BYTES)`, stop sending on closed receiver, return response.
  - `NodeTransport::infer_stream(&self, node, request, deltas: DeltaSender)` default same over `infer`.
  - `LocalNetwork::infer_stream(&self, node, request, deltas)` inherent + `NodeTransport` override: validate/round-trip request frame as in `infer`; closed caller receiver => `NetError::Transport("stream consumer disconnected")`; forwarder task splits each non-empty delta to <= `MAX_CHUNK_BYTES`, round-trips each `StreamChunk` frame through `encode_frame`/`decode_frame`, forwards; awaits service + forwarder; maps outcome to Response/Error frames round-tripped as in `infer`.
- Consumes: wire v2 `StreamChunk`, codecs, existing `LocalNetwork::infer`.

- [x] **Step 1: Tests**: `split_text_chunks` respects multibyte char boundaries, exact multiples, empty input, chunk max; custom service without `infer_stream` override returning > 64 KiB output streams multiple valid `<= MAX_CHUNK_BYTES` chunks that concatenate to output; native streaming service forwards deltas incrementally; error mapped to `NetError::Remote`; unknown node; caller closes receiver mid-stream => Transport error; default transport fallback streams full output.
- [x] **Step 2: Implement**.
- [x] **Step 3: `cargo test -p tensornet-net`; clippy clean.**

### Task 4: `tensornet-node` worker streaming + coordinator prepare/stream

**Files:**
- Modify: `crates/tensornet-node/src/lib.rs` (and `local.rs` only if needed)

**Interfaces:**
- Produces:
  - `Worker::handle_infer_stream(&self, request, deltas) -> Result<InferResponse, NetError>` sharing validation/model lookup/input digest/receipt signing helpers with `handle_infer`; calls `engine.generate_stream`; receipt output_digest/completion tokens from final `Generation`.
  - `impl NodeService for Worker` overrides `infer_stream`.
  - `pub struct PreparedChat` with `pub fn request_id(&self) -> &RequestId` (private fields).
  - `Coordinator::prepare_chat(&self, request) -> Result<PreparedChat, NodeError>` (all existing preflight: validation, manifest fetch/filter, unique model, candidate ranking, preauth, scheduler no-fit check; no worker RPC).
  - `Coordinator::chat_prepared(&self, &PreparedChat) -> Result<ChatOutcome, NodeError>` (existing non-stream loop).
  - `Coordinator::chat(&self, request)` = prepare + chat_prepared (unchanged behavior).
  - `Coordinator::chat_stream(&self, request, deltas: DeltaSender) -> Result<ChatOutcome, NodeError>` = prepare + chat_prepared_stream.
  - `Coordinator::chat_prepared_stream(&self, &PreparedChat, deltas) -> Result<ChatOutcome, NodeError>`: attempt loop with per-attempt channel + forwarder to caller (non-empty deltas only, atomically records whether any delta forwarded); on `Ok(response)` -> `finish_request` (verify/settle/audit) and return; on verification/receipt error -> immediate error, no settlement; on transport/service error -> if emitted: `NoHealthyNode` without fallback, else try next candidate; caller closed -> `NodeError::Transport(NetError::Transport("stream consumer disconnected"))`, no settlement; if all candidates failed without emitting -> `NoHealthyNode { attempts, last }`.
- Consumes: `Engine::generate_stream`, `DeltaSender`, `NodeTransport::infer_stream`, existing `finish_request`, scheduler, ledger.

- [x] **Step 1: Tests**: Worker stream deltas concatenate to output and receipt verifies (output_digest, accepted_tokens); Worker native streaming engine path; coordinator `chat_stream` with mock worker delivers same outcome as `chat`; preflight error (e.g. insufficient credits) occurs in `prepare_chat`; fallback when first candidate fails before emitting -> second succeeds and output has no mixed text; no fallback once first candidate emitted a delta then failed -> `NoHealthyNode`, ledger unchanged after preauth released/not settled; streaming verification failure (tampered output) -> error, no balance change/no audit; cancellation (caller drops receiver) -> error and no settlement; zero-delta successful response (empty output) works; `chat` non-stream regression tests unchanged.
- [x] **Step 2: Implement** refactors and streaming methods.
- [x] **Step 3: `cargo test -p tensornet-node`; clippy clean.**

### Task 5: `tensornet-iroh` streaming ALPN server/client

**Files:**
- Modify: `crates/tensornet-iroh/src/lib.rs`, `src/server.rs`, `src/client.rs`, `src/endpoint.rs` (ALPN list), tests `tests/transport.rs`, `tests/real_llama.rs`

**Interfaces:**
- Produces:
  - `pub const ALPN_INFERENCE_STREAM: &[u8] = b"tensornet.infer.stream.v1";` endpoint builder ALPN list includes infer v2, infer stream v1, directory v1.
  - Server `StreamInferHandler` registered on ALPN; `NodeState::handle_infer_stream`: accept one bi, read one frame (wrong variant => sanitized `InvalidRequest`; else request), limiter permit or `Overloaded` terminal Error with no chunks, channel capacity 64, writer task owns `SendStream` and writes each non-empty delta as `StreamChunk { request_id, delta }` (split oversized defensively with `split_text_chunks` if needed) under `io_timeout`; `timeout(request_timeout, service.infer_stream(request, delta_tx))`; recover SendStream from writer; map outcome to terminal Response/Error (same mapping as non-stream; timeout => `GenerationFailed("inference request timed out")`; writer write failure => close connection, no terminal frame); write terminal under `io_timeout`, finish, close grace; permit held throughout; on client cancel writer sees send error/drops receiver => service sink closed.
  - Client `IrohClient::infer_stream` (NodeTransport override): connect on `ALPN_INFERENCE_STREAM` (ALPN rejection => ordinary `NetError::Transport`, no downgrade); open bi, write validated `Request`, finish; loop frames under `infer_timeout`: `StreamChunk` matching request_id, non-empty delta, cumulative `<= MAX_OUTPUT_BYTES`, forward to caller (caller closed => close connection + `Transport("stream consumer disconnected")`); terminal `Response` matching request_id and assembled text == response.output (else `Transport("streamed chunks do not match final output")`); `Error` => `NetError::Remote`; EOF/unexpected => Transport; close connection at end.
- Consumes: Task 3 traits, wire v2 frames, existing limiter/timeouts/config.

- [x] **Step 1: Tests** (offline loopback, `tests/transport.rs`): end-to-end streaming through IrohClient/IrohNode with streaming service (multiple chunks, concatenation + final response); non-overriding service fallback output > 64 KiB arrives as multiple legal chunks; tampered server (chunks + response.output mismatch) rejected; wrong request_id chunk rejected; missing/extra terminal frame/EOF rejected; server wrong frame kind => InvalidRequest; overload => Remote(Overloaded) no chunks; cancellation (drop receiver mid-stream) server handler stops / releases permit / server remains healthy; non-stream infer still works on same node/server; ALPN list includes stream. Real ignored test `tests/real_llama.rs`: streaming chat over iroh produces >1 delta, concatenation equals non-streaming model output, receipt verified, balances settled.
- [x] **Step 2: Implement**.
- [x] **Step 3: `cargo test -p tensornet-iroh`; real ignored tests; clippy clean.**

### Task 6: `tensornet-gateway` incremental SSE + preflight HTTP errors

**Files:**
- Modify: `crates/tensornet-gateway/src/lib.rs`, `crates/tensornet-gateway/Cargo.toml` (if tokio features needed)

**Interfaces:**
- Produces:
  - `chat_completions_inner`: existing JSON/messages/model/max_tokens validation, then `coordinator.prepare_chat(ChatRequest)` before JSON vs SSE branching; preflight `NodeError` maps to existing HTTP status codes (402/404/409/503/400 etc.), no SSE started.
  - Non-stream: `coordinator.chat_prepared(prepared)` -> existing JSON body unchanged.
  - Stream: `prepared.request_id()` for `chatcmpl-<id>`; `(delta_tx, delta_rx)` channel 64; spawn task `coordinator.chat_prepared_stream(prepared, delta_tx)`; `stream::unfold` SSE events: role chunk, then each non-empty delta content chunk, then await task: Ok(outcome) -> finish chunk with `finish_reason:"stop"`, `usage` and `x_tensornet` (`node`, `cost`, `verified`, `audit_selected`) on the chunk object -> `[DONE]`; Err(error) -> single `data: {"error":{"message","type"}}` event (same NodeError->ApiError mapping), end stream with no finish chunk and no `[DONE]`; JoinError -> `internal_error` error event, no `[DONE]`.
  - Drop stream drops `delta_rx` -> cancellation propagation; remove `split_deltas`/`streaming_response`; extend `chunk_json` for optional finish metadata; keep existing non-stream/health/models behavior.
- Consumes: `Coordinator::{prepare_chat, chat_prepared, chat_prepared_stream}`, `PreparedChat`, `ChatOutcome`, `ChatRequest`.

- [x] **Step 1: Tests**: existing gateway tests updated (word-split test replaced by mock token deltas concatenating to same output); incremental delivery with a gated engine proving first content chunk reaches HTTP body before second delta is released; preflight errors with `stream:true` return real HTTP status (402 insufficient credits, 404/unknown model/no node, 400 invalid) with JSON error body (not SSE); verification failure in streaming => SSE has role + content chunks + error event, no finish chunk, no `[DONE]`, ledger balances unchanged; success final chunk carries verified metadata (`verified: true`, node id, cost, audit flag) and usage matching outcome; role chunk first; stream ends `[DONE]`; cancellation test: dropping response body mid-stream leads to coordinator cancellation/no settlement (can be node-level or gateway-level).
- [x] **Step 2: Implement**.
- [x] **Step 3: `cargo test -p tensornet-gateway`; clippy clean.**

### Task 7: Docs, gates, CLI smoke, reviewed commits

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`
- Spec/plan already added under `docs/superpowers/{specs,plans}/`

- [x] **Step 1: Update docs** per spec: streaming flow (engine SSE `stream: true` + `stream_options.include_usage`, chunked HTTP reader, SseParser), new ALPN `tensornet.infer.stream.v1` frame sequence (Request -> StreamChunk* -> Response|Error), M4-C semantics (tentative chunks, verification-at-completion, settlement/audit only after verification, no fallback after first delta, assembled == signed output, cancellation), gateway SSE contract (preflight HTTP errors, role/content/final finish chunk with usage + x_tensornet after verification + `[DONE]`, error event without finish/`[DONE]` on mid-stream failure, no client `stream_options` handling), threat-model additions/residuals (tentative output visible before verification, no connection pooling, no cross-node mixing, output caps per stream, old-peer ALPN non-interop for streaming), roadmap M4-C done with deliverables/deferrals and M4-D next, README status/capability table/quickstart notes.
- [x] **Step 2: Run full gates**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (env reduced debug to save disk), `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, real llama ignored tests (M3 llama + M4-B real llama over iroh + new streaming real llama), CLI two-process P2P SSE smoke (node A real SmolLM2, node B mock/peer, `curl -N` shows incremental SSE and verified final metadata), bench sanity if feasible.
- [x] **Step 3: Subagent review before each commit** (suggested coherent commits: (1) engine+llama streaming, (2) net+node streaming/coordinator, (3) iroh streaming ALPN, (4) gateway SSE, (5) docs); fix every finding and re-run affected gates; commit cleanly with clear messages.
- [x] **Step 4: Final `git status` clean**; clean `target/` if disk requires; record final test counts/evidence in plan delivered record.

## Self-review notes

- Spec coverage: engine API/defaults/mock/llama SSE+HTTP reader; net traits/split/fallback/LocalNetwork round-trip; worker receipt + coordinator prepare/stream fallback/verification/cancel; iroh ALPN/server/client/limits; gateway preflight/incremental/final metadata/error event/DONE; docs/gates/smoke all mapped.
- Type consistency: `DeltaSender = tokio::sync::mpsc::Sender<String>` shared across engine/net/node/iroh/gateway; `STREAM_CHANNEL_CAPACITY = 64`; `split_text_chunks` used by fallbacks and transports; `PreparedChat::request_id`; `ALPN_INFERENCE_STREAM`.
- Review focus tests assigned: verification/no-settlement (Task 4/5/6), cancellation/backpressure (Task 1/2/3/4/5/6), hostile/large inputs (Task 2/3/5), llama framing/retry/timeout (Task 2), iroh protocol (Task 5).

## Delivered record (2026-12-26)

All tasks implemented and verified.

- `tensornet-engine`: `DeltaSender`/`DELTA_CHANNEL_CAPACITY`, `Engine::generate_stream` default
  fallback, `MockEngine::generate_stream` word deltas, 7 unit tests in crate.
- `tensornet-llama`: incremental streaming HTTP reader (`open_json_stream`/`StreamingBody`),
  single-buffer `SseParser`/`SseConsumer`, `LlamaServerEngine::generate_stream` with
  `stream: true` + `stream_options.include_usage`, caps, transport vs generation error
  classification, retry-once only before first delta (including post-header stream failures),
  consumer-closed cancellation; 41 unit tests (+5 ignored real tests passing, including
  `real_llama_streaming_matches_non_streaming_and_reference`).
- `tensornet-net`: `DeltaSender`, `STREAM_CHANNEL_CAPACITY`, `split_text_chunks`, default
  `infer_stream` fallbacks, `LocalNetwork::infer_stream` framed chunk round-trips, caller-closed
  select + service-future cancellation race, assembled `== output` check with 2 MiB cap; 30
  tests.
- `tensornet-node`: `Worker::handle_infer_stream`, `PreparedChat`/`prepare_chat`/
  `chat_prepared`/`chat_stream`/`chat_prepared_stream`, caller-closed select + transport race,
  assembled `== output` verification before settlement, deterministic newest-issue manifest
  dedupe; 29 tests.
- `tensornet-iroh`: `ALPN_INFERENCE_STREAM` server writer task (permit held through terminal
  write) + client `infer_stream` validation/cancellation; 15 unit + 22 localhost QUIC + 1
  ignored real llama test passing.
- `tensornet-gateway`: preflight + incremental SSE state machine with final verified metadata,
  error-event/no-`[DONE]`, disconnect cancellation; 12 tests.
- Docs updated: README, architecture, protocol, threat-model, roadmap.
- Gates: `cargo fmt --all -- --check` clean; `cargo clippy --workspace --all-targets -- -D
  warnings` clean; `cargo test --workspace` 212 passed, 0 failed, 6 ignored; ignored real tests
  all run and passed (5 llama + 1 iroh); `RUSTDOCFLAGS="-D warnings" cargo doc --workspace
  --no-deps` clean.
- Pre-commit review findings resolved before committing: post-header transport errors
  reclassified as retryable before any delta; SSE event data consolidated into one bounded
  buffer; trait doc scoped to override cancellation contract; retry/body/cancel/HTTP-cap tests
  added; unreachable post-`[DONE]` strictness removed and documented; coordinator/LocalNetwork
  caller-close detection before first delta with future cancellation; assembled-output
  verification in coordinator and LocalNetwork; iroh permit held through terminal frame write;
  duplicate manifest dedupe by newest issue; gateway disconnect test observes engine future
  cancellation directly.
- CLI two-process P2P SSE smoke: node B (mock) gateway streamed real SmolLM2 from node A over
  QUIC via `curl -N`: 7 content deltas `The`/` capital`/` of`/` France`/` is`/` Paris`/`.`,
  finish chunk with `finish_reason: "stop"`, `usage {prompt_tokens: 39, completion_tokens: 8,
  total_tokens: 47}`, `x_tensornet {verified: true, cost: 240, node: 0b22…}`, then
  `data: [DONE]`; Ctrl-C exited both nodes with code 0 and no leftover llama-server.
- Pre-commit subagent reviews performed for each coherent commit group; findings resolved.
