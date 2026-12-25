# Protocol (M4-A)

## Canonical encoding

All signed or transmitted structs use `serde` + `postcard` (`tensornet_core::codec`):

- struct fields are encoded in declaration order (no map ordering ambiguity);
- every signed structure carries an explicit schema version;
- `decode` rejects trailing bytes (`CoreError::TrailingBytes`) and truncated input;
- `RequestId` is validated at construction **and on deserialization**: 1..=128 ASCII bytes. A
  decoded id can never be empty, overlong, or non-ASCII.

## Message and request limits

Shared validation in `tensornet-core`:

- message rules are enforced at the gateway, coordinator, worker, engine, and wire layers;
- the model id is validated at the gateway, coordinator, worker, node/GGUF manifests, and wire;
- request token ranges are rejected by wire v2 and engine checks and capped by the gateway
  (`max_tokens` `1..=256`); the coordinator rejects `max_tokens == 0` and pre-authorizes
  `max_tokens * layers` against available credits.

| Rule | Limit |
|---|---|
| Messages per request | `1..=64` |
| Role | `1..=64` ASCII bytes, not blank |
| Content per message | not blank, `<= 256 KiB` |
| Total content across messages | `<= 1 MiB` |
| Model id | `1..=64` ASCII bytes of `[A-Za-z0-9._-]` |
| Request `max_tokens` (wire) | `1..=1_048_576` (gateway still caps clients at 256) |
| Request `context_tokens` (wire) | `1..=16_777_216` |

## Objects

### `ChatMessage`

`{ role: String, content: String }`. The message list is validated at the gateway,
coordinator, worker, and engine boundaries (`tensornet_core::validate_messages`). Requests
carry `messages` (not a single prompt string), so llama.cpp applies the model's chat template
exactly as the reference CLI does.

### `ReceiptBody` (schema `1`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `RECEIPT_SCHEMA_V1 = 1` |
| `request_id` | `RequestId` | binds the receipt to one coordinator request |
| `chunk` | `u32` | 0-based position in the receipt chain |
| `layer_lo`, `layer_hi` | `u32` | half-open layer range covered by this stage |
| `model_digest` | `[u8; 32]` | `ModelProfile.digest`: BLAKE3 of the GGUF file bytes (llama.cpp engine) or the synthetic mock domain digest |
| `engine_digest` | `[u8; 32]` | digest of the engine binary + configuration (see below) |
| `input_digest` | `[u8; 32]` | `messages_digest(messages)`: BLAKE3 of domain `tensornet.messages.v1` followed by `postcard(messages)` |
| `output_digest` | `[u8; 32]` | `BLAKE3(output_text_utf8_bytes)` |
| `accepted_tokens` | `u32` | output tokens the worker claims were produced |
| `nonce` | `[u8; 16]` | fresh OS randomness per receipt |
| `issued_unix_ms` | `u64` | worker clock at signing |

### Digest definitions

- **Input digest**: `tensornet_crypto::messages_digest(&messages)` — canonical postcard of the
  message list (roles, contents, order) under the `tensornet.messages.v1` domain. Changing a
  role, content, or message order changes the digest.
- **Output digest**: `BLAKE3(output.as_bytes())` with no domain prefix.
- **Model digest**:
  - `LlamaServerEngine`: `BLAKE3(GGUF file bytes)` computed by the scanner while pinning
    `ModelManifest`; also carried in `ModelProfile.digest` and `x_tensornet`.
  - `MockEngine`: `digest_domain("tensornet.mock-model.v1", b"mock-tiny")`.
- **Engine digest**:
  - `LlamaServerEngine`:
    `BLAKE3("tensornet.engine.llama.v1" || "llama-server|<hex blake3(llama-server binary)>|ctx=<ctx_size>|threads=<threads>")`.
    The binary is canonicalized before hashing.
  - `MockEngine`: `digest_domain("tensornet.mock-engine.v1", b"mock-engine")`.

### `SignedReceipt`

`ReceiptBody` + `signer: NodeId` + `signature: Vec<u8>` (64-byte Ed25519 signature; length is
validated on every verification).

Signature message: `b"tensornet.receipt.v1" || postcard(ReceiptBody)`. Ed25519 signatures are
deterministic, so re-signing the same body yields identical bytes.

### `ModelManifest` (format `1`)

Local JSON/Serde manifest produced by `tensornet_llama::ModelManifest` (`snake_case` field
names):

| Field | Type | Meaning |
|---|---|---|
| `format` | `u16` | `1` |
| `id` | `String` | 1..=64 ASCII bytes of `[A-Za-z0-9._-]`; derived from file name unless overridden |
| `file_name` | `String` | base file name only (1..=255 bytes, no separators/control characters) |
| `digest` | `[u8; 32]` (JSON array) | BLAKE3 of the GGUF file bytes |
| `size_bytes` | `u64` | file length at scan time (1..=512 GiB) |
| `architecture` | `String` | GGUF `general.architecture` (bounded ASCII) |
| `layers` | `u32` | `<arch>.block_count`, `1..=4096` |
| `weights_mb` | `u64` | `ceil(size_bytes / 1 MiB)`, at least 1 |
| `kv_kb_per_token` | `u64` | `ceil(sum_layers(kv_heads * (key_len + value_len) * 2 bytes) / 1024)`, at least 1 |

`ModelManifest::profile()` lowers this to `ModelProfile { id, digest, layers, weights_mb,
kv_kb_per_token }` for placement and receipts. `verify_file` re-scans the file and rejects any
size, digest, or metadata mismatch. Model manifest distribution over the network is M4-B
work (signed node-manifest gossip is M4-B/M4-D).

### `NodeManifest` (schema `1`) and `SignedNodeManifest`

What a worker advertises to the directory:

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `MANIFEST_SCHEMA_V1 = 1` |
| `node_id` | `NodeId` | Ed25519 public key of the advertising node (also the signer) |
| `device` | `DeviceProfile` | memory/device class; `memory_mb > 0`, `reserve_mb < memory_mb` |
| `models` | `Vec<ModelProfile>` | at least one; unique valid model ids; positive layers/weights/KV |
| `engine_digest` | `[u8; 32]` | engine digest bound in receipts |
| `issued_unix_ms` | `u64` | positive issue time |
| `expires_unix_ms` | `u64` | must be after issue; TTL `<= MAX_MANIFEST_TTL_MS` |

`SignedNodeManifest = { manifest: NodeManifest, signature: Vec<u8> }`, signature =
`Ed25519(signer = manifest.node_id, "tensornet.manifest.v1" || postcard(NodeManifest))`.
`SignedNodeManifest::sign` requires the signing identity to equal `manifest.node_id` and
validates the body first. `verify_at(now_unix_ms)` checks structure, validity window, and a
64-byte signature:

- `now_unix_ms <= expires_unix_ms` (else `Expired`);
- `issued_unix_ms <= now_unix_ms + 5 min` (else `NotYetValid`; tolerates clock skew);
- maximum TTL 7 days; default TTL 24 hours.

`LocalNetwork::register` verifies the manifest at current time before inserting it;
`LocalNetwork::refresh_manifest` verifies a freshly signed manifest for an already registered
`node_id` and replaces the stored one (the local swarm renews every 12 hours, half the default
TTL, while alive). The coordinator independently verifies every manifest returned by
`Directory` at current time and
**ignores invalid/tampered/expired/future-dated entries** before model selection, placement, or
digest-conflict checks, so a malicious directory cannot inject nodes or poison conflict checks.

### Identity key file (`TNID`, version `1`)

Local binary file for a node's Ed25519 seed (38 bytes exact):

| Offset | Size | Value |
|---|---|---|
| 0 | 4 | magic `TNID` |
| 4 | 2 | format version `1`, `u16` big-endian |
| 6 | 32 | Ed25519 seed |

Loading requires a regular file (no symlink; opened with `O_NOFOLLOW | O_NONBLOCK` and
device/inode re-checked against `lstat`), owned by the effective user, with no group/other
permission bits (`0600`), inside a parent directory owned by the effective user and not
group/other writable. Creation writes a temp file in the same private directory with mode
`0600`, `fsync`s it, publishes it with an atomic `hard_link` (never overwriting an existing
file), and removes the temp name on every path. `load_or_create` converges on the winner's key
if a concurrent creator wins the race. Seeds never appear in errors or `Debug` output.

## Wire contract v2 (`tensornet_net::wire`)

One frame on a byte stream (all integers big-endian):

```
[u32 frame_len][u16 version = 2][postcard(WireBody)]
```

`frame_len` counts the version header plus postcard body, must be in `2..=MAX_FRAME_BYTES`
(4 MiB), excluding the 4-byte length prefix. Limits: output `<= 2 MiB`, stream delta
`<= 64 KiB`, remote error message `1..=4096` bytes and free of control characters.

`WireBody` variants:

- `Request(InferRequest)`
- `Response(Box<InferResponse>)` (boxed to keep the enum small)
- `Error(RemoteError { request_id: Option<RequestId>, code, message })` with `RemoteErrorCode`
  in `{invalid_request, model_not_offered, generation_failed, overloaded, handler_failed,
  internal_error}`; `RemoteError::new` replaces control characters with spaces, trims, falls
  back to the code label when empty, and truncates on a UTF-8 char boundary.
- `StreamChunk(StreamChunk { request_id, delta })` — incremental text delta; the terminal
  frame for a request is always `Response` or `Error`. The frame type is defined in M4-A;
  token-by-token engine generation and gateway SSE wiring land in M4-C.

Validation on both encode and decode: version == 2; every embedded `RequestId` valid; request
model id, messages, `max_tokens`, `context_tokens` within limits; response output and chunk
delta sizes; remote error message rules. `decode_frame` checks prefix length against the
complete buffer and `MAX_FRAME_BYTES` before decoding; an unsupported version is rejected
before body decode; postcard trailing bytes are rejected. `read_frame`/`write_frame` operate on
any `AsyncRead`/`AsyncWrite`; `read_frame` returns `Ok(None)` on clean EOF before the first
byte, rejects zero/oversized declared lengths **before allocating**, and returns
`UnexpectedEof` for partial prefixes/bodies. Transports (M4-B) own per-operation timeouts and
must bound every read/write.

`LocalNetwork::infer` routes loopback calls through this framed contract: request frame →
handler → response frame, or an `Error` frame for handler failures. Handler
`NetError::Handler(message)` becomes `RemoteErrorCode::HandlerFailed`, other handler errors
become `Internal`, and the caller receives `NetError::Remote(RemoteError)`.

## Receipt chain verification (`tensornet_trust::verify_chain`)

1. chain is non-empty;
2. every receipt: schema == 1, same `request_id`, `chunk == index`, `layer_lo < layer_hi`,
   valid signature over the canonical message;
3. consecutive receipts: `prev.layer_hi == next.layer_lo` and
   `prev.output_digest == next.input_digest` (chain of custody);
4. when `expected_layers = Some(n)`: first `layer_lo == 0`, last `layer_hi == n`.

M3/M4-A use a one-receipt chain for the whole model (`chunk = 0`, `0..layers`). Multi-stage
chains are already verified and tested; sharded execution produces them in M5.

## Coordinator checks before settlement (`tensornet-node`)

After receiving `InferResponse` from the selected `node` (selected from manifests whose
signature and validity window verified at current time):

1. `response.request_id` equals the request id created for this call;
2. `response.receipt.signer == node`;
3. `verify_chain(request_id, [receipt], Some(model.layers))`;
4. `body.model_digest == model.digest`;
5. `body.engine_digest == manifest.engine_digest`;
6. `body.input_digest == messages_digest(&request.messages)`;
7. `body.output_digest == BLAKE3(response.output bytes)`;
8. `body.accepted_tokens == response.completion_tokens <= request.max_tokens`;
9. cost = `completion_tokens * model.layers`; when cost > 0,
   `Ledger::settle_work(client, node, cost)` runs atomically (pre-computed overflow checks; on
   any error nothing mutates). A verified zero-token completion is valid and free;
10. audit selection runs on the signed receipt.

Any mismatch returns `NodeError::ReceiptMismatch` and no credits move.

## Cost model

`cost = completion_tokens * model.layers` credits, charged after verification. The coordinator
pre-authorizes `max_tokens * model.layers` against `available = earned + starter - spent -
stake_locked - slashed`.

- Mock model: 12 layers; 24 output tokens cost 288 credits.
- `SmolLM2-135M-Instruct-Q4_K_M.gguf`: 30 layers, 101 MiB, 23 KiB KV per token; 8 output
  tokens cost 240 credits.

## Audit selection

`AuditSelector::new(rate_bps)` accepts `0..=10_000` basis points. Selection:

```
threshold = rate_bps * 2^64 / 10_000
value     = u64::from_be_bytes(BLAKE3("tensornet.audit.v1" || seed || postcard(SignedReceipt))[..8])
selected  = value < threshold
```

`rate_bps = 0` is never selected; `10_000` is always selected.

**M4-A demo seed:** `audit_seed_for(request_id) = BLAKE3(domain || request_id)`. This lets the
local demo exercise the exact selection code without a beacon. **Production requirement:** the
seed must be a public randomness value whose round is committed before delivery and published
after the receipt-logging deadline, so the worker cannot predict or grind selection.

## Engine sampling contract

Both engines are greedy:

- `MockEngine`: deterministic word sequence, at most 24 words.
- `LlamaServerEngine`: sends `temperature: 0.0`, `top_k: 1`, `top_p: 1.0`, `min_p: 0.0`,
  `repeat_penalty: 1.0`, `seed: 0`, `stream: false`, `cache_prompt: false` to llama-server's
  `/v1/chat/completions` over a private Unix socket. `accepted_tokens` is llama-server's
  `usage.completion_tokens`; `prompt_tokens` is `usage.prompt_tokens`. The engine rejects
  unknown model ids, invalid messages, and `max_tokens` outside `1..=ctx_size` (default 2048)
  before contacting the server. The gateway still caps client `max_tokens` at 256.

## Gateway HTTP contract

| Method | Path | Success | Errors |
|---|---|---|---|
| GET | `/health` | `200 {"status":"ok","service":"tensornet-gateway"}` | — |
| GET | `/v1/models` | `200` OpenAI list shape + `x_tensornet` metadata | `409 conflicting_model_digest`, `502 transport_error` |
| POST | `/v1/chat/completions` | `200` JSON `chat.completion` or `text/event-stream` chunks ending `data: [DONE]` | see below |

Error body: `{"error": {"message": "...", "type": "..."}}`.

| Status | `type` | Cause |
|---|---|---|
| 400 | `invalid_request_error` | malformed JSON, invalid `model` id, empty/over-limit `messages`, blank role/content, `max_tokens` outside `1..=256`, over-limit content |
| 402 | `insufficient_credits` | pre-authorization exceeds available credits |
| 404 | `model_not_found` | no online node hosts the model (after manifest verification) |
| 409 | `conflicting_model_digest` | verified nodes advertise different digests for the same model id |
| 503 | `no_placement` | no node has enough usable memory for the model + KV |
| 502 | `no_healthy_node` / `transport_error` / `verification_failed` | worker failed or receipt failed verification |
| 500 | `ledger_error` / `internal_error` | internal failure |

Non-streaming response includes `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`)
and `x_tensornet` (`node`, `cost`, `verified`, `audit_selected`). Streaming response emits an
assistant role chunk, one chunk per word delta, a final `finish_reason: "stop"` chunk, then
`[DONE]`. Streaming is still post-hoc word splitting after verified generation (M4-C switches
it to engine stream chunks).

## Open protocol items (M4-B+)

- iroh/QUIC transport implementing `Directory` + `NodeTransport` over wire v2 frames with
  peer binding, timeouts, and rate limits.
- Signed manifest gossip, freshness/sequence numbers, revocation lists, invitations/private
  meshes.
- Streaming engine API with receipt verification at completion for true token-by-token SSE.
- Activation-level digests + full-activation audit replay with calibrated tolerances.
- Multi-stage receipt chains from sharded rings; canary probes.
- Public randomness beacon for audits and ring assignment; VRF-based selection.
- Signed model manifests with provenance, hardware-bound identities.
- Ledger persistence/replication and global starter pool.
