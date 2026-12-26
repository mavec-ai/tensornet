# M5-A: layer-sharded reference ring, speculative K+1, multi-stage receipts and fit-first ring placement

Status: delivered (M5-A, 2026-12-26)
Date: 2026-12-26
Milestone: M5-A (first increment of M5 layer-sharded speculative ring)
Follows: M4-E-2 connection pooling/multiplexing/benchmarks (delivered through `0fa07c3`)

## Intent and why

Models that do not fit one node's usable memory still cannot be served: placement is
whole-model only (`tensornet-sched`), `ReceiptBody`/`verify_chain` already support
multi-stage layer ranges but nothing produces multi-stage chains, settlement pays one node,
and there is no hidden-state/activation RPC, per-shard KV cache, speculative verification or
ring coordinator.

M5-A builds the complete layer-sharded ring **contract and runtime** with a deterministic
reference shard engine, real speculative K+1 verification + KV rollback, multi-stage signed
receipts with per-stage layer-token settlement, fit-first heterogeneous ring placement,
hot-spare retry with prompt re-prefill, streaming/non-streaming coordinator paths and public
iroh mux transport. Whole-model behavior (MockEngine, llama.cpp, existing manifests/wire v2,
receipt schema, tests, CLI) stays unchanged and fit-first selects it whenever any node fits
the model whole. The ring runtime in M5-A is explicitly scoped to the reference shard model;
the `ShardEngine`/wire contracts are generic extension points for M5-B.

## Research findings (executed 2026-12-26)

- `llama-server --version` → `1.1.0 (build 12774)`. Its help exposes only local GPU layer
  offload/split (`--gpu-layers`, `--split-mode {none,layer,row,tensor}`), pooled embeddings
  (`--embedding`, `--pooling`), speculative draft-model flags (`--spec-draft-*`), slot KV
  save/restore and `--rpc` llama.cpp RPC backends. It has **no** HTTP/CLI API to load an
  arbitrary layer range `[lo, hi)`, accept hidden-state inputs, or return hidden states at a
  layer boundary. Stock llama.cpp cannot be a network layer-shard worker without a custom
  native backend/upstream API.
- Workspace lint is `unsafe_code = "forbid"`; linking `libllama` for a custom C FFI shard
  adapter is not admissible in this workspace. A native shard adapter therefore requires a
  separate upstream/custom backend and is deferred to **M5-B**.
- Existing assets we reuse: `ReceiptBody` has `chunk`, `layer_lo`, `layer_hi`,
  `accepted_tokens`, digests; `tensornet_trust::verify_chain` verifies chunk sequence,
  contiguous non-empty layer ranges, digest link `prev.output_digest == next.input_digest`
  and exact `0..layers` coverage; `NodeManifest`/`ModelProfile` are schema 1 and must not
  change; `Ledger::settle_work` is single worker; `NodeTransport::infer`/`infer_stream`
  carry only text requests/responses; public iroh mux ALPNs/pool/abuse controls exist;
  `LocalNetwork` round-trips frames through codecs; `Tier::Public` is the only gateway tier.

## Goals

### 1. Activation tensor, F16 codec and transcript binding (`tensornet-core`, `tensornet-crypto`)

- `tensornet_core::activation` (re-exported at crate root):
  - `pub const MAX_ACTIVATION_ROWS: u32 = 4096;`
    `pub const MAX_ACTIVATION_COLS: u32 = 4096;`
    `pub const MAX_ACTIVATION_ELEMENTS: u32 = 1_048_576;`
    `pub const MAX_ACTIVATION_BYTES: usize = 4 * 1024 * 1024;`
    `pub const F16_MAX_FINITE: f32 = 65504.0;`
  - `ActivationEncoding::{F32Le, F16Le}` (Clone, Copy, Debug, PartialEq, Eq, Serialize,
    Deserialize) with `elem_size() -> usize` (4/2).
  - `ActivationTensor` has **private** fields `rows: u32, cols: u32, encoding:
    ActivationEncoding, data: Vec<u8>` and accessors `rows(), cols(), encoding(), data()`.
    Derives Clone, Debug, PartialEq, Eq, Serialize; implements `Deserialize` by decoding a
    helper struct and calling `validate()` so invalid tensors cannot enter through serde or
    the wire codec.
  - Invariants enforced by every constructor, `validate()`, and `Deserialize`:
    - `1 <= rows <= MAX_ACTIVATION_ROWS`, `1 <= cols <= MAX_ACTIVATION_COLS`;
    - `u64::from(rows) * u64::from(cols) <= u64::from(MAX_ACTIVATION_ELEMENTS)`;
    - `data.len() == elements * encoding.elem_size()`;
    - every element is finite after decoding (`F32Le`: exponent all ones rejected; `F16Le`:
      exponent bits `0x1f` rejected). No NaN or ±Inf may exist in a valid tensor.
  - Constructors/helpers returning `Result<_, CoreError>` using new
    `CoreError::InvalidActivation(String)`:
    - `from_f32(rows, cols, encoding, values: &[f32])` — validates shape, `values.len() ==
      rows*cols`, rejects non-finite values, and for `F16Le` rejects `|value| > 65504.0`
      (`F16Le` overflow); `-0.0` is preserved.
    - `from_bytes(rows, cols, encoding, data: Vec<u8>)` — validates shape/length and finite
      decode (F32 bytes checked for non-finite; F16 bit patterns with exponent 31 rejected);
      stores bytes unchanged. `F32Le` stores exact little-endian bits.
    - `validate(&self) -> Result<(), CoreError>` and `to_f32(&self) -> Result<Vec<f32>,
      CoreError>` (decode after validate; F16 decode is exact widening).
  - Safe-Rust IEEE 754 binary16 conversion helpers in the module:
    - `f32_to_f16_bits(value: f32) -> Result<u16, CoreError>`: reject non-finite and
      `|value| > 65504.0`; round-to-nearest-even on the 11-bit significand; normals
      (`2^-14..=65504`), subnormals (`2^-24..2^-14`), signed zero; exponent carry from
      rounding increments the exponent; subnormal rounding may produce the smallest normal.
    - `f16_bits_to_f32(bits: u16) -> Result<f32, CoreError>`: reject exponent `0x1f`
      (Inf/NaN); zero/subnormal `(-1)^sign * mantissa / 2^24` exact in f32; normal exact
      widening; preserve signed zero.
    - `F16Le` data bytes are 2-byte little-endian pairs in row-major order.
    - Pinned bit vectors (tests): `0.0→0x0000`, `-0.0→0x8000`, `1.0→0x3c00`,
      `-2.0→0xc000`, `2^-14→0x0400`, `2^-24→0x0001`, `65504.0→0x7bff`; `65505.0` and
      `65504.0 + f32::EPSILON*65504.0` rejected; ties: `2^-25→0x0000`, `3*2^-25→0x0002`;
      normal midpoint `1.0 + 2^-11` (exact f32 `0x3f801000`) ties to even `0x3c00`, and
      `1.0 + 3*2^-11` (exact f32 `0x3f803000`) ties to even `0x3c02` (odd lower significand
      rounds up); positive ties with odd lower half choose the even neighbor. Normals
      satisfy `|f16(x)-x| <= x*2^-11`, subnormals `<= 2^-25`, signed zero round-trips.
- `tensornet_crypto::ShardTranscript` (re-exported):
  - Domain bytes `b"tensornet.shard.transcript.v1"` fed raw (no length prefix).
  - `ShardTranscript::new() -> Self`; `Clone`; `update_tensor(&mut self, tensor:
    &ActivationTensor) -> Result<(), CryptoError>`; `finalize(&self) -> Digest`.
  - Each update encodes the tensor with `tensornet_core::codec::encode(tensor)` (postcard of
    the struct in field order `rows, cols, encoding, data`) first (on encode error returns
    `CryptoError::Encode` without mutating the hasher), then feeds `u64_be(encoded.len()) ||
    encoded_bytes` to the hasher. `finalize` clones the hasher state, finalizes, returns the
    32-byte digest. Empty transcript digest is BLAKE3 of the raw domain bytes (asserted as a
    fixed golden hex literal after implementation).
- Core pure-data types shared by engine/net/node (no duplicate definitions):
  - `pub const MAX_SHARD_FORWARD_TOKENS: u32 = 128; pub const MAX_SHARD_ROLLBACK_TOKENS: u32 =
    128;` (defined once in core and re-exported by `tensornet-net::shard`).
  - `ShardForwardInput::{Prompt { messages: Vec<ChatMessage> }, Tokens { ids: Vec<u32> },
    Hidden(ActivationTensor)}` (Clone, Debug, PartialEq, Eq, Serialize, Deserialize).
  - `ShardForwardOutput { hidden: Option<ActivationTensor>, logits: Option<ActivationTensor>,
    prompt_tokens: Option<u32> }` (Clone, Debug, PartialEq, Eq, Serialize, Deserialize).
  - Validation helpers in core (`ShardForwardInput::validate_wire`,
    `ShardForwardOutput::validate_wire`) return `Result<(), CoreError>`:
    - Prompt: `validate_messages`; Tokens: `1..=MAX_SHARD_FORWARD_TOKENS` ids (each `u32`;
      engine validates vocab); Hidden: tensor invariant valid.
    - Output: exactly one of `hidden`/`logits` is `Some`; tensor invariant valid;
      `prompt_tokens`, when `Some`, must be nonzero (`validate_wire` rejects `Some(0)`); the
      wire layer additionally enforces `1..=MAX_REQUEST_TOKENS`, and the worker/coordinator
      enforce exact prompt/role consistency against the request.
- `ShardTranscript::update_tensor` returns `Result<(), CryptoError>` (encoding is canonical
  and fallible by API contract; `postcard` errors are not reachable for a valid tensor, so
  tests cover determinism/order/encoding sensitivity/empty golden rather than an artificial
  encode failure).
- Tests: shape/row/col/element caps; hostile byte lengths; NaN/Inf rejected in `from_f32`,
  `from_bytes`, deserialize; F16 bit vectors and tie rounding above; transcript determinism,
  tensor-order sensitivity, encoding sensitivity, empty digest golden.

### 2. Reference shard engine, tokenizer and draft proposer (`tensornet-engine`)

- Module `tensornet_engine::shard` (re-exporting core `ShardForwardInput/Output`):
  - `ShardOpenConfig { request_id: RequestId, chunk: u32, model: ModelProfile, layer_lo: u32,
    layer_hi: u32, context_tokens: u32 }` (Clone, Debug, PartialEq, Eq, Serialize,
    Deserialize; request structs below likewise).
  - `ShardForwardRequest { request_id, chunk, input: ShardForwardInput }`
  - `ShardRollbackRequest { request_id, chunk, tokens: u32 }`
  - `ShardCloseRequest { request_id, chunk }`
  - `#[async_trait] pub trait ShardEngine: Send + Sync`:
    - `fn engine_digest(&self) -> Digest; fn models(&self) -> Vec<ModelProfile>;`
    - `async fn open_shard(&self, config: ShardOpenConfig) -> Result<(), ShardEngineError>;`
    - `async fn forward_shard(&self, request: ShardForwardRequest) ->
      Result<ShardForwardOutput, ShardEngineError>;`
    - `async fn rollback_shard(&self, request: ShardRollbackRequest) ->
      Result<(), ShardEngineError>;`
    - `async fn close_shard(&self, request: ShardCloseRequest) ->
      Result<(), ShardEngineError>;`
    - Cancellation contract: if a futures is dropped before completion, no KV/transcript
      state change may be observable (atomic) or the affected session must be poisoned until
      Close; `ReferenceShardEngine` mutates under its in-memory lock without yielding after
      validation, so dropped futures are atomic/no-ops.
  - `ShardEngineError` (thiserror, PartialEq, Eq): `ModelNotOffered(String)`,
    `InvalidLayerRange { layer_lo, layer_hi, layers }`, `InvalidContextTokens`,
    `SessionExists`, `SessionNotFound`, `SessionLimit`, `SequenceTooLong { max: u32, got: u32
    }`, `InvalidInput(String)`, `RollbackTooLarge { requested: u32, available: u32 }`.
  - `#[async_trait] pub trait DraftProposer: Send + Sync { async fn propose(&self, model:
    &ModelProfile, messages: &[ChatMessage], generated: &[u32], count: usize) ->
    Result<Vec<u32>, String>; }`; `#[derive(Clone, Copy, Debug, Default)]
    ReferenceDraftProposer` implements exact greedy oracle proposals via
    `reference_continue_tokens` (below).
- Public constants/functions/details (module `shard::reference`, re-exported):
  - `REFERENCE_MODEL_ID = "shard-ref-tiny"`, `REFERENCE_LAYERS = 8`, `REFERENCE_HIDDEN = 8`,
    `REFERENCE_VOCAB = 16`, `REFERENCE_WEIGHTS_MB = 120`, `REFERENCE_KV_KB_PER_TOKEN = 1`,
    `REFERENCE_MAX_SEQUENCE = 4096`, `REFERENCE_MAX_TOKENS = 4096` (max `max_tokens` accepted
    by whole `Engine::generate`; sequence cap still applies), `REFERENCE_MAX_SESSIONS = 256`,
    `REFERENCE_SESSION_TTL = Duration::from_secs(300)`,
    `REFERENCE_ATTN_SCALE: f32 = 0.353_553_38` (f32 nearest to `1/sqrt(8)`),
    `REFERENCE_LN_EPS: f32 = 1e-5`, domains/data as listed:
    - model digest `= digest_domain(b"tensornet.shard-ref.model.v1", b"shard-ref-tiny")`;
      `reference_model() -> ModelProfile { id, digest, layers: 8, weights_mb: 120,
      kv_kb_per_token: 1 }`.
    - engine digest `= digest_domain(b"tensornet.shard-ref.engine.v1",
      b"reference-shard-engine-v1")`; `ReferenceShardEngine::new()` (also `Default`,
      `Clone` sharing its session map via `Arc<Mutex<...>>`) exposes `session_count(&self) ->
      usize` for tests.
    - token domain `b"tensornet.shard-ref.token.v1"`; weight domain
      `b"tensornet.shard-ref.weight.v1"`.
  - Vocabulary (fixed, same 16 words as MockEngine, in order): `["woven", "shard",
    "verified", "credit", "peer", "layer", "swift", "honest", "compact", "tessellated",
    "receipt", "bonded", "warm", "local", "shared", "quiet"]`.
  - `reference_tokenize(messages: &[ChatMessage]) -> Result<Vec<u32>, EngineError>`:
    `validate_messages` (map to `InvalidMessages`); iterate messages in order and
    `content.split_whitespace()` in order; token id = `u32::from(domain_digest[0]) % 16`
    where `domain_digest = digest_domain(token_domain, word.as_bytes())`; count must be
    `1..=4096`, otherwise `EngineError::ContextTooLong { max: 4096, got }` (new variant;
    display `"context length {got} exceeds maximum {max}"`).
  - `reference_prompt_tokens(messages) -> Result<u32, EngineError>` = tokenized length.
  - `reference_token_valid(token: u32) -> bool` (`token < 16`).
  - `reference_word(token: u32) -> Option<&'static str>`.
  - `reference_detokenize(tokens: &[u32]) -> Result<String, EngineError>`: invalid token →
    `EngineError::GenerationFailed("invalid reference token".to_owned())`; joins words with
    single ASCII space; empty slice → `""`.
  - `reference_argmax(logits: &[f32]) -> Result<u32, EngineError>`: requires `logits.len()
    == 16` and all finite, otherwise `GenerationFailed`; picks the smallest index on ties
    (`max_by` style starting at index 0, replace only if `value > best`).
  - `reference_greedy_tokens(messages, max_tokens) -> Result<Vec<u32>, EngineError>`:
    tokenize prompt; validate `max_tokens` nonzero and `<= REFERENCE_MAX_TOKENS`
    (`InvalidMaxTokens { max: 4096, got }`), then `prompt_len + max_tokens <= 4096` else
    `ContextTooLong { max: 4096, got: prompt_len + max_tokens }`; runs the exact model math
    below from an empty scratch KV, returns exactly `max_tokens` greedy token ids.
  - `reference_continue_tokens(messages, generated: &[u32], count: u32) -> Result<Vec<u32>,
    EngineError>` (oracle helper; used by `ReferenceDraftProposer`): tokenizes/validates
    messages first; every generated token must be valid (`< 16`) else
    `GenerationFailed("invalid reference token")`; `count == 0` returns `Ok(Vec::new())`;
    computes `total = prompt_len + generated.len() + count` in u64 and requires `total <=
    4096` else `ContextTooLong { max: 4096, got: total.min(u64::from(u32::MAX)) as u32 }`;
    feeds prompt+generated through scratch KV and greedy-decodes exactly `count` next
    tokens. `ReferenceDraftProposer::propose` rejects a model other than exact
    `reference_model()` (id + digest) with `Err("model is not the reference shard
    model".to_owned())`, validates `count`/generated lengths fit `usize`, and maps
    `reference_continue_tokens` errors via `to_string()`.
- **Exact model math** (protocol artifact; f32 scalar evaluation in the stated order, no
  FMA, no transcendentals; `exp` is deliberately not used so split equivalence is bit-exact
  across platforms):
  - `ref_param(layer: u32, name: &str, index: u32) -> f32`: material = `layer.to_be_bytes()
    || (name.len() as u16).to_be_bytes() || name.as_bytes() || index.to_be_bytes()`; digest =
    `digest_domain(weight_domain, material)`; `u = u32::from_be_bytes(digest[0..4])`;
    `centered = (u % 2001) as i64 - 1000`; return `(centered as f32) / 12_500.0`.
  - Parameters: layer `l in 0..8`, matrices row-major index `out * in_dim + in`:
    `wq`, `wk`, `wv`, `wo` (8×8: out 0..8, in 0..8), `ff1` (out 16, in 8), `ff2` (out 8, in
    16); embedding matrix `embed` layer `u32::MAX` (token 0..16, dim 0..8), positional `pos`
    layer `u32::MAX` (position 0..4096, dim 0..8), output head `proj` layer `8` (token
    0..16, dim 0..8). No learned layer-norm parameters.
  - Initial hidden for token `t` at position `p`: `x[i] = ref_param(u32::MAX, "embed", t*8 +
    i) + ref_param(u32::MAX, "pos", p*8 + i)` for i in 0..8.
  - Layer `l` on input vector `x` at position `p` (KV length before append must equal `p`):
    1. `q[i]`, `k[i]`, `v[i]` = fold `j=0..8` from `0.0f32`: `acc + w[i][j] * x[j]` for
       `wq/wk/wv`; append `(k, v)` to layer `l` KV at index `p` (batch computes into temporary
       KV and commits only on success).
    2. `scores[t]` for `t=0..=p`: dot folded `i=0..8` from `0.0`: `q[i] * key[t][i]`; score
       `= dot * REFERENCE_ATTN_SCALE`.
    3. `max_score` = sequential max over `t=0..=p` (`>` replacement). `raw[t] = 1.0 /
       (1.0 + (max_score - scores[t]))`; `sum` folded ascending; `weight[t] = raw[t] /
       sum`; `context[i]` folded `t=0..=p` ascending: `acc + weight[t] * value[t][i]`.
    4. `attn_out[i]` = fold `j=0..8`: `wo[i][j] * context[j]`. `h = layer_norm([x[i] +
       attn_out[i]]; eps=1e-5)`.
    5. `ff[o]` for `o=0..16`: `sum = fold i=0..8 ff1[o][i]*h[i]`; `ff[o] = if sum > 0.0 {
       sum } else { 0.0 }`. `g[i]` = fold `o=0..16`: `ff2[i][o] * ff[o]`. `y =
       layer_norm([h[i] + g[i]]; eps=1e-5)`.
    6. `layer_norm(v[8])`: `mean = (fold sum ascending) / 8.0`; `var = (fold ((v[i]-mean)^2)
       ascending) / 8.0`; `inv = 1.0 / (var + 1e-5).sqrt()`; `out[i] = (v[i] - mean) * inv`.
  - Stage forward with `rows` input rows: validate `kv_len + rows <= 4096`; for layers `l`
    ascending `lo..hi`, for rows `r` ascending `0..rows` at position `kv_len + r`, apply the
    layer. All local layers' KV lengths start/end equal. Output for a layer: after the final
    layer, `hidden[r][i]` for non-final stage (`hidden rows × 8`, `F32Le`); final stage
    (`layer_hi == 8`) computes `logits[r][t] = fold i=0..8 proj[t][i] * hidden[r][i]` for
    `t=0..16` (`rows × 16`, `F32Le`).
  - Session semantics `ReferenceShardEngine`:
    - Session key `(request_id, chunk)` in `Arc<Mutex<BTreeMap<...>>>`; `open_shard` prunes
      entries with `last_used.elapsed() > REFERENCE_SESSION_TTL`, then rejects with
      `SessionLimit` if `len >= REFERENCE_MAX_SESSIONS`; rejects `SessionExists`, model
      id/digest mismatch (`ModelNotOffered`), `layer_lo >= layer_hi || layer_hi > 8`
      (`InvalidLayerRange { layer_lo, layer_hi, layers: 8 }`), `context_tokens == 0`
      (`InvalidContextTokens`); validates `request_id`; stores model, range, context hint,
      per-layer KV `Vec<[f32; 8]>` keys and values (one pair per token), `last_used`.
    - `forward_shard`: require session (`SessionNotFound`); `layer_lo == 0` accepts
      `Prompt`/`Tokens` only, `layer_lo > 0` accepts `Hidden` only, else `InvalidInput`;
      Prompt tokenizes (propagates `EngineError` as `InvalidInput(err.to_string())`), Tokens
      validates each id `< 16` (`InvalidInput("invalid reference token")`) and bounds;
      Hidden decodes via `to_f32` (map error to `InvalidInput`) and requires cols == 8;
      rows/new tokens must leave `kv_len + rows <= 4096` (`SequenceTooLong { max: 4096, got
      }`); computes into temporary worked KV, commits KV + `last_used` only on success;
      non-final stage returns `hidden: Some`, `logits: None`; final stage returns `logits:
      Some`, `hidden: None`; `prompt_tokens = Some(n)` only for Prompt input, `None`
      otherwise; `Tokens`/`Hidden` no prompt_tokens.
    - `rollback_shard`: require session; `tokens == 0` → `InvalidInput("rollback tokens must
      be at least 1")`; `tokens > kv_len` → `RollbackTooLarge`; truncates every local
      layer's key/value Vec by `tokens`; transcripts untouched (worker maintains them).
      Atomic (validate all before truncate).
    - `close_shard`: remove session if present; absent is `Ok(())` (idempotent); updates
      nothing else.
  - Whole `Engine for ReferenceShardEngine`: offers `[reference_model()]`, same engine
    digest; `generate` validates model (`ModelNotOffered`), `max_tokens` 1..=4096
    (`InvalidMaxTokens`), messages (`InvalidMessages`), prompt+max <= 4096 (`ContextTooLong`);
    runs scratch KV from prompt and greedy-decodes exactly `max_tokens` tokens; `text =
    reference_detokenize(tokens)`, `prompt_tokens = prompt_len`, `completion_tokens =
    max_tokens`. `generate_stream` emits one delta per token (word, subsequent pieces prefixed
    with one space), stops and returns `GenerationFailed("stream consumer closed")` if send
    fails; final `Generation` identical to `generate`. Whole output must equal a ring run
    over the same prompt/max_tokens for every split.
  - Tests: the F16/activation tests; tokenizer/detokenizer/argmax (ties, invalid, caps);
    golden literals pinned in tests for model digest, engine digest, tokenization of
    `"hello tensornet"`, empty transcript digest, greedy tokens and detokenized output for
    `"hello tensornet"` with `max_tokens` 4 (computed once with this exact algorithm and then
    asserted; changing math/digests requires updating spec + tests); whole-vs-split
    equivalence for every contiguous split `[4+4, 3+5, 1+7, 2+3+3, 1+1+... (8 stages)]`
    comparing final logits/hidden and greedy outputs bit-for-bit on short prompts; KV
    rollback restores exact subsequent outputs; Prompt/Tokens/Hidden role validation;
    sequence cap 4096 via a single-layer stage `[0,1)` and token batches (avoid full 8-layer
    O(n²) 4096-token attention in debug tests): 4095-token prompt + 1 token accepted, then
    one extra token rejected `SequenceTooLong`; prompt 4097 tokenization rejected;
    whole `generate` `max_tokens`/prompt+max cap validation via preflight arithmetic and
    small boundary cases; rollback 0/>kv_len/oversize; duplicate open; close idempotent;
    session cap (256) and TTL prune using a `#[cfg(test)]` engine helper that forces
    `last_used` into the past (`std::time::Instant`; assert `session_count` drops and the key
    reopens; no production test behavior); clone shares sessions;
    `ReferenceShardEngine::generate` matches ring; draft proposer oracle equals
    `reference_greedy_tokens` continuation, rejects invalid/cap/wrong-model cases.

### 3. Ring placement (`tensornet-sched`)

- Types: `RingStage { node: NodeId, layer_lo: u32, layer_hi: u32 }` (Clone, Debug,
  PartialEq, Eq), `RingPlan { stages: Vec<RingStage> }` (Clone, Debug, PartialEq, Eq),
  `Placement::{Whole(NodeId), Ring(RingPlan)}` (Clone, Debug, PartialEq, Eq).
- `SchedError` keeps `InsufficientMemory` unchanged and adds:
  - `InsufficientShardedMemory { model: String, covered_layers: u32, total_layers: u32 }`
    display `"no sharded ring can fit model {model}: covered {covered_layers} of
    {total_layers} layers"`; `covered_layers` = sum of allocated stage layers (greedy
    capacities consumed, `<= total_layers`).
  - `InvalidModel { model: String }` display `"model {model} has zero layers"`.
  - `InvalidShard { model: String, shard_layers: u32, total_layers: u32 }` display
    `"shard of {shard_layers} layers exceeds model {model} total {total_layers} layers"`.
  - `MemoryOverflow { model: String }` display `"required memory overflow for model
    {model}"`.
- `shard_required_memory_mb(model: &ModelProfile, context_tokens: u32, shard_layers: u32) ->
  Result<u64, SchedError>`:
  - `model.layers == 0` → `InvalidModel`; `shard_layers == 0` → `Ok(0)`; `shard_layers >
    model.layers` → `InvalidShard`.
  - u128 checked math: `weight = ceil(weights_mb * shard_layers / model.layers)`,
    `kv = ceil(kv_kb_per_token * context_tokens * shard_layers / (1024 * model.layers))`;
    any checked overflow or sum `> u64::MAX` → `MemoryOverflow`. Ceil of `num/den` =
    `num.checked_add(den-1)? / den`.
- `plan_ring(model, context_tokens, candidates: &[(NodeId, DeviceProfile)], excluded:
  &BTreeSet<NodeId>) -> Result<RingPlan, SchedError>`:
  - Validate model via `shard_required_memory_mb(model, context_tokens, 1)?` (propagates
    `InvalidModel`/`MemoryOverflow`).
  - Remove entries whose node is in `excluded`; sort remaining by `(usable_memory_mb`
    descending, `NodeId` ascending); deduplicate by `NodeId` keeping the first (max usable).
  - For each candidate compute `max_fit` = largest `k in 0..=model.layers` with
    `shard_required_memory_mb(model, context_tokens, k)? <= device.usable_memory_mb()` using
    binary search (monotone); eligible if `max_fit >= 1`.
  - Sort eligible by `(usable_memory_mb desc, NodeId asc)`; allocate contiguous layers
    greedily: `take = min(remaining, max_fit)`, stage `{node, layer_lo: next_lo, layer_hi:
    next_lo+take}`, advance. Stop when remaining 0. If remaining > 0 return
    `InsufficientShardedMemory { model: model.id.clone(), covered_layers:
    model.layers - remaining, total_layers: model.layers }`.
  - Direct `plan_ring` can return a 1-stage ring when a candidate has `max_fit ==
    model.layers`; this is allowed for the pure helper, while `choose_placement*` always
    prefers `Placement::Whole` whenever any non-excluded candidate fits whole. Every stage
    has `hi > lo`, ranges are contiguous `0..model.layers`, nodes distinct.
- `choose_placement_excluding(model, context_tokens, candidates, excluded) ->
  Result<Placement, SchedError>`: build filtered slice excluding `excluded`; whole ranking
  non-empty → `Placement::Whole(first)`; else `Placement::Ring(plan_ring(model,
  context_tokens, candidates, excluded)?)`. `choose_placement(...)` delegates with empty
  exclusion. Existing `choose_whole_model`/`rank_whole_model_candidates`/`model_fits` stay
  unchanged (including existing error results).
- Tests: fit-first picks whole even when ring possible; exclusion picks next whole or ring;
  heterogeneous allocation exact contiguous cover/order (e.g. usable capacities matching
  3+3+2 layers, ties by NodeId); duplicate candidates dedup; excluded hot-spare replanning;
  insufficient sharded error fields; invalid zero-layer model; overflow fields; direct
  `plan_ring` 1-stage cover allowed; every stage's required memory <= device usable; no
  whole fit yields >=2 stages when enough layers; existing scheduler tests unchanged.

### 4. Shard wire protocol and loopback transport (`tensornet-net`)
- `pub mod shard`:
  - Constants: `SHARD_PROTOCOL_VERSION: u16 = 1`; `MAX_SHARD_FRAME_BYTES: usize = 5 * 1024 *
    1024` (fits max F32 activation 4 MiB + postcard envelope, max prompt messages ~1 MiB,
    max output 2 MiB while limiting pre-admission declared-length allocation);
    `MAX_SHARD_FORWARD_TOKENS`/`MAX_SHARD_ROLLBACK_TOKENS` re-exported from core (`128`);
    `MAX_SHARD_OUTPUT_BYTES: usize = MAX_OUTPUT_BYTES` (2 MiB). Use existing
    `MAX_REQUEST_TOKENS`/`MAX_CONTEXT_TOKENS` for request bounds.
  - Reuse core `ShardForwardInput`/`ShardForwardOutput`.
  - Messages (Serialize, Deserialize, Clone, Debug, PartialEq, Eq):
    - `ShardOpen { request_id: RequestId, chunk: u32, model: String, layer_lo: u32, layer_hi:
      u32, context_tokens: u32 }`
    - `ShardForward { request_id, chunk: u32, input: ShardForwardInput }`
    - `ShardRollback { request_id, chunk: u32, tokens: u32 }`
    - `ShardFinalize { request_id, chunk: u32, accepted_tokens: u32, output_text:
      Option<String> }`
    - `ShardClose { request_id, chunk: u32 }`
    - `ShardRequest::{Open(ShardOpen), Forward(ShardForward), Rollback(ShardRollback),
      Finalize(ShardFinalize), Close(ShardClose)}` with `request_id(&self) -> &RequestId`
      and `validate(&self) -> Result<(), WireError>`.
    - `ShardResponse::{Opened, Forward(ShardForwardOutput), RolledBack,
      Finalized(SignedReceipt), Closed}`.
    - `ShardReply::{Ok(ShardResponse), Error(RemoteError)}` with `validate(&self) ->
      Result<(), WireError>`.
  - Validation (both directions at frame encode and decode):
    - request_id valid; model id valid; Open `layer_lo < layer_hi`, `context_tokens in
      1..=MAX_CONTEXT_TOKENS`; Forward input `validate_wire` (Prompt messages; Tokens ids
      `1..=MAX_SHARD_FORWARD_TOKENS`; Hidden tensor valid); Rollback `tokens in
      1..=MAX_SHARD_ROLLBACK_TOKENS`; Finalize `accepted_tokens in 1..=MAX_REQUEST_TOKENS`,
      `output_text` when `Some` `len <= MAX_SHARD_OUTPUT_BYTES`; Close no extra; reply Error
      `RemoteError::validate`; reply Forward output `validate_wire` and if `prompt_tokens`
      Some require `1..=MAX_REQUEST_TOKENS`; reply Finalized receipt: request_id validates,
      `schema == RECEIPT_SCHEMA_V1`, `layer_lo < layer_hi`, `accepted_tokens in
      1..=MAX_REQUEST_TOKENS`; unknown role/output-vs-request checks are enforced by
      worker/coordinator (wire response lacks request context).
  - Frame codec helpers generic over `AsyncWrite + Unpin`/`AsyncRead + Unpin`:
    - Format `[u32 BE len][u16 BE version=1][postcard(message)]`; `len` counts version+body
      and must be `2..=MAX_SHARD_FRAME_BYTES` checked before allocation; writer validates
      message before encoding, rejects encoded length > max-2 (`FrameTooLarge`).
    - `write_shard_request`, `read_shard_request`, `write_shard_reply`, `read_shard_reply`
      return/use `WireError`; read returns `Ok(None)` on clean EOF before any length-prefix
      byte, rejects empty/too-large/truncated/partial-header/unsupported-version/trailing
      bytes (`codec::decode` rejects trailing) as `EmptyFrame`/`FrameTooLarge`/
      `TruncatedHeader`/`UnexpectedEof`/`UnsupportedVersion`/`Decode`/`InvalidFrame`.
    - Tests: round-trip every request/response/reply variant including max-size F32 tensor
      and max output text within frame cap; hostile zero/oversize length (no allocation
      blowup), bad version, truncated body, partial header, trailing bytes, clean EOF,
      invalid fields (token bounds, zero accepted tokens, bad tensor, bad Output shape, bad
      RemoteError, invalid receipt fields), wrong frame type.
- Trait extensions (default methods keep existing mocks/tests compiling):
  - `NodeService::shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError>`
    default `Err(NetError::Handler("shard RPC is not supported".to_owned()))`.
  - `NodeService::shard_from(&self, caller: NodeId, request: ShardRequest) ->
    Result<ShardResponse, NetError>` default calls `self.shard(request)` (services that
    ignore ownership keep working; Worker overrides both to pass caller).
  - `NodeTransport::shard(&self, node: NodeId, request: ShardRequest) ->
    Result<ShardResponse, NetError>` default `Err(NetError::Transport("shard RPC is not
    supported".to_owned()))`.
- `LocalNetwork::shard(node, request)`: same registered-node lookup + revocation rejection
  as `infer`; request validated + round-tripped through shard frame encode/decode (which
  enforces invariants); calls `service.shard(request)` (caller None = trusted local);
  success → reply validated/encoded/decoded roundtrip; `NetError::Handler` → RemoteError
  HandlerFailed, other NetError → Internal, message sanitized/truncated via
  `RemoteError::new(Some(request_id), ...)`; returns `ShardReply::Ok` response or
  `NetError::Remote(remote_error)`; a service response that fails
  `ShardReply::validate`/frame codec returns `NetError::Wire(WireError::InvalidFrame/...)`
  (never accepts unvalidated). Implements `NodeTransport::shard` delegating
  to inherent method. Tests: every request/response roundtrip, unsupported default service
  (HandlerFailed remote "shard RPC is not supported"), Handler vs Transport/other error
  mapping, revoked/unknown node, hostile invalid frames/fields rejected, LocalNetwork
  caller None semantics.

### 5. Worker shard sessions and signed stage receipts (`tensornet-node`)

- `Worker` fields add `shard_engine: Option<Arc<dyn ShardEngine>>`, `shard_sessions:
  Mutex<BTreeMap<ShardSessionKey, Arc<ShardWorkerSession>>>`; `ShardSessionKey {
  request_id: RequestId, chunk: u32 }` (Ord). New constructor `pub fn
  with_shard_engine(identity: Arc<Identity>, engine: Arc<dyn Engine>, shard_engine:
  Arc<dyn ShardEngine>, device: DeviceProfile) -> Result<Self, NodeError>`:
  - validates `engine.engine_digest() == shard_engine.engine_digest()` else
    `NodeError::ShardConfig("shard engine digest does not match engine digest".to_owned())`;
  - validates `engine.models() == shard_engine.models()` else
    `NodeError::ShardConfig("shard engine models do not match engine models".to_owned())`;
  - `Worker::new` keeps `shard_engine: None` (no behavior change); manifest uses `engine`;
    stage receipts use `shard_engine.engine_digest()` (equal by construction).
- Constants in `tensornet-node::shard` (or root re-export): `MAX_SHARD_SESSIONS: usize =
  128`, `MAX_SHARD_SESSIONS_PER_PEER: usize = 16`, `SHARD_SESSION_TTL: Duration =
  Duration::from_secs(120)`.
- Session state machine (concurrency-safe, no TOCTOU/use-after-close):
  - `ShardWorkerSession { key: ShardSessionKey, owner: Option<NodeId>, last_used:
    Mutex<Instant>, phase: tokio::sync::Mutex<SessionPhase> }` (outer `last_used` is the
    single source for prune/expiry and is updated under the phase lock); `SessionPhase::{
    Opening, Active(ShardSessionState), Closed}`. `ShardSessionState { chunk, model:
    ModelProfile, layer_lo, layer_hi, input_transcript: Option<ShardTranscript>,
    output_transcript: ShardTranscript, input_digest: Option<Digest>, prompt_tokens:
    Option<u32>, saw_prompt: bool, saw_forward: bool, saw_output: bool }`.
  - Every `NodeService::shard`/`shard_from` call to a Worker with shard engine:
    1. validate request (wire already validated; revalidate).
    2. prune: under std map lock collect entries with outer `last_used` elapsed >
       `SHARD_SESSION_TTL` (never block on session locks); for each collected `(key, arc)`
       call `arc.phase.try_lock()`; if acquired and still expired: under map lock remove key
       only if it maps to same Arc; only when that same-Arc removal succeeded call
       `shard_engine.close_shard(key)` and set `Closed` (if the map entry changed, drop the
       guard without closing); if try_lock fails skip (in-flight operation; it refreshes
       last_used). Prune runs on every shard call (including Close/Open) and never across
       awaits while holding the std map lock.
    3. Open: reserve under map lock after checking duplicate key (`Handler("shard session
       already exists")`), global cap (`Handler("too many active shard sessions")`), and
       per-owner cap when caller Some (`Handler("too many shard sessions for peer")`);
       insert Arc with `owner = caller`, `phase = Opening`, `last_used = now`; release map
       lock; lock `phase` async mutex; call `shard_engine.open_shard(ShardOpenConfig{...})`
       (validate requested model id matches exactly one offered model profile; range engine
       validates); if engine returns `SessionExists` while the worker map only holds this
       new opening entry (orphan from a lost prune/close race), call `close_shard(key)` then
       retry `open_shard` exactly once; on Ok set `Active(state)` with zeroed
       transcripts/saw flags and refreshed outer `last_used`, return `Opened`; on Err remove
       map entry if same Arc, set `Closed`, return `NetError::Handler(err.to_string())`.
       - Per-peer cap counts map entries owned by that Some(caller); local caller None
         sessions count only against global cap.
    4. Lookup existing session for Forward/Rollback/Finalize: under map lock clone Arc (do
       not remove); lock `phase` async mutex; if `Opening` or `Closed` → `Handler("shard
       session is not active")`; if `owner != caller` → `Handler("shard session owner
       mismatch")`; unknown key → `Handler("unknown shard session")`. The owner check
       precedes any state mutation, engine call, or close (so a hijacker cannot disturb an
       active session); a Closed/removed hijacked session yields `not active`/unknown.
    5. Forward while holding phase lock: verify input role:
       - stage0 (`layer_lo == 0`): first Forward must be `Prompt` (sets input_digest =
         `messages_digest(messages)`, saw_prompt, prompt_tokens from engine output); later
         Forwards must be `Tokens` (require saw_prompt; reject Prompt again/`Hidden` with
         `Handler("invalid shard input for stage")`);
       - non-zero stage: only `Hidden` accepted (reject Prompt/Tokens with same Handler
         message); each batch must be valid tensor (invariant) and non-empty rows.
       - update outer+state `last_used` at start of an authorized Forward and after success
         (under the phase lock); call `shard_engine.forward_shard`; on engine error or
         transcript encode error or output shape/role error (below): **fail closed** remove
         map entry if same Arc, call `close_shard`, set `Closed`, return `Handler(message)`.
         Caller input-role errors leave phase/transcripts/KV unchanged (only last_used
         refreshes).
       - Output validation: output must have exactly one of hidden/logits and the role
         required by stage (`layer_hi < model.layers` ⇒ hidden Some, logits None; final ⇒
         logits Some, hidden None); tensor invariant valid; rows equal input row count
         (Prompt prompt_tokens n, Tokens ids.len(), Hidden rows); `prompt_tokens` must be
         `Some(n > 0)` for Prompt and `None` for Tokens/Hidden; violation → fail closed
         Handler("shard engine returned invalid output"). On success update transcripts:
         non-zero stage input_transcript.update_tensor(hidden input); non-final
         output_transcript.update_tensor(hidden output); set saw_forward=true, saw_output
         for non-final, prompt state; update last_used; return `ShardResponse::Forward`.
         (Rollback does not change transcripts.)
    6. Rollback: phase lock; owner; call `shard_engine.rollback_shard`; engine error → fail
       closed Handler; success update last_used, return `RolledBack`.
    7. Finalize: phase lock; owner; **always terminal** (success or validation failure):
       require `saw_prompt` for stage0 and `saw_forward` (and `saw_output` for non-final
       stage); final stage requires `output_text: Some(text)` with `text.len() <=
       MAX_SHARD_OUTPUT_BYTES`; non-final requires `output_text: None` (Some → Handler error
       `"non-final stage must not provide output_text"`); final missing text → `"final
       stage requires output_text"`; `accepted_tokens in 1..=MAX_REQUEST_TOKENS` else error.
       On any validation error: remove map entry (same Arc), call `close_shard`,
       set `Closed`, return Handler (client must Open again). On success compute:
       - `input_digest`: stage0 `input_digest` (messages digest), non-zero
         `input_transcript.finalize()`;
       - `output_digest`: final stage `digest(text.as_bytes())`; non-final
         `output_transcript.finalize()`;
       - nonce `[u8;16]` from OS random (`getrandom`), `issued_unix_ms = unix_ms_now()`
         mapped Handler on failure;
       - sign `ReceiptBody { schema: RECEIPT_SCHEMA_V1, request_id, chunk, layer_lo,
         layer_hi, model_digest: model.digest, engine_digest:
         shard_engine.engine_digest(), input_digest, output_digest, accepted_tokens,
         nonce, issued_unix_ms }` with worker identity.
       Always on terminal path (before returning): call `close_shard`; if it errors return
       Handler fail-closed (after removing map entry and setting `Closed`), otherwise
       remove map entry if same Arc, set `Closed`, return `Finalized(receipt)`. Repeated
       Finalize sees unknown session → Handler. Close after Finalize returns Closed.
       (Engine session closed even on signing/RNG/clock failure before returning error.)
    8. Close: if map has key: owner mismatch → Handler and leave; otherwise remove Arc,
       lock phase (waiting for an in-flight Open if phase is Opening), if not Closed call
       `shard_engine.close_shard` unconditionally, set Closed, return `Closed`. If key absent: call `shard_engine.close_shard(key)` unconditionally
       (idempotent engine cleanup of partial-finalize/engine-only leftovers), return
       `Closed` regardless of caller. If no shard engine configured, any shard call
       returns `Handler("shard RPC is not supported")`; `shard_from` passes `Some(caller)`,
       `shard` passes `None`.
- Tests (node): happy path Open/Prompt/Tokens/Forward/Rollback/Finalize/Close with receipt
  field assertions and transcripts matching stage output/input digests; wrong stage input
  rejected (stage0 Hidden, second Prompt, stage1 Prompt/Tokens); duplicate open; owner
  hijack rejected for Forward/Rollback/Finalize/Close without damaging owner session;
  per-peer cap 16 and global cap 128; TTL prune closes engine session (session_count) and
  allows reopen same key; close idempotent + unconditional engine close cleans orphan;
  finalize requires output_text for final and rejects Some for non-final; failed finalize
  closes session (repeat Finalize/Forward/Open behavior); engine forward/rollback error
  fail-closed; concurrent Open same key one wins, concurrent Forward serialized, Close
  during Forward waits then closes, repeated Open→Finalize→Open same key with engine
  session_count 0; unsupported worker/default service; constructor mismatch digest/models.

### 6. Coordinator: fit-first placement, ring execution, speculative K+1, rollback, multi-stage verification/settlement, streaming, hot spare (`tensornet-node`, `tensornet-ledger`, `tensornet-trust`)

#### Ledger batch settlement (`tensornet-ledger`)
- `Ledger::settle_work_batch(&mut self, payer: NodeId, payments: &[(NodeId, u64)]) ->
  Result<(), LedgerError>` atomic:
  - empty slice → `Ok(())`, no journal/account changes.
  - iterate payments in order: amount 0 → `ZeroAmount`; worker == payer → `SelfSettlement`.
  - aggregate duplicate workers in first-seen order with checked_add → `Overflow`;
    total checked_add → `Overflow`; if payer available < total → `InsufficientCredits {
    available, needed: total }`; precompute `new_spent = spent.checked_add(total)?`
    (`Overflow`) and every unique worker `new_earned = earned.checked_add(aggregated)?`
    (`Overflow`).
  - only after all checks apply: set payer.spent, each worker.earned; append journal **one**
    `Spend { node: payer, amount: total }` then for each unique worker in first-seen order
    one `Earn { node: worker, amount: aggregated }`. Any error leaves accounts/journal
    byte-identical.
- Tests: success multiple/duplicate workers + exact journal sequence; empty no-op; zero;
  self; insufficient; aggregate overflow/total overflow; pre-existing earn overflow (for a
  worker account near `u64::MAX`; payer new_spent checked_add remains defense);
  atomic failure no mutation; existing `settle_work` tests unchanged.

#### Audit chain (`tensornet-trust`)
- `AuditSelector::is_selected_chain(&self, seed: &[u8; 32], receipts: &[SignedReceipt]) ->
  Result<bool, TrustError>`:
  - empty receipts → `Err(TrustError::EmptyChain)` first;
  - rate 0 → false; rate 10000 → true;
  - otherwise `encoded = codec::encode(receipts)?` (postcard slice), BLAKE3 hasher updates
    **raw** `AUDIT_CHAIN_DOMAIN = b"tensornet.audit-chain.v1"`, `seed`, `encoded`; first 8
    digest bytes big-endian as u64; threshold `rate_bps * 2^64 / 10000`; `u128(value) <
    threshold`. Same math/domains style as `is_selected`, which is unchanged.
  - Note seed remains deterministic demo `audit_seed_for(request_id)` (not a public beacon) —
    docs must not overclaim fairness.
- Tests: deterministic true/false, 0/10000, empty error, single vs chain domain separation,
  threshold boundary behavior via search/fixed cases, tamper sensitivity (exists rate in
  1..=9999 where modified receipt flips selection), order sensitivity.

#### Placement, outcome and speculation config (`tensornet-node`)
- `StageOutcome { node: NodeId, layer_lo: u32, layer_hi: u32, cost: u64, receipt:
  SignedReceipt }` (Clone, Debug). `ChatOutcome` adds `pub stages: Vec<StageOutcome>`;
  whole path sets one stage `{node, 0..model.layers, cost, receipt clone}` and keeps all
  existing fields unchanged; ring path sets `stages` in layer order, `node` = final stage
  node, `receipt` = final stage receipt, `cost` = checked sum of stage costs, `output`,
  `prompt_tokens`, `completion_tokens`, `audit_selected`. (Public struct field addition is
  a Rust API break for downstream literal constructors; workspace constructs only in node;
  documented in compatibility notes.)
- `PreparedChat` private placement enum renamed `PreparedPlacement::{Whole { ranking:
  Vec<NodeId> }, Ring { candidates: Vec<(NodeId, DeviceProfile)>, context_tokens: u32 }}`
  (distinct from public `tensornet_sched::Placement`, which remains scheduler API/tests;
  coordinator uses `rank_whole_model_candidates` + `plan_ring` directly). PreparedChat
  stores `infer_context_tokens: u32` used by `infer_request()`:
  - validate messages/model/max_tokens as today; find model/candidates/manifests as today;
    pre-auth `max_cost = model.layers * max_tokens` checked and credits check unchanged.
  - Reference branch (`model.id == REFERENCE_MODEL_ID && model.digest ==
    reference_model().digest`):
    - require `request.context_tokens in 1..=MAX_CONTEXT_TOKENS` else `InvalidRequest(
      format!("context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {}",
      request.context_tokens))`.
    - preflight `prompt_tokens = reference_tokenize(messages)` (map any error to
      `NodeError::InvalidRequest(err.to_string())`); `needed_u64 = u64::from(prompt_tokens)
      + u64::from(max_tokens)` (no overflow); if `needed_u64 > 4096` → `InvalidRequest(
      format!("reference shard sequence length {needed_u64} exceeds maximum {}",
      REFERENCE_MAX_SEQUENCE))`; `needed = needed_u64 as u32`; `planning_context =
      max(request.context_tokens, needed).min(REFERENCE_MAX_SEQUENCE)` (clamped to the
      engine KV cap; ≤ 4096). Use `planning_context` for whole ranking and as
      `infer_context_tokens`; whole fit → `Whole { ranking }` (whole reference engine
      semantics, `InferRequest.context_tokens = planning_context`); else `Ring {
      candidates, context_tokens: planning_context }` via `plan_ring(model,
      planning_context, &candidates, &empty_excluded)` (error → `NoPlacement`).
  - Non-reference branch: whole ranking with `request.context_tokens`; if non-empty →
    `Whole { ranking }`, `infer_context_tokens = request.context_tokens`; else preserve
    existing `choose_whole_model(&model, request.context_tokens, &candidates)?` error
    (InsufficientMemory) — ring unsupported (M5-B extension point: generic tokenizer
    contract on ShardEngine not yet defined; coordinator ring is reference-only using
    public reference constants).
- `Coordinator` adds `speculation_k: u32` (default 0), `draft: Option<Arc<dyn
  DraftProposer>>`. `pub fn with_speculation(mut self, k: u32, draft: Arc<dyn
  DraftProposer>) -> Result<Self, NodeError>`: reject `k == 0 || k > MAX_SPECULATION_TOKENS
  (16)` with `NodeError::InvalidRequest(format!("speculation k must be 1..={}, got {k}",
  MAX_SPECULATION_TOKENS))`; set fields. New `NodeError::Draft(String)` display `"draft
  proposer failed: {0}"` and `NodeError::ShardConfig(String)` display `"invalid shard
  configuration: {0}"`; gateway maps both to HTTP 500 `internal_error`, CLI wildcard keeps
  fallback help.
- Ring execution per attempt (used by both `chat_prepared` with `deltas: None` and
  `chat_prepared_stream` with `deltas: Some`):
  - Attempt state: `plan: RingPlan` from `plan_ring(&model, ring_context, &candidates,
    &excluded)`; `request_id = prepared.request_id`; `prompt_tokens_user` from preflight;
    `contacted: Vec<(NodeId,u32)>`; `emitted: Vec<u32>`; `pending: u32`; `prev_text_len:
    usize`; `emitted_any: bool`; `output_text: String`.
  - Helper `call(node, request)` sends `transport.shard(node, request)`, matched:
    `Ok(ShardResponse::expected)` else `Stage` error; `Err(NetError::Transport|Remote|
    UnknownNode|Wire|Decode|Encode|...)` → `Stage { node, message }` (retryable); when
    streaming (`deltas Some`), every shard await (and draft await) is raced with
    `deltas.closed()` biased closed → fatal consumer-disconnected (not Stage); all shard
    calls run sequentially in layer order (no overlap).
  - Open every stage `ShardOpen{request_id, chunk: stage_idx, model: model.id.clone(),
    layer_lo, layer_hi, context_tokens: ring_context}` expect `Opened`; wrong reply variant
    → Stage error for that stage; add stage to contacted before Open call.
  - Prompt chain: stage0 `Forward(Prompt{messages})`; for i>0 `Forward(Hidden(prev))`. Each
    stage response validated by its role:
    - expected `ShardResponse::Forward(out)`; non-final stage: `hidden Some, logits None,
      prompt_tokens` must be `Some(prompt_tokens_user)` only for stage0 and `None` for other
      stages; hidden rows == input rows, cols == REFERENCE_HIDDEN; final stage: logits Some,
      hidden None, `prompt_tokens Some(prompt_tokens_user)` only if stage0 (single-stage
      ring) else None; logits rows == input rows (stage0 rows == prompt_tokens_user; later
      rows == prior hidden rows), cols == REFERENCE_VOCAB. Any mismatch/error → Stage error
      attributed to the producing stage (`stages[i].node`). Decode final logits via
      `to_f32` and argmax last row with `reference_argmax` (invalid → Stage error final
      node), token0 must be valid; `emitted = [token0]`, `pending = token0`.
    - After token0: `text = reference_detokenize(&emitted)` (any `EngineError` maps to
      fatal `NodeError::ReceiptMismatch("invalid reference output token")`); if
      `text.len() > MAX_OUTPUT_BYTES` → fatal
      `ReceiptMismatch("output exceeds maximum size")`; if streaming emit suffix
      `text[prev_text_len..]` (char boundary guaranteed by word-append detokenization),
      `deltas.send(delta).await` Err → fatal consumer_disconnected; on success
      `emitted_any = true`, `prev_text_len = text.len()`. (First token delta is sent here
      before any speculative round, including when max_tokens == 1.)
  - Speculative loop while `emitted.len() < max_tokens`:
    - `remaining = max_tokens - emitted.len()`; `k_round = if k > 0 { min(k, remaining - 1)
      } else { 0 }`.
    - If `k_round > 0`: call `draft.propose(&model, &messages, &emitted, k_round as usize)`
      (raced with deltas.closed if streaming); `Err(msg)` → fatal `NodeError::Draft(msg)`;
      returned tokens must have len == k_round and every token `reference_token_valid` else
      fatal `NodeError::Draft("draft proposer returned invalid tokens".to_owned())`.
      `drafts = tokens`, `draft_count = k_round`; else `draft_count = 0`.
    - Input ids = `[pending] + drafts` (length `1 + draft_count`; when draft_count 0 just
      `[pending]`). Forward stage0 `Tokens{ids}` then chain `Hidden` with same validation as
      prompt (rows equal `input ids .len()` at every stage; stage0 prompt_tokens None;
      non-final hidden; final logits cols 16). Final logits decoded; verify:
      - `new_tokens`, `rollback = 0`; for `j in 0..draft_count`: `target =
        reference_argmax(row j)`; if `target == drafts[j]` push target; else push
        replacement target, `rollback = draft_count - j`, `pending = target`, mismatch at j,
        break. If all `draft_count` matched (including draft_count == 0 path below): bonus =
        `reference_argmax(row draft_count)`; if draft_count == 0 push bonus (row 0); else
        push bonus after matched drafts; `pending = bonus`; rollback remains 0.
      - Ensure `new_tokens.len() + emitted.len() <= max_tokens` via checked_add (guaranteed
        by k_round; if violated return fatal `ReceiptMismatch("completion tokens exceed
        max_tokens")`). If rollback > 0: sequentially send
        `Rollback{request_id, chunk: stage_idx, tokens: rollback}` to every stage in order,
        expect `RolledBack`; wrong reply/error → Stage error attributed to that stage
        (producer); note KV invariant: before round KV contains all emitted except pending;
        input `[pending]+drafts` adds 1+K KV entries; on mismatch at j accepted
        `drafts[0..j]` + replacement, rejected K-j tail entries rolled back; on full accept
        all K+1 inputs stay and pending bonus is not yet in KV. `emitted.extend(new_tokens)`;
        current text `reference_detokenize(&emitted)`; check size; streaming send suffix from
        prev_text_len and update `emitted_any`/prev_text_len (same rules as token0).
  - Finalize: `output_text = reference_detokenize(&emitted)`; for each stage in order call
    `Finalize{request_id, chunk: idx, accepted_tokens: emitted.len() as u32, output_text:
    if final stage { Some(output_text.clone()) } else { None }}`; expect
    `ShardResponse::Finalized(receipt)`; wrong variant/remote/transport error → Stage error
    for that stage node (non-stream retryable; streaming emitted_any true → no retry).
    Collect receipts.
  - Strict verification (any failure fatal, no settlement; exact checks):
    all receipts' body request id == prepared request_id (`Trust` via `verify_chain`);
    `verify_chain(&request_id, &receipts, Some(model.layers))?` (Trust); signers equal
    corresponding stage nodes else `ReceiptMismatch("receipt signer is not the ring stage
    node")`; each receipt body layer_lo/hi equal plan stage ranges and chunk == index
    (covered by verify_chain + stage equality check; mismatch → `ReceiptMismatch("receipt
    layer range does not match ring plan")`); body.model_digest == model.digest else
    `ReceiptMismatch("model digest mismatch")`; body.engine_digest ==
    manifests[stage.node].engine_digest else `ReceiptMismatch("engine digest mismatch")`;
    first body.input_digest == messages_digest(messages) else `ReceiptMismatch("input
    digest mismatch")`; body.accepted_tokens == emitted.len() as u32 for all stages else
    `ReceiptMismatch("accepted token count mismatch")`; last body.output_digest ==
    digest(output_text bytes) else `ReceiptMismatch("output digest mismatch")`;
    emitted.len() <= max_tokens checked earlier and again
    `ReceiptMismatch("completion tokens exceed max_tokens")`.
  - Settlement: stage payment `cost_i = emitted.len() as u64 * u64::from(hi - lo)` checked;
    `payments` in stage order; `emitted.len() >= 1` so payments non-empty/positive; lock
    ledger and call `settle_work_batch(client, &payments)` once; `LedgerError` →
    `NodeError::Ledger`. Sum `cost` checked. (Sum equals `emitted.len() * model.layers`,
    within pre-authorized `max_tokens * model.layers`.)
  - Audit: `seed = audit_seed_for(&request_id)`; if receipts.len() > 1
    `audit.is_selected_chain(&seed, &receipts)?` else
    `audit.is_selected(&seed, &receipts[0])?`; error `NodeError::Trust`.
  - Outcome with `stages` each `{ node, layer_lo, layer_hi, cost: cost_i, receipt }`,
    `node = last.node`, `receipt = last.receipt`, `cost = sum`, `output = output_text`,
    `prompt_tokens = prompt_tokens_user`, `completion_tokens = emitted.len() as u32`,
    `audit_selected`.
- Error handling/hot spare/cleanup:
  - Internal per-attempt result `Stage { node: NodeId, message: String }` (producer
    attributable, retryable) vs `Fatal(NodeError)` (verification mismatch, draft error,
    output size, consumer disconnect). Table:
    - Stage/retryable: transport errors (incl. timeout, remote errors, unsupported shard),
      unexpected response variant, wrong chunk/role/tensor shape/rows/cols/bad argmax, Open/
      Forward/Rollback/Finalize RPC Handler errors, close failure during hot-spare cleanup.
    - Fatal: wire-valid receipt chain/signature/link/ranges/model/engine/input/output/
      token-count checks, draft invalid/error, output size overflow, consumer disconnected,
      cost/ledger/trust errors. No retry/settlement. Note: a tampered receipt that violates
      wire/receipt structural validation (wrong schema, `accepted_tokens == 0`, empty/invalid
      layer range, invalid request id) is rejected by `ShardReply::validate` before
      coordinator verification (LocalNetwork → `NetError::Wire`; iroh server replaces with
      `Internal` remote error), so it is a retryable Stage error; wire-valid tampers (wrong
      signer, non-plan but valid layer range, wrong digest/token count/chain link) reach
      verification and are fatal.
  - Coordinator call timeout constants: every shard RPC await (and draft await when
    non-streaming) is wrapped in `RING_CALL_TIMEOUT = 150 s`; elapsed → Stage error for that
    stage ("shard RPC timed out after ..."), while streaming additionally races
    `deltas.closed()` biased. Cleanup Close calls use `RING_CLEANUP_TIMEOUT = 2 s` each.
  - Cleanup helper `close_contacted(contacted, request_id)`: sequentially send
    `ShardRequest::Close{request_id, chunk}` to each contacted stage; await reply bounded by
    `RING_CLEANUP_TIMEOUT`; returns list of nodes whose Close failed, timed out, or returned
    a non-`Closed` reply. Normal error paths call it best-effort before returning (ignore
    for cleanup, except hot-spare uses failures to exclude).
  - Hot-spare (non-streaming or streaming before any delta was sent): coordinator ring loop
    `excluded = BTreeSet::new()`, `attempts = 0`, `last_error = None`; while attempts <
    max_attempts (3): plan with current excluded; if plan fails → return `NoHealthyNode {
    attempts, last: format!("{}; replan failed: {plan_err}", last_error.unwrap_or_default())
    }` (if no last error just plan_err.to_string()); increment attempts; execute attempt.
    - `Fatal(err)` → cleanup and return err.
    - `Stage { node, message }` with streaming `emitted_any == true` → cleanup and return
      `NoHealthyNode { attempts, last: message }` (no retry after delta; no settlement).
    - `Stage { node, message }` with `emitted_any == false` → cleanup old stages
      (`close_contacted`); exclude `node` plus every contacted node whose Close failed or
      was not `Closed`; set `last_error = Some(message)`; continue loop (fresh plan, fresh
      Open, prompt re-prefill from scratch; failed node never settled). Old sessions are
      confirmed closed (or their node excluded) before replanning so reusing request_id/chunk
      cannot hit a duplicate Open.
    - Attempts exhausted → cleanup and `NoHealthyNode { attempts, last:
      last_error.unwrap_or_else(|| "no candidate nodes".to_owned()) }`.
    - Non-stream `emitted_any` remains false so any Stage error before receipt
      verification may retry (fresh attempt discards prior output); streaming `emitted_any`
      becomes true on first successful delta send (token0 emitted before loop per above).
  - Drop cancellation: an RAII guard armed for an attempt holds `(transport, request_id,
    contacted)`; on normal completion/return paths it is disarmed after explicit cleanup or
    successful Finalize. If the coordinator future is dropped (task abort/cancel), `Drop`
    obtains `tokio::runtime::Handle::try_current()`; on Ok it spawns a best-effort task
    sending Close for every contacted stage with `RING_CLEANUP_TIMEOUT` each and ignores
    errors; if no runtime is available or spawn fails it does nothing (worker/engine TTL
    + unconditional Close remain backstop). Cleanup on consumer disconnect during streaming
    is explicit (awaited Close) before returning consumer_disconnected; no settlement.
- Coordinator tests (node):
  - Whole path unchanged fit-first (existing tests); ring only when no whole fit; non-
    reference model no whole fit still InsufficientMemory; reference prompt preflight
    cap/boundaries (4095+1 ok, 4096+1 rejected, prompt >4096 rejected, request
    context_tokens 0 or >MAX_CONTEXT_TOKENS rejected, planning context clamped to 4096).
  - End-to-end ring non-stream over LocalNetwork with 2 and 3 ReferenceShardEngine workers
    (devices that cannot fit whole): output equals whole `ReferenceShardEngine::generate`;
    stages in layer order/contiguous/cover; costs = tokens*stage_layers sum; verify_chain
    passes; ledger payer spent total and each stage earned its cost; audit chain selection
    matches direct `is_selected_chain` at rates 0/10000/mid; outcome node/receipt = final
    stage.
  - Heterogeneous capacities e.g. 6+2 or 3 nodes exact stages; insufficient ring →
    NoPlacement(InsufficientShardedMemory); LocalNetwork 3-node ring success.
  - Speculation with counting wrapper service/transport: oracle draft all-accept (round
    emits K+1 tokens, 0 rollbacks, exact forward counts computed from the loop: prompt 1
    forward chain + one `Tokens` chain per speculative round, final round uses
    `k_round = remaining - 1`; assert output equals whole, no mismatch, K cap on
    remaining-1); always-wrong draft (every round
    rollback K-j, replacement target, output equals whole, total rollback tokens exact);
    mixed draft matches j then mismatches (partial acceptance, rollback draft_count-j,
    pending invariant); max_tokens boundaries (1, 2 with k16, remaining=1, k>remaining-1);
    invalid draft length/token and proposer Err → NodeError::Draft fatal/no settlement;
    streaming emits incremental deltas including token0 and max_tokens=1 (concat equals
    output, first delta contains first word), settles only after Finalize/chain verify;
    consumer closed before first delta cancels pending RPC and no settlement; consumer drop
    mid-ring → consumer_disconnected, no settlement; future abort/drop triggers Close
    cleanup (pending service observes Close; session_count 0); non-stream hot spare first-
    plan node fails at Open/Prompt/mid-round/Finalize → retry with spare succeeds, failed
    node unpaid, old sessions closed; streaming hot spare only before token0 delta (Open/
    Prompt failure) retries, while streaming mid-round failure already has `emitted_any` →
    NoHealthyNode no retry; partial-finalize retry (stage 0 finalized then later stage fails
    → stage 0 Close Closed/reopen works on spare ring); close failure/timeout excludes node
    and pending Close times out in 2 s; wire-valid tampered Finalize receipt cases (wrong
    signer/non-plan but valid layer range/digest/token count/chain link) →
    Trust/ReceiptMismatch no settlement; wire-invalid receipt tamper → Stage retryable
    error (LocalNetwork Wire); malformed producer output attribution (wrong shape/rows/
    cols/role) excludes producing node not innocent downstream; concurrent ring requests on
    shared workers/coordinator same ledger sequentialized settle correctly; ledger batch
    unit tests; transcript link mismatch via custom service modifying hidden fails
    deterministically with `Trust::LinkBroken` (fatal, no settlement).

### 7. Public iroh shard transport, gateway metadata and docs (`tensornet-iroh`, `tensornet-gateway`)

- ALPN/endpoint:
  - Add `pub const ALPN_SHARD_MUX: &[u8] = b"tensornet.shard.v1.mux"`; add only to
    `PUBLIC_ALPNS` (now 8 public ALPNs: 4 mux + 4 legacy); `MESH_ALPNS` unchanged (6).
    Public server router adds handler for `ALPN_SHARD_MUX` with `MuxProtocol::Shard`
    (`ShardHandler`); private mesh router does not accept it (mesh rejects shard ALPN).
    Existing ALPN/router tests updated counts; mesh isolation test explicitly includes
    `ALPN_SHARD_MUX` in rejected list.
  - Server `handle_mux_shard`:
    1. Read one `ShardRequest` via `read_shard_request` under `io_timeout`; malformed/
       truncated/EOF/oversize → existing `mux_stream_read_failed` (increments malformed,
       resets stream via `abort_mux_stream`, connection survives; 8 consecutive malformed
       streams closes connection with protocol error); success resets malformed counter.
    2. Service denial check (`service_denial_message` own-revocation) → reply Error
       HandlerFailed denial; then admission via existing `begin_inference(client_ip,
       remote_node)` (shared global/per-peer/per-IP in-flight limiter, inference token
       buckets, abort budget; shard RPCs are inference-class work). Admission failure →
       `ShardReply::Error(RemoteError::new(Some(request_id), Overloaded, message))` written
       via guarded helper; no service call. On admission success create
       `InferenceAccounting` + `SendResetGuard` + permit.
    3. Run `service.shard_from(remote_node, request)` cancellably: select biased
       `connection.closed()`, `send.stopped()`, or `timeout(request_timeout, service)`:
       ClientClosed → reset send/stop recv, settle_client_aborted, return (no reply);
       TimedOut → mark_timeout, reply `ShardReply::Error(RemoteError::new(Some(request_id),
       GenerationFailed, "shard request timed out"))`; Service Ok(resp) →
       `ShardReply::Ok(resp)`; Err(Handler(msg)) → Error HandlerFailed; other Err → Error
       Internal sanitized; validate reply with `ShardReply::validate` before writing; if
       invalid replace with Error Internal "shard response validation failed".
    4. Write reply with `write_mux_shard_guarded`: select send.stopped vs timeout(io_timeout,
       write_shard_reply + finish); RAII SendResetGuard resets send half on failure/timeout/
       task abort; never close whole connection for a stream failure; outcome Written →
       settle_response, Stopped → settle_client_aborted, Failed → settle_write_failed; drop
       permit. Uses existing shared inference metrics (`inference_active/started/responses/
       rate_limited/abort_budget_rejected/overloaded/aborted_by_client/timed_out/
       write_failed`) and `streams_accepted_total/streams_active`; no new
       `ServerMetricsSnapshot` fields. `io_timeout`/`request_timeout`/stream caps/idle
       timeout/metrics unchanged otherwise. Shared default inference rate (IP burst 32 @
       0.25s, key burst 16 @ 0.5s) and abort budget apply to every shard RPC; docs explain
       ring workloads need tuning `inference_rate`/`abort_budget`/`max_in_flight_*` for
       multi-stage/multi-round rings.
- Client `IrohClient::shard`:
  - If `self.mesh.is_some()` → `NetError::Transport("shard RPC is unavailable in mesh
    mode".to_owned())` before any dial.
  - Public mode: if directory cache marks node revoked → `Transport("node identity is
    revoked")` (same as infer); validate request locally (`WireError` → NetError::Wire);
    resolve peer addr from add_peer map fallback `EndpointAddr::new(endpoint_id_of(node)?)`;
    acquire pool lease `pool.acquire(node, &addr, ALPN_SHARD_MUX)`: `Err(IrohError::Connect(
    e))` → `NetError::Transport` mapped, **no legacy fallback**, other error mapped
    (`map_iroh_to_net`); on lease, wrap whole open/write/finish/read in
    `tokio::time::timeout(self.config.infer_timeout, ...)`; use existing
    `open_mux_stream(lease,node,&addr,ALPN_SHARD_MUX,"open shard stream failed")` (reuses
    pooled connection, retries open_bi once on a stale reused lease); `ClientStreamGuard`
    resets/stop on error/timeout/drop; write_shard_request via guard.send_mut + finish; read
    one ShardReply; clean EOF (`Ok(None)`) → Transport("shard reply stream closed
    unexpectedly"); frame/codec errors map via existing `map_wire_io_to_net` (`Wire`/
    `UnexpectedEof` etc → `NetError::Wire`, I/O → Transport); unexpected response variants
    are returned to the coordinator which classifies them as Stage errors;
    `Ok(ShardReply::Ok(resp))` → Ok(resp); `Ok(ShardReply::Error(remote))` →
    `NetError::Remote(remote)`; timeout message
    `"shard request timed out after {:?}"` with `infer_timeout`; pooled connection stays
    open for sibling streams; map wire I/O errors via existing helpers. Implements
    `NodeTransport::shard`; `LocalNetwork` implements inherent + trait shard.
  - Tests `crates/tensornet-iroh/tests/shard.rs` (offline loopback endpoints, helper
    configs with generous `inference_rate`/`abort_budget` for fast ring rounds):
    - 2/3 `IrohNode`s with ReferenceShardEngine workers (device memory forcing ring and
      reference model manifests) + `IrohClient` bootstrap/directory + `Coordinator` with
      oracle draft: non-stream and streaming ring over real QUIC mux; output equals whole
      reference; chain verifies; ledger per-stage payments; server metrics
      inference_started_total/responses_total >= shard RPCs, streams_accepted_total
      increased; client pool opened/reused stats show reused shard connections (same
      (node, ALPN) connection across RPCs); malformed oversized shard stream resets only
      that stream and sibling shard stream on same pooled connection still succeeds (churn
      under limit); service unsupported (default NodeService shard) → Remote HandlerFailed
      "shard RPC is not supported"; overloaded admission test with `max_in_flight_requests:
      1` and gated/pending service → second shard returns Remote Overloaded, session intact;
      per-peer/global session quota through real QUIC; hot-spare over QUIC with a raw
      NodeService wrapper failing the first shard call/service on one node while spare
      serves; timeout test with tiny `infer_timeout` and gated service → Transport timeout
      message and stream reset, connection still usable; mesh client `shard` unavailable
      error, mesh server rejects `ALPN_SHARD_MUX` handshake; public ALPN isolation counts.
    - Shard session flow over one pooled connection (Open/Prompt/Tokens/Rollback/Finalize)
      with real Worker + signed receipt verification.
- Gateway (`tensornet-gateway`):
  - Extract helper `x_tensornet_metadata(outcome) -> Value` returning existing `node`,
    `cost`, `verified: true`, `audit_selected`, and **only when `outcome.stages.len() >
    1`** `"ring": [ { "node": stage.node.to_string(), "layer_lo", "layer_hi", "cost",
    "receipt_signer": stage.receipt.signer.to_string(), "accepted_tokens":
    stage.receipt.body.accepted_tokens } ]` in stage order. Use in non-stream response and
    SSE finish chunk; single-node JSON byte-shape unchanged. `NodeError::Draft`/
    `ShardConfig` mapping added (500 internal_error); all existing gateway tests unchanged.
  - Tests in gateway: build ring coordinator over LocalNetwork with 2 ReferenceShardEngine
    workers + devices forcing ring, call non-stream and streaming HTTP through router; assert
    ring array values/order, total cost, node = last stage, verified true, ledger payments,
    deltas concat output; single-node existing tests confirm no `ring` key.
- CLI: no new flags/commands; existing mock/llama whole-model commands/tests/M4 smokes remain
  unchanged. Reference ring is exercised via library/gateway/iroh integration tests; native
  CLI ring demo deferred with M5-B adapter. Docs updated (README, architecture, protocol,
  threat-model, roadmap, spec/plan Delivered records) covering new public ALPN count/mux
  connections rationale, shard protocol/session lifecycle/quotas, shared inference admission
  and metrics, coordinator reference-only ring scope, batch settlement/audit chain,
  gateway `ring` metadata, zero-speedup/loopback-only evidence, and all residuals.

## Non-goals / deferred (explicit)

- **Native llama.cpp layer-shard adapter**: blocked on stock llama.cpp 1.1.0 lacking
  layer-range/hidden-state I/O APIs and workspace `forbid(unsafe_code)`; requires M5-B
  custom/upstream shard backend. llama.cpp remains whole-model; M5-A reference engine is a
  deterministic toy, not an LLM-quality engine and not a speedup claim.
- **Mesh-mode sharded ring**: shard ALPN public only in M5-A; private-mesh whole-model
  inference/streaming unchanged; mesh sharding (MeshAuth per shard RPC/admission binding)
  deferred to M5-B.
- **Generic non-reference shard coordinator/tokenizer contract**: ring execution is
  explicitly reference-model-only in M5-A; `ShardEngine`, activation codec, wire RPC, and
  worker sessions are generic extension points, but coordinator tokenizer/detokenizer/vocab
  bindings for other shard engines are M5-B.
- **Cross-token async pipeline overlap / coordinator-in-region routing / direct-return
  transport optimization**: stage RPCs run sequentially per round; no token-step overlap or
  latency/SLO claims.
- **KV checkpoint migration / stateful shard migration**: hot-spare retry re-prefills the
  prompt/prefix from scratch on the replacement ring; no KV checkpoint transfer.
- **Activation/audit replay compute verification**: receipts bind activation transcript
  digests and output/messages digests, but there is no replay/audit service or tolerance
  proof that workers executed the model honestly; final-stage worker signs coordinator-
  supplied `output_text` without detokenizer recomputation (M6 audit/replay).
- **Model manifest schema/wire v2 changes**: manifests advertise existing model profiles;
  shard capability is negotiated dynamically by shard RPC (unsupported engine returns
  Handler error) with no capability cache; whole-model path remains fit-first.
- **CLI ring demo / config flags**: no new CLI flags; embedders use
  `Worker::with_shard_engine`, `Coordinator::with_speculation`, `ReferenceShardEngine`,
  `IrohClient`/`LocalNetwork`.
- Partial billing, pre-handshake filtering, Sybil resistance, persistence, multi-mesh remain
  M6/future per M4-E-2.

## Alternatives considered

1. **Attempt stock llama.cpp sharding via existing flags/endpoints** — rejected by research:
   no layer-range load/hidden-state I/O; would be fake/nonfunctional. `--split-mode layer` is
   single-host multi-GPU only.
2. **Link libllama with a custom C shard adapter** — rejected for M5-A: requires unsafe FFI
   (workspace forbids), custom llama.cpp fork/build with hidden-state/layer load APIs, and
   non-portable native build; must be M5-B with explicit safety/build boundary.
3. **Shard only at scheduler/protocol level with a fake text-only engine** — rejected as
   cheating: would not exercise hidden-state I/O, per-layer KV, activation codec, chain
   digests, rollback or speculative verification.
4. **Reference shard engine + generic contracts + real public QUIC transport (chosen)** —
   delivers a genuine layer-sharded pipeline (hidden states, per-shard KV, rollback,
   speculative K+1, multi-stage receipts, atomic settlement, heterogeneous fit-first ring
   placement, hot-spare re-prefill, streaming) over real LocalNetwork and iroh mux; keeps
   whole-model engines/llama.cpp working unchanged; leaves native llama.cpp shard backend and
   mesh sharding as explicitly labeled M5-B.

## Config/constants summary

- Activation: `MAX_ACTIVATION_ROWS=4096`, `MAX_ACTIVATION_COLS=4096`,
  `MAX_ACTIVATION_ELEMENTS=1_048_576`, `MAX_ACTIVATION_BYTES=4 MiB`, `F16_MAX_FINITE=65504`.
- Reference model: id `shard-ref-tiny`, layers 8, hidden 8, vocab 16, weights 120 MiB,
  kv 1 KiB/token, max sequence 4096, max whole `max_tokens` 4096; domains
  `tensornet.shard-ref.{model,engine,token,weight}.v1`; transcript
  `tensornet.shard.transcript.v1`; audit chain `tensornet.audit-chain.v1`.
- Engine sessions: max 256, TTL 300 s; worker sessions: max 128 global, 16 per remote peer,
  TTL 120 s.
- Shard wire: version 1, max frame 5 MiB, max forward/rollback token ids 128, max output
  2 MiB, max request tokens 1_048_576, max context tokens 16_777_216.
- Coordinator call timeouts: `RING_CALL_TIMEOUT = 150 s` per shard/draft RPC;
  `RING_CLEANUP_TIMEOUT = 2 s` per cleanup Close.
- Speculation: `MAX_SPECULATION_TOKENS=16`; coordinator default k=0 (no draft);
  `with_speculation` k 1..=16 with proposer; draft count validated exactly.
- Ring retries: `max_attempts=3`; exclude failed node + any node whose cleanup Close fails;
  re-prefill fresh sessions; no retry after streaming delta.
- Receipts: schema v1 unchanged; chunk = stage index; layer ranges contiguous 0..layers;
  accepted_tokens same on all stages (= emitted tokens >= 1); stage cost = accepted_tokens
  * (layer_hi - layer_lo); whole outcome stages one stage.
- iroh: public ALPNs 8 (4 mux incl. `ALPN_SHARD_MUX` + 4 legacy); mesh ALPNs 6 unchanged;
  shard shares inference admission/rate/abort budget/timeouts/metrics; stream-scoped churn
  limit 8 malformed streams unchanged.

## Error taxonomy and validation order summary

- Wire validation runs at frame encode + decode; invalid request/reply never reaches service
  or caller (LocalNetwork round-trips frames too).
- Worker: Opening/Closed/unknown session → not active/unknown; active-session owner mismatch
  → Handler before any mutation/engine call/close; input role validation leaves
  phase/transcripts/KV unchanged; engine/transcript/output failure fail-closed (remove +
  close).
- Coordinator: transport/remote/timeout/malformed/wrong-shape/argmax errors → retryable
  Stage error attributed to producing node (hot-spare exclude, unless streaming delta
  already emitted); wire-valid receipt-chain/signature/link/range/model/engine/input/output/
  token-count failures → fatal Trust/ReceiptMismatch; draft invalid/Err → fatal Draft;
  output too large → ReceiptMismatch("output exceeds maximum size"); consumer closed →
  Transport("stream consumer disconnected") with cleanup/no settlement; cost/ledger/trust
  errors fatal.

## Compatibility notes

- `ChatOutcome` gains `stages: Vec<StageOutcome>` (Rust API break for downstream struct
  literals; workspace only constructs it in `tensornet-node`; gateway/CLI only read fields;
  gateway single-node JSON unchanged). `Worker::new`, `Coordinator::new`, existing
  `Engine`/`NodeService`/`NodeTransport` callers, manifests, wire v2 frames, receipt schema,
  legacy ALPN behavior, and CLI commands keep working unchanged; new trait methods have
  defaults. New public error variants (`CoreError::InvalidActivation`,
  `EngineError::ContextTooLong`, `SchedError::{InsufficientShardedMemory, InvalidModel,
  InvalidShard, MemoryOverflow}`, `NodeError::{Draft, ShardConfig}`) are additive; no
  exhaustive outside-crate matches exist (gateway `NodeError` match gains two arms; CLI has
  wildcard). New public ALPN `ALPN_SHARD_MUX` increments public ALPNs 7→8 (4 mux + 4
  legacy), mesh stays 6; docs/config rationale updated. `Worker::with_shard_engine` returns
  `Result<Self, NodeError>` (new constructor; `Worker::new` unchanged). TTL prune is
  call-driven only: idle expired sessions hold bounded slots/KV until the next shard call
  (128 worker sessions × bounded activation tensors); documented as bounded residual.

## Tests and verification plan

Unit tests per crate as listed above (core activation/F16/transcript, engine reference exact
math/goldens/whole-vs-splits/rollback/session lifecycle/limits/draft, sched ring planner,
net shard frames/validation/LocalNetwork/error mapping, ledger batch exact journal/atomicity,
trust audit chain, node Worker sessions/concurrency/ownership/quotas/TTL/fail-closed, node
coordinator ring/speculation/rollback/hot-spare/cleanup/cancellation/tamper/streaming, iroh
shard mux server/client/pool/admission/timeout/reset isolation/mesh rejection, gateway ring
metadata non-stream/SSE/single-node unchanged). Integration
`crates/tensornet-iroh/tests/shard.rs` over real QUIC mux. Existing tests must remain green
(whole-model mock/llama, gateway, CLI, M4 smokes). Gates: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`,
`RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, env-gated real llama tests 5/5
+ iroh real_llama 2/2, public two-process + private-mesh four-node CLI smokes (whole-model
regression), local reference ring loopback evidence (no speedup/WAN claims), CI monitored
green.


## Delivered record (2026-12-26)

- Golden vectors pinned by implementation tests (independently verified with a from-spec oracle):
  model digest `4a443cfd2c1c4462c105d8aeaee2825af1ae742bb0b8e7420e4777035b10ae61`, engine digest
  `408ca2968c8c7a3ee73f65fe80b2b61bf76002aef9df2390842d47cac986872c`, `"hello tensornet"`
  tokens `[14, 8]`, greedy-4 `[7, 4, 7, 0]` → `"honest peer honest woven"`, greedy-12
  `[7, 4, 7, 0, 15, 7, 7, 0, 13, 10, 3, 3]`, empty transcript digest
  `16e9dc95a031f6673257142adc820ddabfce97490e6d9fb0521871c01fc6df30`, attention scale bits
  `0x3eb504f3`.
- Feature commits: `d14dedc` core activation/F16/shard types/transcript; `274807d` reference shard
  engine+draft; `4bbbc97` fit-first ring placement; `dc25d2d` atomic batch settlement; `f1640bf`
  chain audit selection; `c1ba4fe` shard wire/frame codec/LocalNetwork; `01d7f7b` worker shard
  sessions/signed receipts; `4d74a2b` ring coordinator core; `27bed24` speculative K+1/streaming/
  hot-spare/cancellation cleanup; `287e0c4` public iroh shard mux transport; `fd7377d` gateway ring
  metadata; plus a docs commit and the follow-up CI-verification commit (Task 13).
- Builder-check: revised spec re-check reported No High/Medium findings (25 Lows folded before
  planning; remaining minor residuals documented). Every task diff received fresh subagent review
  before commit; all High/Medium/Low findings were fixed and re-confirmed to "No findings" (engine
  2M+3L, sched 2L, ledger 2L, trust 1L, net 4L, node worker 2M+4L + 2L cancellation, ring core
  1M+2L, speculation 1M+2L, iroh 9L, gateway 1M+1L). Implementation rulings: gateway
  `ShardConfig`/`Draft` error arms were added in the worker commit to keep workspace green (ring
  metadata/tests remained Task 11); coordinator hot-spare/cleanup/basic streaming landed in Task 8
  with contacted-only cleanup fixed by review; `RING_CALL_TIMEOUT` also bounds draft proposals
  (fatal `NodeError::Draft` "draft proposer timed out after 150s"); node `tokio` dev-dependency
  enables `test-util` for the paused-clock draft timeout test (no new crates); reference engine
  stores validated immutable config only where used (model profile equality validated at open,
  context hint not retained); gateway maps `ShardConfig`/`Draft` to 500 preserving inner message.
- Verification evidence: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --
  -D warnings`, `cargo test --workspace --locked` → **528 passed + 7 ignored**, `RUSTDOCFLAGS="-D
  warnings" cargo doc --workspace --no-deps` clean. Env-gated real tests 5/5 llama + 2/2 iroh
  `real_llama` passed. Public two-process CLI smoke (mock B → real llama A over QUIC): non-stream
  and SSE verified `"The capital of France is Paris."` (8 tokens/240 credits), `n=2` HTTP 400
  exact message, clean exit/no leftover llama-server. Private-mesh four-node CLI smoke (A real
  llama mesh; B peer A; C,D peers B only): B/C/D listed A's model via mesh gossip; B served A's
  model non-stream + SSE verified (8/240); all exited cleanly, no leftover llama-server. Local
  loopback reference-ring evidence: 27 node ring tests + 12 `tests/shard.rs` QUIC shard integration tests + 2 mesh shard/ALPN-isolation tests in the 31-test mesh suite + engine reference tests (goldens/whole-vs-splits/rollback)
  (2/3-stage rings, hetero 4+3+1, fit-first whole, speculative oracle/wrong/prefix draft rollback
  counts, invalid/timeout/cancel draft, token0/max=1 streaming, consumer/drop/abort cleanup,
  non-stream/streaming hot spare, close-fail/timeout exclusion, all-fail attempts, concurrent
  requests, tamper/digest/attribution, transcript LinkBroken; QUIC pool/metrics, session flow incl.
  Rollback, overload, per-peer/global quotas, malformed sibling, timeout reset/reuse, 3-stage,
  hot-spare, sanitization, self-revocation denial; mesh unavailable/no-dial/isolation covered in
  `tests/mesh.rs`). Local evidence only; no speedup/WAN/LLM-quality claim; env-gated real llama
  tests and CLI smokes are whole-model regression evidence. Shared inference defaults (rate key
  burst 16 @ 0.5 s, abort key 8 @ 10 s, per-peer in-flight 2) must be tuned for multi-stage/
  multi-round rings.
- Residuals (M5-B/M6): native llama.cpp layer-shard adapter (stock llama-server 1.1.0 has no
  arbitrary layer-range/hidden-state I/O API; workspace forbids unsafe FFI); mesh-mode sharding;
  generic non-reference tokenizer/coordinator contract; cross-token overlap/direct-return routing;
  KV checkpoint migration; replay/audit compute verification/tolerance (transcripts bind activation
  exchanges; final worker signs coordinator-supplied `output_text`); audit seed remains demo seed;
  call-driven worker TTL (bounded slots/KV until next shard call); no speedup/WAN benchmark claim.
- CI: docs commit `9d92b00` (covering all feature commits `d14dedc`..`fd7377d`) pushed to
  `origin/main`; GitHub Actions run `51894449425` (`main CI`: fmt, clippy, test, docs) completed
  **success** in 2m12s. Follow-up `docs: record M5-A CI verification` commit records this run.
