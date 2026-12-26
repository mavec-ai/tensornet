//! Deterministic reference shard engine: tokenizer, exact toy transformer,
//! per-shard KV sessions, rollback, whole-engine implementation and draft
//! oracle. Not a real LLM; values are protocol test vectors, not quality.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tensornet_core::{
    ActivationEncoding, ActivationTensor, ChatMessage, Digest, GenerateRequest,
    MAX_SHARD_FORWARD_TOKENS, ModelProfile, RequestId, ShardForwardInput, ShardForwardOutput,
    validate_messages,
};
use tensornet_crypto::digest_domain;

use super::{
    DraftProposer, ShardCloseRequest, ShardEngine, ShardEngineError, ShardForwardRequest,
    ShardOpenConfig, ShardRollbackRequest,
};
use crate::{DeltaSender, Engine, EngineError, Generation};

/// Model id of the deterministic reference shard model.
pub const REFERENCE_MODEL_ID: &str = "shard-ref-tiny";
/// Reference model layer count.
pub const REFERENCE_LAYERS: u32 = 8;
/// Reference hidden dimension.
pub const REFERENCE_HIDDEN: u32 = 8;
/// Reference vocabulary size.
pub const REFERENCE_VOCAB: u32 = 16;
/// Reference model weight footprint in MiB.
pub const REFERENCE_WEIGHTS_MB: u64 = 120;
/// Reference KV-cache growth in KiB per token.
pub const REFERENCE_KV_KB_PER_TOKEN: u64 = 1;
/// Maximum sequence positions (prompt + generated) in one reference session.
pub const REFERENCE_MAX_SEQUENCE: u32 = 4096;
/// Maximum `max_tokens` accepted by whole reference generation.
pub const REFERENCE_MAX_TOKENS: u32 = 4096;
/// Maximum active engine sessions (defense in depth; worker cap is 128).
pub const REFERENCE_MAX_SESSIONS: usize = 256;
/// Engine-side session TTL backstop (worker TTL is 120 s).
pub const REFERENCE_SESSION_TTL: Duration = Duration::from_secs(300);
/// f32 nearest to `1/sqrt(8)` used for attention scores.
pub const REFERENCE_ATTN_SCALE: f32 = 0.353_553_38;
/// Layer-norm epsilon.
pub const REFERENCE_LN_EPS: f32 = 1e-5;
/// Domain for the reference model digest.
pub const REFERENCE_MODEL_DOMAIN: &[u8] = b"tensornet.shard-ref.model.v1";
/// Domain for the reference engine digest.
pub const REFERENCE_ENGINE_DOMAIN: &[u8] = b"tensornet.shard-ref.engine.v1";
/// Domain for reference word token mapping.
pub const REFERENCE_TOKEN_DOMAIN: &[u8] = b"tensornet.shard-ref.token.v1";
/// Domain for reference parameter derivation.
pub const REFERENCE_WEIGHT_DOMAIN: &[u8] = b"tensornet.shard-ref.weight.v1";
/// Reference vocabulary in token-id order.
pub const REFERENCE_VOCAB_WORDS: [&str; 16] = [
    "woven",
    "shard",
    "verified",
    "credit",
    "peer",
    "layer",
    "swift",
    "honest",
    "compact",
    "tessellated",
    "receipt",
    "bonded",
    "warm",
    "local",
    "shared",
    "quiet",
];

/// The single model profile offered by [`ReferenceShardEngine`].
#[must_use]
pub fn reference_model() -> ModelProfile {
    ModelProfile {
        id: REFERENCE_MODEL_ID.to_owned(),
        digest: digest_domain(REFERENCE_MODEL_DOMAIN, REFERENCE_MODEL_ID.as_bytes()),
        layers: REFERENCE_LAYERS,
        weights_mb: REFERENCE_WEIGHTS_MB,
        kv_kb_per_token: REFERENCE_KV_KB_PER_TOKEN,
    }
}

fn reference_engine_digest() -> Digest {
    digest_domain(REFERENCE_ENGINE_DOMAIN, b"reference-shard-engine-v1")
}

/// Maps a word to its reference vocabulary token id.
fn word_token(word: &str) -> u32 {
    let digest = digest_domain(REFERENCE_TOKEN_DOMAIN, word.as_bytes());
    u32::from(digest[0]) % REFERENCE_VOCAB
}

/// Tokenizes all message contents (whitespace-split words) in order.
///
/// # Errors
///
/// Returns [`EngineError::InvalidMessages`] for invalid messages or
/// [`EngineError::ContextTooLong`] when no tokens or more than 4096 tokens are
/// present.
pub fn reference_tokenize(messages: &[ChatMessage]) -> Result<Vec<u32>, EngineError> {
    validate_messages(messages).map_err(|err| EngineError::InvalidMessages(err.to_string()))?;
    let word_count: usize = messages
        .iter()
        .map(|message| message.content.split_whitespace().count())
        .sum();
    if word_count == 0 || word_count > REFERENCE_MAX_SEQUENCE as usize {
        return Err(EngineError::ContextTooLong {
            max: REFERENCE_MAX_SEQUENCE,
            got: u32::try_from(word_count).unwrap_or(u32::MAX),
        });
    }
    let mut tokens = Vec::with_capacity(word_count);
    for message in messages {
        for word in message.content.split_whitespace() {
            tokens.push(word_token(word));
        }
    }
    Ok(tokens)
}

/// Prompt word-token count.
///
/// # Errors
///
/// Returns the same errors as [`reference_tokenize`].
pub fn reference_prompt_tokens(messages: &[ChatMessage]) -> Result<u32, EngineError> {
    let tokens = reference_tokenize(messages)?;
    Ok(u32::try_from(tokens.len()).unwrap_or(u32::MAX))
}

/// Returns true when `token` is a valid reference vocabulary id.
#[must_use]
pub const fn reference_token_valid(token: u32) -> bool {
    token < REFERENCE_VOCAB
}

/// Returns the vocabulary word for a valid token id.
#[must_use]
pub fn reference_word(token: u32) -> Option<&'static str> {
    REFERENCE_VOCAB_WORDS.get(token as usize).copied()
}

/// Detokenizes reference token ids by joining vocabulary words with spaces.
///
/// # Errors
///
/// Returns [`EngineError::GenerationFailed`] for an invalid token id.
pub fn reference_detokenize(tokens: &[u32]) -> Result<String, EngineError> {
    let mut words = Vec::with_capacity(tokens.len());
    for &token in tokens {
        let Some(word) = reference_word(token) else {
            return Err(EngineError::GenerationFailed(
                "invalid reference token".to_owned(),
            ));
        };
        words.push(word);
    }
    Ok(words.join(" "))
}

fn argmax_finite(logits: &[f32; REFERENCE_VOCAB as usize]) -> u32 {
    let mut best = 0u32;
    let mut best_value = logits[0];
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if value > best_value {
            best_value = value;
            best = index as u32;
        }
    }
    best
}

/// Picks the smallest token index on ties; requires exactly 16 finite logits.
///
/// # Errors
///
/// Returns [`EngineError::GenerationFailed`] for a wrong length or non-finite
/// logits.
pub fn reference_argmax(logits: &[f32]) -> Result<u32, EngineError> {
    if logits.len() != REFERENCE_VOCAB as usize {
        return Err(EngineError::GenerationFailed(format!(
            "reference logits must contain {REFERENCE_VOCAB} values, got {}",
            logits.len()
        )));
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(EngineError::GenerationFailed(
            "reference logits must be finite".to_owned(),
        ));
    }
    let mut arr = [0.0f32; REFERENCE_VOCAB as usize];
    arr.copy_from_slice(logits);
    Ok(argmax_finite(&arr))
}

fn ref_param(layer: u32, name: &str, index: u32) -> f32 {
    let mut material = Vec::with_capacity(4 + 2 + name.len() + 4);
    material.extend_from_slice(&layer.to_be_bytes());
    let name_len = u16::try_from(name.len()).unwrap_or(u16::MAX);
    material.extend_from_slice(&name_len.to_be_bytes());
    material.extend_from_slice(name.as_bytes());
    material.extend_from_slice(&index.to_be_bytes());
    let digest = digest_domain(REFERENCE_WEIGHT_DOMAIN, &material);
    let value = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
    let centered = i64::from(value % 2001) - 1000;
    centered as f32 / 12_500.0
}

fn param_matrix(layer: u32, name: &str, out_dim: u32, in_dim: u32) -> Vec<f32> {
    let mut values = Vec::with_capacity((out_dim * in_dim) as usize);
    for out in 0..out_dim {
        for input in 0..in_dim {
            values.push(ref_param(layer, name, out * in_dim + input));
        }
    }
    values
}

struct LayerWeights {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ff1: Vec<f32>,
    ff2: Vec<f32>,
}

struct ReferenceWeights {
    layers: Vec<LayerWeights>,
    embed: Vec<f32>,
    pos: Vec<f32>,
    proj: Vec<f32>,
}

impl ReferenceWeights {
    fn new() -> Self {
        let layers = (0..REFERENCE_LAYERS)
            .map(|layer| LayerWeights {
                wq: param_matrix(layer, "wq", 8, 8),
                wk: param_matrix(layer, "wk", 8, 8),
                wv: param_matrix(layer, "wv", 8, 8),
                wo: param_matrix(layer, "wo", 8, 8),
                ff1: param_matrix(layer, "ff1", 16, 8),
                ff2: param_matrix(layer, "ff2", 8, 16),
            })
            .collect();
        let embed = param_matrix(u32::MAX, "embed", REFERENCE_VOCAB, REFERENCE_HIDDEN);
        let pos = param_matrix(u32::MAX, "pos", REFERENCE_MAX_SEQUENCE, REFERENCE_HIDDEN);
        let proj = param_matrix(REFERENCE_LAYERS, "proj", REFERENCE_VOCAB, REFERENCE_HIDDEN);
        Self {
            layers,
            embed,
            pos,
            proj,
        }
    }
}

fn weights() -> &'static ReferenceWeights {
    static WEIGHTS: OnceLock<ReferenceWeights> = OnceLock::new();
    WEIGHTS.get_or_init(ReferenceWeights::new)
}

fn layer_norm(v: &[f32; 8]) -> [f32; 8] {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x;
    }
    let mean = sum / 8.0;
    let mut var_sum = 0.0f32;
    for &x in v {
        let delta = x - mean;
        var_sum += delta * delta;
    }
    let var = var_sum / 8.0;
    let inv = 1.0f32 / (var + REFERENCE_LN_EPS).sqrt();
    let mut out = [0.0f32; 8];
    for i in 0..8 {
        out[i] = (v[i] - mean) * inv;
    }
    out
}

struct LayerKv {
    keys: Vec<[f32; 8]>,
    vals: Vec<[f32; 8]>,
}

impl LayerKv {
    fn new() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
        }
    }
}

fn embed(token: u32, position: u32) -> [f32; 8] {
    let w = weights();
    let mut x = [0.0f32; 8];
    let token_base = token as usize * 8;
    let pos_base = position as usize * 8;
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = w.embed[token_base + i] + w.pos[pos_base + i];
    }
    x
}

/// Runs one token vector through model layer `layer`, appending its key/value
/// to `keys`/`vals` at `position` (which must equal their current length).
#[allow(clippy::needless_range_loop)]
fn layer_forward(
    layer: u32,
    x: &[f32; 8],
    position: u32,
    keys: &mut Vec<[f32; 8]>,
    vals: &mut Vec<[f32; 8]>,
) -> [f32; 8] {
    let w = &weights().layers[layer as usize];
    let mut q = [0.0f32; 8];
    let mut k = [0.0f32; 8];
    let mut v = [0.0f32; 8];
    for o in 0..8usize {
        for i in 0..8usize {
            let idx = o * 8 + i;
            q[o] += w.wq[idx] * x[i];
            k[o] += w.wk[idx] * x[i];
            v[o] += w.wv[idx] * x[i];
        }
    }
    debug_assert_eq!(keys.len(), position as usize);
    keys.push(k);
    vals.push(v);
    let len = keys.len();
    let mut scores = Vec::with_capacity(len);
    for t in 0..len {
        let mut dot = 0.0f32;
        for i in 0..8usize {
            dot += q[i] * keys[t][i];
        }
        scores.push(dot * REFERENCE_ATTN_SCALE);
    }
    let mut max_score = scores[0];
    for &score in scores.iter().skip(1) {
        if score > max_score {
            max_score = score;
        }
    }
    let mut raw = Vec::with_capacity(len);
    let mut sum = 0.0f32;
    for &score in &scores {
        let weight = 1.0f32 / (1.0f32 + (max_score - score));
        raw.push(weight);
        sum += weight;
    }
    let mut context = [0.0f32; 8];
    for t in 0..len {
        let weight = raw[t] / sum;
        for i in 0..8usize {
            context[i] += weight * vals[t][i];
        }
    }
    let mut attn_out = [0.0f32; 8];
    for i in 0..8usize {
        for j in 0..8usize {
            attn_out[i] += w.wo[i * 8 + j] * context[j];
        }
    }
    let mut pre_norm = [0.0f32; 8];
    for i in 0..8usize {
        pre_norm[i] = x[i] + attn_out[i];
    }
    let h = layer_norm(&pre_norm);
    let mut ff = [0.0f32; 16];
    for o in 0..16usize {
        let mut acc = 0.0f32;
        for i in 0..8usize {
            acc += w.ff1[o * 8 + i] * h[i];
        }
        ff[o] = if acc > 0.0 { acc } else { 0.0 };
    }
    let mut g = [0.0f32; 8];
    for i in 0..8usize {
        let mut acc = 0.0f32;
        for o in 0..16usize {
            acc += w.ff2[i * 16 + o] * ff[o];
        }
        g[i] = acc;
    }
    let mut pre_norm2 = [0.0f32; 8];
    for i in 0..8usize {
        pre_norm2[i] = h[i] + g[i];
    }
    layer_norm(&pre_norm2)
}

#[allow(clippy::needless_range_loop)]
fn logits_for(hidden: &[f32; 8]) -> [f32; 16] {
    let w = weights();
    let mut logits = [0.0f32; 16];
    for token in 0..16usize {
        let mut acc = 0.0f32;
        for i in 0..8usize {
            acc += w.proj[token * 8 + i] * hidden[i];
        }
        logits[token] = acc;
    }
    logits
}

struct Scratch {
    layers: Vec<LayerKv>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            layers: (0..REFERENCE_LAYERS).map(|_| LayerKv::new()).collect(),
        }
    }

    fn forward_token(&mut self, token: u32) -> [f32; 8] {
        let position = u32::try_from(self.layers[0].keys.len()).unwrap_or(u32::MAX);
        let mut x = embed(token, position);
        for layer in 0..REFERENCE_LAYERS {
            let kv = &mut self.layers[layer as usize];
            x = layer_forward(layer, &x, position, &mut kv.keys, &mut kv.vals);
        }
        x
    }
}

fn feed_tokens(scratch: &mut Scratch, tokens: &[u32]) -> [f32; 8] {
    let mut last = [0.0f32; 8];
    for &token in tokens {
        last = scratch.forward_token(token);
    }
    last
}

fn decode_greedy(scratch: &mut Scratch, mut last: [f32; 8], count: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let logits = logits_for(&last);
        let token = argmax_finite(&logits);
        out.push(token);
        last = scratch.forward_token(token);
    }
    out
}

fn validate_sequence_total(prompt_len: usize, extra: u64) -> Result<(), EngineError> {
    let total = prompt_len as u64 + extra;
    if total > u64::from(REFERENCE_MAX_SEQUENCE) {
        return Err(EngineError::ContextTooLong {
            max: REFERENCE_MAX_SEQUENCE,
            got: u32::try_from(total).unwrap_or(u32::MAX),
        });
    }
    Ok(())
}

/// Greedy-decodes exactly `max_tokens` reference tokens for `messages`.
///
/// # Errors
///
/// Returns invalid-message, invalid-`max_tokens` or context-length errors.
pub fn reference_greedy_tokens(
    messages: &[ChatMessage],
    max_tokens: u32,
) -> Result<Vec<u32>, EngineError> {
    let prompt = reference_tokenize(messages)?;
    if max_tokens == 0 || max_tokens > REFERENCE_MAX_TOKENS {
        return Err(EngineError::InvalidMaxTokens {
            max: REFERENCE_MAX_TOKENS,
            got: max_tokens,
        });
    }
    validate_sequence_total(prompt.len(), u64::from(max_tokens))?;
    let mut scratch = Scratch::new();
    let last = feed_tokens(&mut scratch, &prompt);
    Ok(decode_greedy(&mut scratch, last, max_tokens))
}

/// Oracle continuation: greedy-decodes `count` tokens after `generated`.
///
/// # Errors
///
/// Returns invalid-message, invalid-token or context-length errors.
pub fn reference_continue_tokens(
    messages: &[ChatMessage],
    generated: &[u32],
    count: u32,
) -> Result<Vec<u32>, EngineError> {
    let prompt = reference_tokenize(messages)?;
    for &token in generated {
        if !reference_token_valid(token) {
            return Err(EngineError::GenerationFailed(
                "invalid reference token".to_owned(),
            ));
        }
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    let extra = u64::try_from(generated.len()).unwrap_or(u64::MAX) + u64::from(count);
    validate_sequence_total(prompt.len(), extra)?;
    let mut scratch = Scratch::new();
    let mut last = feed_tokens(&mut scratch, &prompt);
    for &token in generated {
        last = scratch.forward_token(token);
    }
    Ok(decode_greedy(&mut scratch, last, count))
}

/// Deterministic draft proposer implementing exact greedy oracle proposals.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReferenceDraftProposer;

#[async_trait]
impl DraftProposer for ReferenceDraftProposer {
    async fn propose(
        &self,
        model: &ModelProfile,
        messages: &[ChatMessage],
        generated: &[u32],
        count: usize,
    ) -> Result<Vec<u32>, String> {
        if model != &reference_model() {
            return Err("model is not the reference shard model".to_owned());
        }
        let count = u32::try_from(count).map_err(|_| "draft count out of range".to_owned())?;
        reference_continue_tokens(messages, generated, count).map_err(|err| err.to_string())
    }
}

struct Session {
    layer_lo: u32,
    layer_hi: u32,
    keys: Vec<Vec<[f32; 8]>>,
    vals: Vec<Vec<[f32; 8]>>,
    last_used: Instant,
}

type SessionKey = (RequestId, u32);
type SessionMap = BTreeMap<SessionKey, Session>;
type SessionStore = Arc<Mutex<SessionMap>>;

/// Deterministic reference shard engine with per-shard KV sessions.
#[derive(Clone, Default)]
pub struct ReferenceShardEngine {
    sessions: SessionStore,
}

impl ReferenceShardEngine {
    /// Creates a new reference shard engine.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of active shard sessions (tests/observability).
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.sessions.lock().map(|map| map.len()).unwrap_or(0)
    }

    fn lock_sessions(&self) -> Result<std::sync::MutexGuard<'_, SessionMap>, ShardEngineError> {
        self.sessions
            .lock()
            .map_err(|_| ShardEngineError::InvalidInput("session store poisoned".to_owned()))
    }

    #[cfg(test)]
    pub(crate) fn force_expire_sessions(&self) {
        if let Ok(mut map) = self.sessions.lock() {
            let expired = Instant::now()
                .checked_sub(REFERENCE_SESSION_TTL + Duration::from_secs(1))
                .unwrap_or_else(Instant::now);
            for session in map.values_mut() {
                session.last_used = expired;
            }
        }
    }
}

fn prune_sessions(map: &mut SessionMap) {
    map.retain(|_, session| session.last_used.elapsed() <= REFERENCE_SESSION_TTL);
}

#[async_trait]
impl ShardEngine for ReferenceShardEngine {
    fn engine_digest(&self) -> Digest {
        reference_engine_digest()
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![reference_model()]
    }

    async fn open_shard(&self, config: ShardOpenConfig) -> Result<(), ShardEngineError> {
        let mut map = self.lock_sessions()?;
        prune_sessions(&mut map);
        if map.len() >= REFERENCE_MAX_SESSIONS {
            return Err(ShardEngineError::SessionLimit);
        }
        let key = (config.request_id.clone(), config.chunk);
        if map.contains_key(&key) {
            return Err(ShardEngineError::SessionExists);
        }
        if config.model != reference_model() {
            return Err(ShardEngineError::ModelNotOffered(config.model.id));
        }
        if config.layer_lo >= config.layer_hi || config.layer_hi > REFERENCE_LAYERS {
            return Err(ShardEngineError::InvalidLayerRange {
                layer_lo: config.layer_lo,
                layer_hi: config.layer_hi,
                layers: REFERENCE_LAYERS,
            });
        }
        if config.context_tokens == 0 {
            return Err(ShardEngineError::InvalidContextTokens);
        }
        config
            .request_id
            .validate()
            .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
        let key = (config.request_id, config.chunk);
        let local_layers = (config.layer_hi - config.layer_lo) as usize;
        map.insert(
            key,
            Session {
                layer_lo: config.layer_lo,
                layer_hi: config.layer_hi,
                keys: vec![Vec::new(); local_layers],
                vals: vec![Vec::new(); local_layers],
                last_used: Instant::now(),
            },
        );
        Ok(())
    }

    async fn forward_shard(
        &self,
        request: ShardForwardRequest,
    ) -> Result<ShardForwardOutput, ShardEngineError> {
        let key = (request.request_id, request.chunk);
        let mut map = self.lock_sessions()?;
        let session = map.get_mut(&key).ok_or(ShardEngineError::SessionNotFound)?;
        let kv_len = session.keys.first().map_or(0, Vec::len);
        let kv_len_u32 = u32::try_from(kv_len).unwrap_or(u32::MAX);
        enum TokenOrHidden {
            Tokens(Vec<u32>),
            Hidden(Vec<[f32; 8]>),
        }
        let (rows, prompt_tokens) = match request.input {
            ShardForwardInput::Prompt { messages } => {
                if session.layer_lo != 0 {
                    return Err(ShardEngineError::InvalidInput(
                        "only stage 0 accepts prompt or token inputs".to_owned(),
                    ));
                }
                let tokens = reference_tokenize(&messages)
                    .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
                let count = u32::try_from(tokens.len()).map_err(|_| {
                    ShardEngineError::InvalidInput("too many prompt tokens".to_owned())
                })?;
                (TokenOrHidden::Tokens(tokens), Some(count))
            }
            ShardForwardInput::Tokens { ids } => {
                if session.layer_lo != 0 {
                    return Err(ShardEngineError::InvalidInput(
                        "only stage 0 accepts prompt or token inputs".to_owned(),
                    ));
                }
                if ids.is_empty() {
                    return Err(ShardEngineError::InvalidInput(
                        "token input must not be empty".to_owned(),
                    ));
                }
                if ids.len() > MAX_SHARD_FORWARD_TOKENS as usize {
                    return Err(ShardEngineError::InvalidInput(format!(
                        "token batch exceeds {MAX_SHARD_FORWARD_TOKENS} ids"
                    )));
                }
                if ids.iter().any(|&id| !reference_token_valid(id)) {
                    return Err(ShardEngineError::InvalidInput(
                        "invalid reference token".to_owned(),
                    ));
                }
                (TokenOrHidden::Tokens(ids), None)
            }
            ShardForwardInput::Hidden(tensor) => {
                if session.layer_lo == 0 {
                    return Err(ShardEngineError::InvalidInput(
                        "stage 0 requires prompt or token inputs".to_owned(),
                    ));
                }
                tensor
                    .validate()
                    .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
                if tensor.cols() != REFERENCE_HIDDEN {
                    return Err(ShardEngineError::InvalidInput(format!(
                        "hidden input cols must be {REFERENCE_HIDDEN}, got {}",
                        tensor.cols()
                    )));
                }
                let values = tensor
                    .to_f32()
                    .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
                let mut rows = Vec::with_capacity(values.len() / 8);
                for chunk in values.chunks_exact(8) {
                    let mut arr = [0.0f32; 8];
                    arr.copy_from_slice(chunk);
                    rows.push(arr);
                }
                (TokenOrHidden::Hidden(rows), None)
            }
        };
        let row_count_in = match &rows {
            TokenOrHidden::Tokens(tokens) => tokens.len(),
            TokenOrHidden::Hidden(rows) => rows.len(),
        };
        let rows_u32 = u32::try_from(row_count_in)
            .map_err(|_| ShardEngineError::InvalidInput("too many forward rows".to_owned()))?;
        let total = u64::from(kv_len_u32) + u64::from(rows_u32);
        if total > u64::from(REFERENCE_MAX_SEQUENCE) {
            return Err(ShardEngineError::SequenceTooLong {
                max: REFERENCE_MAX_SEQUENCE,
                got: u32::try_from(total).unwrap_or(u32::MAX),
            });
        }
        let mut hidden: Vec<[f32; 8]> = match rows {
            TokenOrHidden::Tokens(tokens) => tokens
                .iter()
                .enumerate()
                .map(|(row, &token)| embed(token, kv_len_u32 + row as u32))
                .collect(),
            TokenOrHidden::Hidden(rows) => rows,
        };
        let mut new_keys = session.keys.clone();
        let mut new_vals = session.vals.clone();
        let local_layers = (session.layer_hi - session.layer_lo) as usize;
        for li in 0..local_layers {
            let model_layer = session.layer_lo + li as u32;
            for (row, slot) in hidden.iter_mut().enumerate() {
                let position = kv_len_u32 + row as u32;
                let x = *slot;
                *slot = layer_forward(
                    model_layer,
                    &x,
                    position,
                    &mut new_keys[li],
                    &mut new_vals[li],
                );
            }
        }
        let row_count = u32::try_from(hidden.len())
            .map_err(|_| ShardEngineError::InvalidInput("too many output rows".to_owned()))?;
        let (hidden_out, logits_out) = if session.layer_hi == REFERENCE_LAYERS {
            let mut flat = Vec::with_capacity(hidden.len() * 16);
            for row in &hidden {
                flat.extend_from_slice(&logits_for(row));
            }
            let logits = ActivationTensor::from_f32(
                row_count,
                REFERENCE_VOCAB,
                ActivationEncoding::F32Le,
                &flat,
            )
            .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
            (None, Some(logits))
        } else {
            let mut flat = Vec::with_capacity(hidden.len() * 8);
            for row in &hidden {
                flat.extend_from_slice(row);
            }
            let hidden_out = ActivationTensor::from_f32(
                row_count,
                REFERENCE_HIDDEN,
                ActivationEncoding::F32Le,
                &flat,
            )
            .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
            (Some(hidden_out), None)
        };
        session.keys = new_keys;
        session.vals = new_vals;
        session.last_used = Instant::now();
        Ok(ShardForwardOutput {
            hidden: hidden_out,
            logits: logits_out,
            prompt_tokens,
        })
    }

    async fn rollback_shard(&self, request: ShardRollbackRequest) -> Result<(), ShardEngineError> {
        let key = (request.request_id, request.chunk);
        let mut map = self.lock_sessions()?;
        let session = map.get_mut(&key).ok_or(ShardEngineError::SessionNotFound)?;
        if request.tokens == 0 {
            return Err(ShardEngineError::InvalidInput(
                "rollback tokens must be at least 1".to_owned(),
            ));
        }
        let kv_len = session.keys.first().map_or(0, Vec::len);
        let available = u32::try_from(kv_len).unwrap_or(u32::MAX);
        if request.tokens > available {
            return Err(ShardEngineError::RollbackTooLarge {
                requested: request.tokens,
                available,
            });
        }
        let keep = kv_len - request.tokens as usize;
        for keys in &mut session.keys {
            keys.truncate(keep);
        }
        for vals in &mut session.vals {
            vals.truncate(keep);
        }
        session.last_used = Instant::now();
        Ok(())
    }

    async fn close_shard(&self, request: ShardCloseRequest) -> Result<(), ShardEngineError> {
        let mut map = self.lock_sessions()?;
        map.remove(&(request.request_id, request.chunk));
        Ok(())
    }
}

#[async_trait]
impl Engine for ReferenceShardEngine {
    fn engine_digest(&self) -> Digest {
        reference_engine_digest()
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![reference_model()]
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        if request.model != REFERENCE_MODEL_ID {
            return Err(EngineError::ModelNotOffered(request.model.clone()));
        }
        if request.max_tokens == 0 || request.max_tokens > REFERENCE_MAX_TOKENS {
            return Err(EngineError::InvalidMaxTokens {
                max: REFERENCE_MAX_TOKENS,
                got: request.max_tokens,
            });
        }
        validate_messages(&request.messages)
            .map_err(|err| EngineError::InvalidMessages(err.to_string()))?;
        let prompt = reference_tokenize(&request.messages)?;
        validate_sequence_total(prompt.len(), u64::from(request.max_tokens))?;
        let mut scratch = Scratch::new();
        let last = feed_tokens(&mut scratch, &prompt);
        let tokens = decode_greedy(&mut scratch, last, request.max_tokens);
        Ok(Generation {
            text: reference_detokenize(&tokens)?,
            prompt_tokens: u32::try_from(prompt.len()).unwrap_or(u32::MAX),
            completion_tokens: request.max_tokens,
        })
    }

    async fn generate_stream(
        &self,
        request: &GenerateRequest,
        deltas: DeltaSender,
    ) -> Result<Generation, EngineError> {
        if request.model != REFERENCE_MODEL_ID {
            return Err(EngineError::ModelNotOffered(request.model.clone()));
        }
        if request.max_tokens == 0 || request.max_tokens > REFERENCE_MAX_TOKENS {
            return Err(EngineError::InvalidMaxTokens {
                max: REFERENCE_MAX_TOKENS,
                got: request.max_tokens,
            });
        }
        validate_messages(&request.messages)
            .map_err(|err| EngineError::InvalidMessages(err.to_string()))?;
        let prompt = reference_tokenize(&request.messages)?;
        validate_sequence_total(prompt.len(), u64::from(request.max_tokens))?;
        let mut scratch = Scratch::new();
        let mut last = feed_tokens(&mut scratch, &prompt);
        let mut text = String::new();
        for index in 0..request.max_tokens {
            let logits = logits_for(&last);
            let token = argmax_finite(&logits);
            let word = REFERENCE_VOCAB_WORDS[token as usize];
            let piece = if index == 0 {
                word.to_owned()
            } else {
                format!(" {word}")
            };
            text.push_str(&piece);
            if deltas.send(piece).await.is_err() {
                return Err(EngineError::GenerationFailed(
                    "stream consumer closed".to_owned(),
                ));
            }
            last = scratch.forward_token(token);
        }
        Ok(Generation {
            text,
            prompt_tokens: u32::try_from(prompt.len()).unwrap_or(u32::MAX),
            completion_tokens: request.max_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{
        ActivationEncoding, ActivationTensor, ChatMessage, RequestId, ShardForwardInput,
        ShardForwardOutput,
    };
    use tokio::sync::mpsc;

    fn engine() -> ReferenceShardEngine {
        ReferenceShardEngine::new()
    }

    fn hello() -> Vec<ChatMessage> {
        vec![ChatMessage::new("user", "hello tensornet")]
    }

    fn req() -> RequestId {
        RequestId::parse("req-ring-test").expect("request id")
    }

    fn open(chunk: u32, lo: u32, hi: u32) -> ShardOpenConfig {
        ShardOpenConfig {
            request_id: req(),
            chunk,
            model: reference_model(),
            layer_lo: lo,
            layer_hi: hi,
            context_tokens: 64,
        }
    }

    async fn ring_run(
        engine: &ReferenceShardEngine,
        messages: &[ChatMessage],
        max_tokens: u32,
        split: &[u32],
    ) -> (Vec<u32>, ActivationTensor) {
        assert_eq!(split.iter().sum::<u32>(), REFERENCE_LAYERS);
        for (idx, &len) in split.iter().enumerate() {
            let lo = split[..idx].iter().sum::<u32>();
            engine
                .open_shard(open(idx as u32, lo, lo + len))
                .await
                .expect("open");
        }
        let mut prompt_logits = None;
        let mut pending_hidden: Option<ActivationTensor> = None;
        // Prompt chain across stages.
        for idx in 0..split.len() {
            let input = if idx == 0 {
                ShardForwardInput::Prompt {
                    messages: messages.to_vec(),
                }
            } else {
                ShardForwardInput::Hidden(pending_hidden.take().expect("previous hidden"))
            };
            let stage_out = engine
                .forward_shard(ShardForwardRequest {
                    request_id: req(),
                    chunk: idx as u32,
                    input,
                })
                .await
                .expect("prompt stage");
            if idx == 0 {
                assert_eq!(stage_out.prompt_tokens, Some(2));
            } else {
                assert_eq!(stage_out.prompt_tokens, None);
            }
            if idx + 1 == split.len() {
                let logits = stage_out.logits.expect("final logits");
                assert!(stage_out.hidden.is_none());
                prompt_logits = Some(logits);
            } else {
                pending_hidden = Some(stage_out.hidden.expect("hidden"));
                assert!(stage_out.logits.is_none());
            }
        }
        let prompt_logits = prompt_logits.expect("prompt logits");
        let rows = prompt_logits.rows() as usize;
        let values = prompt_logits.to_f32().expect("logits f32");
        let token0 = reference_argmax(&values[(rows - 1) * 16..]).expect("argmax");
        let mut emitted = vec![token0];
        let mut pending = token0;
        while (emitted.len() as u32) < max_tokens {
            let mut stage_out = engine
                .forward_shard(ShardForwardRequest {
                    request_id: req(),
                    chunk: 0,
                    input: ShardForwardInput::Tokens { ids: vec![pending] },
                })
                .await
                .expect("tokens stage 0");
            assert_eq!(stage_out.prompt_tokens, None);
            for idx in 1..split.len() {
                let hidden = stage_out.hidden.take().expect("hidden");
                stage_out = engine
                    .forward_shard(ShardForwardRequest {
                        request_id: req(),
                        chunk: idx as u32,
                        input: ShardForwardInput::Hidden(hidden),
                    })
                    .await
                    .expect("hidden chain");
            }
            let logits = stage_out.logits.expect("logits");
            assert_eq!(logits.rows(), 1);
            let values = logits.to_f32().expect("logits f32");
            let next = reference_argmax(&values).expect("argmax");
            emitted.push(next);
            pending = next;
        }
        for idx in 0..split.len() {
            engine
                .close_shard(ShardCloseRequest {
                    request_id: req(),
                    chunk: idx as u32,
                })
                .await
                .expect("close");
        }
        (emitted, prompt_logits)
    }

    #[test]
    fn model_and_engine_digests_golden() {
        let model = reference_model();
        assert_eq!(model.id, REFERENCE_MODEL_ID);
        assert_eq!(
            model.digest,
            [
                0x4a, 0x44, 0x3c, 0xfd, 0x2c, 0x1c, 0x44, 0x62, 0xc1, 0x05, 0xd8, 0xae, 0xae, 0xe2,
                0x82, 0x5a, 0xf1, 0xae, 0x74, 0x2b, 0xb0, 0xb8, 0xe7, 0x42, 0x0e, 0x47, 0x77, 0x03,
                0x5b, 0x10, 0xae, 0x61
            ]
        );
        assert_eq!(model.layers, 8);
        assert_eq!(model.weights_mb, 120);
        assert_eq!(model.kv_kb_per_token, 1);
        let engine = engine();
        assert_eq!(
            ShardEngine::engine_digest(&engine),
            [
                0x40, 0x8c, 0xa2, 0x96, 0x8c, 0x8c, 0x7a, 0x3e, 0xe7, 0x3f, 0x65, 0xfe, 0x80, 0xb2,
                0xb6, 0x1b, 0xf7, 0x60, 0x02, 0xae, 0xf9, 0xdf, 0x23, 0x90, 0x84, 0x2d, 0x47, 0xca,
                0xc9, 0x86, 0x87, 0x2c
            ]
        );
        assert_eq!(ShardEngine::models(&engine), vec![model]);
        assert_eq!(
            ShardEngine::engine_digest(&engine),
            Engine::engine_digest(&ReferenceShardEngine::default())
        );
        assert!(
            ShardEngine::models(&ReferenceShardEngine::default()) == ShardEngine::models(&engine)
        );
    }

    #[test]
    fn tokenizer_detokenizer_argmax() {
        let _: Option<crate::shard::ShardForwardInput> = None;
        let _: Option<crate::shard::ShardForwardOutput> = None;
        assert_eq!(reference_tokenize(&hello()).expect("tokenize"), vec![14, 8]);
        assert_eq!(reference_prompt_tokens(&hello()).expect("count"), 2);
        let multi = vec![
            ChatMessage::new("system", "  woven   shard "),
            ChatMessage::new("user", "quiet"),
        ];
        let tokens = reference_tokenize(&multi).expect("multi");
        assert_eq!(tokens, vec![1, 10, 9]);
        assert_eq!(
            reference_detokenize(&tokens).expect("detok"),
            "shard receipt tessellated"
        );
        assert_eq!(
            reference_detokenize(&[0, 1, 15]).expect("vocab detok"),
            "woven shard quiet"
        );
        assert_eq!(reference_detokenize(&[]).expect("empty"), "");
        assert!(reference_detokenize(&[16]).is_err());
        assert!(reference_token_valid(15));
        assert!(!reference_token_valid(16));
        assert_eq!(reference_word(0), Some("woven"));
        assert_eq!(reference_word(16), None);
        let mut tie = [0.0f32; 16];
        tie[3] = 1.0;
        tie[7] = 1.0;
        assert_eq!(reference_argmax(&tie).expect("tie"), 3);
        tie[7] = 2.0;
        assert_eq!(reference_argmax(&tie).expect("max"), 7);
        assert!(reference_argmax(&[0.0; 15]).is_err());
        let mut nan = [0.0f32; 16];
        nan[1] = f32::NAN;
        assert!(reference_argmax(&nan).is_err());
        assert!(reference_tokenize(&[]).is_err());
        assert!(matches!(
            reference_tokenize(&[ChatMessage::new("user", "x ".repeat(5000))]),
            Err(crate::EngineError::ContextTooLong {
                max: 4096,
                got: 5000
            })
        ));
        assert_eq!(REFERENCE_ATTN_SCALE.to_bits(), 0x3eb5_04f3);
    }

    #[test]
    fn golden_greedy_output() {
        let tokens = reference_greedy_tokens(&hello(), 4).expect("greedy");
        assert_eq!(tokens, vec![7, 4, 7, 0]);
        assert_eq!(
            reference_detokenize(&tokens).expect("detok"),
            "honest peer honest woven"
        );
        let twelve = reference_greedy_tokens(&hello(), 12).expect("greedy12");
        assert_eq!(twelve, vec![7, 4, 7, 0, 15, 7, 7, 0, 13, 10, 3, 3]);
        assert_eq!(
            reference_detokenize(&twelve).expect("detok"),
            "honest peer honest woven quiet honest honest woven local receipt credit credit"
        );
        assert!(matches!(
            reference_greedy_tokens(&hello(), 0),
            Err(crate::EngineError::InvalidMaxTokens { max: 4096, got: 0 })
        ));
        assert!(matches!(
            reference_greedy_tokens(&hello(), 4097),
            Err(crate::EngineError::InvalidMaxTokens {
                max: 4096,
                got: 4097
            })
        ));
        assert!(matches!(
            reference_greedy_tokens(&hello(), 4095),
            Err(crate::EngineError::ContextTooLong {
                max: 4096,
                got: 4097
            })
        ));
    }

    #[tokio::test]
    async fn whole_vs_all_splits_bit_exact() {
        let engine = engine();
        let whole = engine
            .generate(&tensornet_core::GenerateRequest {
                request_id: req(),
                model: REFERENCE_MODEL_ID.to_owned(),
                messages: hello(),
                max_tokens: 6,
                context_tokens: 64,
            })
            .await
            .expect("whole generate");
        assert_eq!(whole.prompt_tokens, 2);
        assert_eq!(whole.completion_tokens, 6);
        let splits: [&[u32]; 6] = [
            &[8],
            &[4, 4],
            &[3, 5],
            &[1, 7],
            &[2, 3, 3],
            &[1, 1, 1, 1, 1, 1, 1, 1],
        ];
        let mut baseline: Option<(Vec<u32>, ActivationTensor)> = None;
        for split in splits {
            let result = ring_run(&engine, &hello(), 6, split).await;
            if let Some((base_tokens, base_logits)) = &baseline {
                assert_eq!(&result.0, base_tokens, "split {split:?}");
                assert_eq!(&result.1, base_logits, "logits split {split:?}");
            } else {
                baseline = Some((result.0.clone(), result.1.clone()));
            }
            assert_eq!(reference_detokenize(&result.0).expect("detok"), whole.text);
        }
        assert_eq!(engine.session_count(), 0);
    }

    #[tokio::test]
    async fn kv_rollback_restores_exact_outputs() {
        let a = engine();
        let b = engine();
        a.open_shard(open(0, 0, 8)).await.expect("open a");
        b.open_shard(open(0, 0, 8)).await.expect("open b");
        for e in [&a, &b] {
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Prompt { messages: hello() },
            })
            .await
            .expect("prompt");
        }
        a.forward_shard(ShardForwardRequest {
            request_id: req(),
            chunk: 0,
            input: ShardForwardInput::Tokens { ids: vec![0, 1, 2] },
        })
        .await
        .expect("speculative batch");
        a.rollback_shard(ShardRollbackRequest {
            request_id: req(),
            chunk: 0,
            tokens: 2,
        })
        .await
        .expect("rollback");
        b.forward_shard(ShardForwardRequest {
            request_id: req(),
            chunk: 0,
            input: ShardForwardInput::Tokens { ids: vec![0] },
        })
        .await
        .expect("prefix");
        let out_a = a
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![5, 6] },
            })
            .await
            .expect("a continue");
        let out_b = b
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![5, 6] },
            })
            .await
            .expect("b continue");
        assert_eq!(out_a, out_b);
        assert!(matches!(
            a.rollback_shard(ShardRollbackRequest {
                request_id: req(),
                chunk: 0,
                tokens: 100
            })
            .await,
            Err(ShardEngineError::RollbackTooLarge {
                requested: 100,
                available: 5
            })
        ));
        assert!(matches!(
            a.rollback_shard(ShardRollbackRequest {
                request_id: req(),
                chunk: 0,
                tokens: 0
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        // Failed rollback did not mutate the session.
        let again_a = a
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![5, 6] },
            })
            .await
            .expect("a continue after failed rollback");
        let again_b = b
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![5, 6] },
            })
            .await
            .expect("b continue");
        assert_eq!(again_a, again_b);
    }

    #[tokio::test]
    async fn prompt_tokens_and_role_validation() {
        let e = engine();
        e.open_shard(open(0, 0, 4)).await.expect("open 0");
        e.open_shard(open(1, 4, 8)).await.expect("open 1");
        let prompt_out: ShardForwardOutput = e
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Prompt { messages: hello() },
            })
            .await
            .expect("prompt");
        assert_eq!(prompt_out.prompt_tokens, Some(2));
        let hidden = prompt_out.hidden.expect("hidden");
        assert_eq!((hidden.rows(), hidden.cols()), (2, 8));
        assert!(prompt_out.logits.is_none());
        let final_out = e
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 1,
                input: ShardForwardInput::Hidden(hidden.clone()),
            })
            .await
            .expect("hidden chain");
        assert_eq!(final_out.prompt_tokens, None);
        let logits = final_out.logits.expect("logits");
        assert_eq!((logits.rows(), logits.cols()), (2, 16));
        assert!(final_out.hidden.is_none());

        let tokens_out = e
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![1, 2] },
            })
            .await
            .expect("tokens");
        assert_eq!(tokens_out.prompt_tokens, None);
        assert!(tokens_out.hidden.is_some());

        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Hidden(hidden.clone()),
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 1,
                input: ShardForwardInput::Prompt { messages: hello() },
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 1,
                input: ShardForwardInput::Tokens { ids: vec![1] },
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        let wrong_cols =
            ActivationTensor::from_f32(1, 4, ActivationEncoding::F32Le, &[0.0; 4]).expect("tensor");
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 1,
                input: ShardForwardInput::Hidden(wrong_cols),
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![16] },
            })
            .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 9,
                input: ShardForwardInput::Tokens { ids: vec![1] },
            })
            .await,
            Err(ShardEngineError::SessionNotFound)
        ));

        // Direct engine callers also enforce the 128-token batch bound.
        let batch_engine = engine();
        batch_engine
            .open_shard(open(0, 0, 1))
            .await
            .expect("open batch");
        let max_ids = vec![0u32; MAX_SHARD_FORWARD_TOKENS as usize];
        let max_out = batch_engine
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: max_ids },
            })
            .await
            .expect("128 ids accepted");
        assert_eq!(max_out.hidden.expect("hidden").rows(), 128);
        let too_many = vec![0u32; MAX_SHARD_FORWARD_TOKENS as usize + 1];
        assert!(matches!(
            batch_engine
                .forward_shard(ShardForwardRequest {
                    request_id: req(),
                    chunk: 0,
                    input: ShardForwardInput::Tokens { ids: too_many },
                })
                .await,
            Err(ShardEngineError::InvalidInput(_))
        ));
    }

    #[tokio::test]
    async fn sequence_cap_single_layer() {
        let e = engine();
        e.open_shard(open(0, 0, 1)).await.expect("open");
        let long_prompt = vec![ChatMessage::new("user", "x ".repeat(4095))];
        let out = e
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Prompt {
                    messages: long_prompt,
                },
            })
            .await
            .expect("4095 prompt");
        assert_eq!(out.prompt_tokens, Some(4095));
        assert_eq!(out.hidden.expect("hidden").rows(), 4095);
        let one = e
            .forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![0] },
            })
            .await
            .expect("4096th token");
        assert_eq!(one.hidden.expect("hidden").rows(), 1);
        assert!(matches!(
            e.forward_shard(ShardForwardRequest {
                request_id: req(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![0] },
            })
            .await,
            Err(ShardEngineError::SequenceTooLong {
                max: 4096,
                got: 4097
            })
        ));
        let too_long = vec![ChatMessage::new("user", "x ".repeat(4097))];
        assert!(matches!(
            reference_tokenize(&too_long),
            Err(crate::EngineError::ContextTooLong {
                max: 4096,
                got: 4097
            })
        ));
    }

    #[tokio::test]
    async fn session_lifecycle_cap_and_ttl() {
        let e = engine();
        assert!(matches!(
            e.open_shard(open(0, 0, 0)).await,
            Err(ShardEngineError::InvalidLayerRange {
                layer_lo: 0,
                layer_hi: 0,
                layers: 8
            })
        ));
        assert!(matches!(
            e.open_shard(open(0, 0, 9)).await,
            Err(ShardEngineError::InvalidLayerRange {
                layer_lo: 0,
                layer_hi: 9,
                layers: 8
            })
        ));
        let mut bad_ctx = open(0, 0, 1);
        bad_ctx.context_tokens = 0;
        assert!(matches!(
            e.open_shard(bad_ctx).await,
            Err(ShardEngineError::InvalidContextTokens)
        ));
        let mut bad_model = open(0, 0, 1);
        bad_model.model.id = "other".to_owned();
        assert!(matches!(
            e.open_shard(bad_model).await,
            Err(ShardEngineError::ModelNotOffered(_))
        ));
        e.open_shard(open(0, 0, 1)).await.expect("open");
        assert!(matches!(
            e.open_shard(open(0, 0, 1)).await,
            Err(ShardEngineError::SessionExists)
        ));
        let clone = e.clone();
        assert_eq!(clone.session_count(), 1);
        e.close_shard(ShardCloseRequest {
            request_id: req(),
            chunk: 0,
        })
        .await
        .expect("close");
        e.close_shard(ShardCloseRequest {
            request_id: req(),
            chunk: 0,
        })
        .await
        .expect("close idempotent");
        assert_eq!(e.session_count(), 0);

        for chunk in 0..REFERENCE_MAX_SESSIONS {
            e.open_shard(open(chunk as u32, 0, 1))
                .await
                .expect("fill cap");
        }
        assert_eq!(e.session_count(), REFERENCE_MAX_SESSIONS);
        assert!(matches!(
            e.open_shard(open(REFERENCE_MAX_SESSIONS as u32, 0, 1))
                .await,
            Err(ShardEngineError::SessionLimit)
        ));
        // Cap check precedes model/range/context validation.
        let mut at_cap_invalid = open(300, 0, 0);
        at_cap_invalid.context_tokens = 0;
        assert!(matches!(
            e.open_shard(at_cap_invalid).await,
            Err(ShardEngineError::SessionLimit)
        ));
        e.close_shard(ShardCloseRequest {
            request_id: req(),
            chunk: 0,
        })
        .await
        .expect("close one");
        // Duplicate key check precedes model/range validation.
        let mut dup_bad_model = open(1, 0, 1);
        dup_bad_model.model.id = "other".to_owned();
        assert!(matches!(
            e.open_shard(dup_bad_model).await,
            Err(ShardEngineError::SessionExists)
        ));
        let dup_bad_range = open(1, 0, 0);
        assert!(matches!(
            e.open_shard(dup_bad_range).await,
            Err(ShardEngineError::SessionExists)
        ));
        e.force_expire_sessions();
        e.open_shard(open(0, 0, 1))
            .await
            .expect("prune expired then open");
        assert_eq!(e.session_count(), 1);
    }

    #[tokio::test]
    async fn engine_generate_stream_matches_generate_and_errors_on_closed() {
        let e = engine();
        let generate = tensornet_core::GenerateRequest {
            request_id: req(),
            model: "other".to_owned(),
            messages: hello(),
            max_tokens: 4,
            context_tokens: 64,
        };
        assert!(matches!(
            e.generate(&generate).await,
            Err(crate::EngineError::ModelNotOffered(_))
        ));
        let request = tensornet_core::GenerateRequest {
            model: REFERENCE_MODEL_ID.to_owned(),
            ..generate
        };
        let whole = e.generate(&request).await.expect("generate");
        assert_eq!(whole.text, "honest peer honest woven");
        assert_eq!(whole.completion_tokens, 4);
        let (tx, mut rx) = mpsc::channel(16);
        let streamed = e
            .generate_stream(&request, tx)
            .await
            .expect("generate_stream");
        assert_eq!(streamed, whole);
        let mut pieces = Vec::new();
        while let Some(piece) = rx.recv().await {
            pieces.push(piece);
        }
        assert_eq!(
            pieces,
            vec![
                "honest".to_owned(),
                " peer".to_owned(),
                " honest".to_owned(),
                " woven".to_owned()
            ]
        );
        assert_eq!(pieces.concat(), streamed.text);

        let (closed_tx, closed_rx) = mpsc::channel(1);
        drop(closed_rx);
        assert!(matches!(
            e.generate_stream(&request, closed_tx).await,
            Err(crate::EngineError::GenerationFailed(message)) if message == "stream consumer closed"
        ));
        let mut bad_max = request.clone();
        bad_max.max_tokens = 0;
        assert!(matches!(
            e.generate(&bad_max).await,
            Err(crate::EngineError::InvalidMaxTokens { max: 4096, got: 0 })
        ));
        let mut bad_ctx = request.clone();
        bad_ctx.max_tokens = 4095;
        assert!(matches!(
            e.generate(&bad_ctx).await,
            Err(crate::EngineError::ContextTooLong {
                max: 4096,
                got: 4097
            })
        ));
    }

    #[tokio::test]
    async fn draft_oracle_equals_greedy_continuation_and_rejects_invalid_or_cap_or_wrong_model() {
        let draft = ReferenceDraftProposer;
        let model = reference_model();
        let proposed = draft
            .propose(&model, &hello(), &[7], 3)
            .await
            .expect("proposal");
        assert_eq!(proposed, vec![4, 7, 0]);
        assert_eq!(
            reference_continue_tokens(&hello(), &[7], 3).expect("continue"),
            proposed
        );
        assert_eq!(
            draft
                .propose(&model, &hello(), &[], 0)
                .await
                .expect("zero count"),
            Vec::<u32>::new()
        );
        let mut other = model.clone();
        other.id = "other".to_owned();
        assert_eq!(
            draft.propose(&other, &hello(), &[], 1).await,
            Err("model is not the reference shard model".to_owned())
        );
        assert!(matches!(
            reference_continue_tokens(&hello(), &[16], 1),
            Err(crate::EngineError::GenerationFailed(message)) if message == "invalid reference token"
        ));
        assert!(draft.propose(&model, &hello(), &[16], 1).await.is_err());
        let long_prompt = vec![ChatMessage::new("user", "x ".repeat(4095))];
        assert!(matches!(
            reference_continue_tokens(&long_prompt, &[], 2),
            Err(crate::EngineError::ContextTooLong {
                max: 4096,
                got: 4097
            })
        ));
        assert!(draft.propose(&model, &long_prompt, &[], 2).await.is_err());
        // count == 0 returns empty after token validation, before the cap.
        assert_eq!(
            reference_continue_tokens(&long_prompt, &[4, 7], 0).expect("zero count"),
            Vec::<u32>::new()
        );
        assert_eq!(
            draft
                .propose(&model, &long_prompt, &[4, 7], 0)
                .await
                .expect("zero draft"),
            Vec::<u32>::new()
        );
    }
}
