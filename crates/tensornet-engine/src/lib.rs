#![forbid(unsafe_code)]
//! Inference engine abstraction.
//!
//! The real llama.cpp worker lives in `tensornet-llama` behind this same
//! [`Engine`] trait (M3). [`MockEngine`] remains the deterministic,
//! dependency-free engine for demos and tests, and is honest about its limits
//! (24 output words max, no real weights).

use async_trait::async_trait;
use tensornet_core::{Digest, GenerateRequest, ModelProfile, validate_messages};
use tensornet_crypto::digest_domain;
use thiserror::Error;

/// Largest `max_tokens` the mock engine accepts.
pub const MOCK_MAX_TOKENS: u32 = 256;
/// Mock output never exceeds this many words, regardless of `max_tokens`.
pub const MOCK_OUTPUT_WORDS: u32 = 24;

/// Errors raised by an engine.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EngineError {
    #[error("model is not offered by this engine: {0}")]
    ModelNotOffered(String),
    #[error("max_tokens must be 1..={max}, got {got}")]
    InvalidMaxTokens { max: u32, got: u32 },
    #[error("invalid messages: {0}")]
    InvalidMessages(String),
    #[error("generation failed: {0}")]
    GenerationFailed(String),
}

/// Result of one generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generation {
    pub text: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
}

/// A local inference backend.
#[async_trait]
pub trait Engine: Send + Sync {
    /// Digest of the engine build/weights-loader configuration.
    fn engine_digest(&self) -> Digest;
    /// Models this engine can serve right now.
    fn models(&self) -> Vec<ModelProfile>;
    /// Generates a completion for `request`.
    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError>;
}

/// The single model offered by [`MockEngine`].
#[must_use]
pub fn mock_model() -> ModelProfile {
    ModelProfile {
        id: "mock-tiny".to_owned(),
        digest: digest_domain(b"tensornet.mock-model.v1", b"mock-tiny"),
        layers: 12,
        weights_mb: 128,
        kv_kb_per_token: 4,
    }
}

const WORDS: [&str; 16] = [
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

/// Deterministic engine used for local demos and tests.
#[derive(Clone, Debug)]
pub struct MockEngine {
    models: Vec<ModelProfile>,
    engine_digest: Digest,
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MockEngine {
    /// Creates a mock engine offering [`mock_model`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            models: vec![mock_model()],
            engine_digest: digest_domain(b"tensornet.mock-engine.v1", b"mock-engine"),
        }
    }
}

#[async_trait]
impl Engine for MockEngine {
    fn engine_digest(&self) -> Digest {
        self.engine_digest
    }

    fn models(&self) -> Vec<ModelProfile> {
        self.models.clone()
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        if !self.models.iter().any(|model| model.id == request.model) {
            return Err(EngineError::ModelNotOffered(request.model.clone()));
        }
        if request.max_tokens == 0 || request.max_tokens > MOCK_MAX_TOKENS {
            return Err(EngineError::InvalidMaxTokens {
                max: MOCK_MAX_TOKENS,
                got: request.max_tokens,
            });
        }
        validate_messages(&request.messages)
            .map_err(|err| EngineError::InvalidMessages(err.to_string()))?;

        let mut material = Vec::new();
        for message in &request.messages {
            material.extend_from_slice(message.role.as_bytes());
            material.push(0);
            material.extend_from_slice(message.content.as_bytes());
            material.push(0);
        }
        let seed = digest_domain(b"tensornet.mock-output.v1", &material);
        let count = request.max_tokens.min(MOCK_OUTPUT_WORDS);
        let mut words = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            let word = WORDS[usize::from(seed[index % seed.len()]) % WORDS.len()];
            words.push(word);
        }
        let text = words.join(" ");
        let content_words: usize = request
            .messages
            .iter()
            .map(|message| message.content.split_whitespace().count())
            .sum();
        let prompt_tokens = u32::try_from(content_words).unwrap_or(u32::MAX).max(1);
        Ok(Generation {
            text,
            prompt_tokens,
            completion_tokens: count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{ChatMessage, RequestId};

    fn request(model: &str, prompt: &str, max_tokens: u32) -> GenerateRequest {
        GenerateRequest {
            request_id: RequestId::parse("req-engine").expect("valid id"),
            model: model.to_owned(),
            messages: vec![ChatMessage::new("user", prompt)],
            max_tokens,
            context_tokens: 16,
        }
    }

    #[test]
    fn advertises_one_stable_model() {
        let engine = MockEngine::new();
        let models = engine.models();
        assert_eq!(models, vec![mock_model()]);
        assert_eq!(engine.engine_digest(), MockEngine::new().engine_digest());
        assert_eq!(models[0].id, "mock-tiny");
        assert_eq!(models[0].layers, 12);
    }

    #[tokio::test]
    async fn output_is_deterministic_and_bounded() {
        let engine = MockEngine::new();
        let first = engine
            .generate(&request("mock-tiny", "hello tensornet", 64))
            .await
            .expect("generate");
        let second = engine
            .generate(&request("mock-tiny", "hello tensornet", 64))
            .await
            .expect("generate");
        assert_eq!(first, second);
        assert_eq!(first.completion_tokens, MOCK_OUTPUT_WORDS);
        assert_eq!(
            first.text.split_whitespace().count(),
            MOCK_OUTPUT_WORDS as usize
        );
        assert_eq!(first.prompt_tokens, 2);

        let short = engine
            .generate(&request("mock-tiny", "hello tensornet", 5))
            .await
            .expect("generate");
        assert_eq!(short.completion_tokens, 5);
        assert_eq!(short.text.split_whitespace().count(), 5);
        assert_ne!(first.text, short.text);
    }

    #[tokio::test]
    async fn different_prompts_produce_different_outputs() {
        let engine = MockEngine::new();
        let first = engine
            .generate(&request("mock-tiny", "first prompt", 12))
            .await
            .expect("generate");
        let second = engine
            .generate(&request("mock-tiny", "second prompt", 12))
            .await
            .expect("generate");
        assert_ne!(first.text, second.text);

        let role_changed = engine
            .generate(&GenerateRequest {
                request_id: RequestId::parse("req-engine").expect("valid id"),
                model: "mock-tiny".to_owned(),
                messages: vec![ChatMessage::new("system", "first prompt")],
                max_tokens: 12,
                context_tokens: 16,
            })
            .await
            .expect("generate");
        assert_ne!(first.text, role_changed.text);
    }

    #[tokio::test]
    async fn rejects_bad_requests() {
        let engine = MockEngine::new();
        assert_eq!(
            engine.generate(&request("other-model", "hi", 8)).await,
            Err(EngineError::ModelNotOffered("other-model".to_owned()))
        );
        assert_eq!(
            engine.generate(&request("mock-tiny", "hi", 0)).await,
            Err(EngineError::InvalidMaxTokens {
                max: MOCK_MAX_TOKENS,
                got: 0
            })
        );
        assert_eq!(
            engine
                .generate(&request("mock-tiny", "hi", MOCK_MAX_TOKENS + 1))
                .await,
            Err(EngineError::InvalidMaxTokens {
                max: MOCK_MAX_TOKENS,
                got: MOCK_MAX_TOKENS + 1
            })
        );
        let mut empty = request("mock-tiny", "hi", 8);
        empty.messages.clear();
        assert!(matches!(
            engine.generate(&empty).await,
            Err(EngineError::InvalidMessages(_))
        ));
    }
}
