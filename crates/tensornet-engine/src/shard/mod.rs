//! Layer-sharded inference engine contract and reference implementation.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tensornet_core::{ChatMessage, Digest, ModelProfile, RequestId};
use thiserror::Error;

pub mod reference;

pub use reference::*;
pub use tensornet_core::{ShardForwardInput, ShardForwardOutput};

/// Configuration to open one shard session on a worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardOpenConfig {
    /// Request id bound to the session and eventual receipt.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Model profile hosted for this session.
    pub model: ModelProfile,
    /// First model layer (inclusive).
    pub layer_lo: u32,
    /// One past the last model layer (exclusive).
    pub layer_hi: u32,
    /// Context-token reservation hint.
    pub context_tokens: u32,
}

/// One shard forward request for an open session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardForwardRequest {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Prompt messages, token ids or hidden states.
    pub input: ShardForwardInput,
}

/// KV rollback request for an open session (speculative verification).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRollbackRequest {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Number of most recent token entries to discard.
    pub tokens: u32,
}

/// Close and release one shard session (idempotent).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardCloseRequest {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
}

/// Errors raised by a shard engine implementation.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ShardEngineError {
    /// Engine does not offer the requested model profile.
    #[error("model is not offered by this engine: {0}")]
    ModelNotOffered(String),
    /// Layer range is empty, inverted or exceeds model layers.
    #[error("invalid shard layer range {layer_lo}..{layer_hi} for model with {layers} layers")]
    InvalidLayerRange {
        /// Inclusive lower layer.
        layer_lo: u32,
        /// Exclusive upper layer.
        layer_hi: u32,
        /// Model layer count.
        layers: u32,
    },
    /// Context reservation hint was zero.
    #[error("context_tokens must be at least 1")]
    InvalidContextTokens,
    /// A session with the same `(request_id, chunk)` already exists.
    #[error("shard session already exists")]
    SessionExists,
    /// No session exists for `(request_id, chunk)`.
    #[error("shard session not found")]
    SessionNotFound,
    /// Session capacity is exhausted.
    #[error("too many active shard sessions")]
    SessionLimit,
    /// Sequence length would exceed the engine cap.
    #[error("sequence length {got} exceeds maximum {max}")]
    SequenceTooLong {
        /// Maximum allowed sequence positions.
        max: u32,
        /// Requested total positions.
        got: u32,
    },
    /// Input violates stage role, token or tensor rules.
    #[error("invalid shard input: {0}")]
    InvalidInput(String),
    /// Rollback asked for more tokens than the KV cache holds.
    #[error("rollback of {requested} tokens exceeds available {available}")]
    RollbackTooLarge {
        /// Requested rollback tokens.
        requested: u32,
        /// Current KV length.
        available: u32,
    },
}

/// Layer-shard engine contract with per-session KV state.
///
/// Cancellation contract: dropping a future before completion must either leave
/// no observable KV/transcript state change or poison the session until Close.
#[async_trait]
pub trait ShardEngine: Send + Sync {
    /// Digest of the shard engine implementation/configuration.
    fn engine_digest(&self) -> Digest;
    /// Models this shard engine can serve.
    fn models(&self) -> Vec<ModelProfile>;
    /// Opens a shard session for a contiguous layer range.
    async fn open_shard(&self, config: ShardOpenConfig) -> Result<(), ShardEngineError>;
    /// Runs one forward batch through the shard's layers.
    async fn forward_shard(
        &self,
        request: ShardForwardRequest,
    ) -> Result<ShardForwardOutput, ShardEngineError>;
    /// Truncates the most recent KV entries after rejected speculative tokens.
    async fn rollback_shard(&self, request: ShardRollbackRequest) -> Result<(), ShardEngineError>;
    /// Closes and releases a shard session (idempotent).
    async fn close_shard(&self, request: ShardCloseRequest) -> Result<(), ShardEngineError>;
}

/// Speculative draft proposer used by the ring coordinator.
#[async_trait]
pub trait DraftProposer: Send + Sync {
    /// Proposes exactly `count` next token ids after `generated` for `model`.
    async fn propose(
        &self,
        model: &ModelProfile,
        messages: &[ChatMessage],
        generated: &[u32],
        count: usize,
    ) -> Result<Vec<u32>, String>;
}
