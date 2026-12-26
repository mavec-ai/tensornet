//! Shared pure-data shard inference I/O types and wire-shape validation.

use serde::{Deserialize, Serialize};

use crate::{ActivationTensor, ChatMessage, CoreError, validate_messages};

/// Maximum token ids accepted in one batched shard forward input.
pub const MAX_SHARD_FORWARD_TOKENS: u32 = 128;
/// Maximum token count accepted in one shard KV rollback request.
pub const MAX_SHARD_ROLLBACK_TOKENS: u32 = 128;

/// Input to one shard forward call: prompt messages (stage 0 prefill), raw
/// token ids (stage 0 decode), or hidden states (non-zero stages).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardForwardInput {
    /// Prompt messages for the first prefill on stage 0.
    Prompt {
        /// Validated chat messages.
        messages: Vec<ChatMessage>,
    },
    /// Batched token ids for stage 0 decode.
    Tokens {
        /// Token ids (`1..=MAX_SHARD_FORWARD_TOKENS`).
        ids: Vec<u32>,
    },
    /// Hidden-state rows from the previous stage.
    Hidden(ActivationTensor),
}

impl ShardForwardInput {
    /// Validates wire-visible invariants for this input.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidMessages`] or [`CoreError::InvalidActivation`]
    /// when the input violates message, token-count or tensor invariants.
    pub fn validate_wire(&self) -> Result<(), CoreError> {
        match self {
            Self::Prompt { messages } => validate_messages(messages),
            Self::Tokens { ids } => {
                if ids.is_empty() || ids.len() > MAX_SHARD_FORWARD_TOKENS as usize {
                    return Err(CoreError::InvalidActivation(format!(
                        "forward tokens must contain 1..={MAX_SHARD_FORWARD_TOKENS} ids, got {}",
                        ids.len()
                    )));
                }
                Ok(())
            }
            Self::Hidden(tensor) => tensor.validate(),
        }
    }
}

/// Output of one shard forward call: hidden rows for non-final stages or
/// logits rows for the final stage, plus prompt token count for prompt prefill.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardForwardOutput {
    /// Hidden states (non-final stage).
    pub hidden: Option<ActivationTensor>,
    /// Logits (final stage).
    pub logits: Option<ActivationTensor>,
    /// Prompt token count (prompt prefill only).
    pub prompt_tokens: Option<u32>,
}

impl ShardForwardOutput {
    /// Validates wire-visible invariants: exactly one tensor present, tensor
    /// invariants hold, and `prompt_tokens` (when present) is nonzero.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidActivation`] when the shape is invalid.
    pub fn validate_wire(&self) -> Result<(), CoreError> {
        match (&self.hidden, &self.logits) {
            (Some(tensor), None) | (None, Some(tensor)) => tensor.validate()?,
            _ => {
                return Err(CoreError::InvalidActivation(
                    "forward output must contain exactly one of hidden or logits".to_owned(),
                ));
            }
        }
        if self.prompt_tokens == Some(0) {
            return Err(CoreError::InvalidActivation(
                "prompt_tokens must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ActivationEncoding, ActivationTensor, ChatMessage};

    fn hidden() -> ActivationTensor {
        ActivationTensor::from_f32(1, 8, ActivationEncoding::F32Le, &[0.0; 8]).expect("tensor")
    }

    #[test]
    fn forward_input_validation() {
        assert!(
            ShardForwardInput::Prompt {
                messages: vec![ChatMessage::new("user", "hi")]
            }
            .validate_wire()
            .is_ok()
        );
        assert!(
            ShardForwardInput::Prompt { messages: vec![] }
                .validate_wire()
                .is_err()
        );
        assert!(
            ShardForwardInput::Tokens { ids: vec![] }
                .validate_wire()
                .is_err()
        );
        let max_ids = vec![1u32; MAX_SHARD_FORWARD_TOKENS as usize];
        assert!(
            ShardForwardInput::Tokens { ids: max_ids }
                .validate_wire()
                .is_ok()
        );
        let too_many = vec![1u32; MAX_SHARD_FORWARD_TOKENS as usize + 1];
        assert!(
            ShardForwardInput::Tokens { ids: too_many }
                .validate_wire()
                .is_err()
        );
        assert!(ShardForwardInput::Hidden(hidden()).validate_wire().is_ok());
        assert_eq!(MAX_SHARD_FORWARD_TOKENS, 128);
        assert_eq!(MAX_SHARD_ROLLBACK_TOKENS, 128);
    }

    #[test]
    fn forward_output_validation() {
        let ok_hidden = ShardForwardOutput {
            hidden: Some(hidden()),
            logits: None,
            prompt_tokens: None,
        };
        assert!(ok_hidden.validate_wire().is_ok());
        let ok_logits = ShardForwardOutput {
            hidden: None,
            logits: Some(hidden()),
            prompt_tokens: Some(3),
        };
        assert!(ok_logits.validate_wire().is_ok());
        let both = ShardForwardOutput {
            hidden: Some(hidden()),
            logits: Some(hidden()),
            prompt_tokens: None,
        };
        assert!(both.validate_wire().is_err());
        let neither = ShardForwardOutput {
            hidden: None,
            logits: None,
            prompt_tokens: None,
        };
        assert!(neither.validate_wire().is_err());
        let zero_prompt = ShardForwardOutput {
            hidden: Some(hidden()),
            logits: None,
            prompt_tokens: Some(0),
        };
        assert!(zero_prompt.validate_wire().is_err());
    }
}
