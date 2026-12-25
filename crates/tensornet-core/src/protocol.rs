use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::ids::RequestId;

/// Maximum accepted role length in bytes.
pub const MAX_ROLE_BYTES: usize = 64;

/// One chat message (OpenAI-style roles: `system`, `user`, `assistant`, `tool`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    #[must_use]
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

/// Validates a chat message list.
///
/// Rules: at least one message; every role is 1..=64 ASCII bytes and not
/// blank; every content is not blank. Applied at the gateway, coordinator,
/// worker, and engine boundaries so malicious peers cannot bypass it.
///
/// # Errors
///
/// Returns [`CoreError::InvalidMessages`] naming the first offending field.
pub fn validate_messages(messages: &[ChatMessage]) -> Result<(), CoreError> {
    if messages.is_empty() {
        return Err(CoreError::InvalidMessages(
            "messages must not be empty".to_owned(),
        ));
    }
    for (index, message) in messages.iter().enumerate() {
        if message.role.trim().is_empty() {
            return Err(CoreError::InvalidMessages(format!(
                "messages[{index}].role must not be empty"
            )));
        }
        if message.role.len() > MAX_ROLE_BYTES || !message.role.is_ascii() {
            return Err(CoreError::InvalidMessages(format!(
                "messages[{index}].role must be 1..={MAX_ROLE_BYTES} ASCII bytes"
            )));
        }
        if message.content.trim().is_empty() {
            return Err(CoreError::InvalidMessages(format!(
                "messages[{index}].content must not be empty"
            )));
        }
    }
    Ok(())
}

/// Request from a coordinator to an engine / worker.
///
/// `context_tokens` is the coordinator's estimate of the KV-cache footprint
/// needed for `messages`; the scheduler uses it to decide whether a node fits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub request_id: RequestId,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub context_tokens: u32,
}
