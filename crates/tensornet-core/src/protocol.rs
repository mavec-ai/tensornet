use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::ids::RequestId;

/// Maximum accepted role length in bytes.
pub const MAX_ROLE_BYTES: usize = 64;
/// Maximum number of messages in one chat request.
pub const MAX_MESSAGES: usize = 64;
/// Maximum content length of a single message in bytes.
pub const MAX_MESSAGE_CONTENT_BYTES: usize = 256 * 1024;
/// Maximum total content length across all messages in one request, in bytes.
pub const MAX_TOTAL_CONTENT_BYTES: usize = 1024 * 1024;
/// Maximum model id length in bytes.
pub const MAX_MODEL_ID_BYTES: usize = 64;

/// Validates a model identifier: 1..=64 ASCII bytes of `[A-Za-z0-9._-]`.
///
/// # Errors
///
/// Returns [`CoreError::InvalidModelId`] when the id is empty, too long, or
/// contains disallowed characters.
pub fn validate_model_id(model_id: &str) -> Result<(), CoreError> {
    if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
        return Err(CoreError::InvalidModelId(format!(
            "model id must be 1..={MAX_MODEL_ID_BYTES} bytes"
        )));
    }
    if !model_id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(CoreError::InvalidModelId(format!(
            "model id has disallowed characters: {model_id:?}"
        )));
    }
    Ok(())
}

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
/// Rules: 1..=64 messages; every role is 1..=64 ASCII bytes and not blank;
/// every content is not blank and at most 256 KiB; total content is at most
/// 1 MiB. Applied at the gateway, coordinator, worker, engine, and wire
/// boundaries so malicious peers cannot bypass it.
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
    if messages.len() > MAX_MESSAGES {
        return Err(CoreError::InvalidMessages(format!(
            "messages must contain at most {MAX_MESSAGES} entries, got {}",
            messages.len()
        )));
    }
    let mut total_content_bytes = 0usize;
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
        if message.content.len() > MAX_MESSAGE_CONTENT_BYTES {
            return Err(CoreError::InvalidMessages(format!(
                "messages[{index}].content exceeds {MAX_MESSAGE_CONTENT_BYTES} bytes"
            )));
        }
        total_content_bytes = total_content_bytes
            .checked_add(message.content.len())
            .ok_or_else(|| {
                CoreError::InvalidMessages("total message content size overflow".to_owned())
            })?;
        if total_content_bytes > MAX_TOTAL_CONTENT_BYTES {
            return Err(CoreError::InvalidMessages(format!(
                "total message content exceeds {MAX_TOTAL_CONTENT_BYTES} bytes"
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
