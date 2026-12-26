use thiserror::Error;

/// Errors raised by core data validation and encoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CoreError {
    #[error("encoding failed: {0}")]
    Encode(String),
    #[error("decoding failed: {0}")]
    Decode(String),
    #[error("trailing bytes after message: {0}")]
    TrailingBytes(usize),
    #[error("request id must be 1..=128 ASCII bytes")]
    InvalidRequestId,
    #[error("invalid messages: {0}")]
    InvalidMessages(String),
    #[error("invalid model id: {0}")]
    InvalidModelId(String),
    #[error("invalid activation tensor: {0}")]
    InvalidActivation(String),
}
