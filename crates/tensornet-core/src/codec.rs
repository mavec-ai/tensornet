use serde::{Serialize, de::DeserializeOwned};

use crate::error::CoreError;

/// Encodes a value with postcard (deterministic, schema-versioned).
///
/// # Errors
///
/// Returns [`CoreError::Encode`] if serialization fails.
pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, CoreError> {
    postcard::to_allocvec(value).map_err(|err| CoreError::Encode(err.to_string()))
}

/// Decodes a complete message; trailing bytes are rejected so two different
/// byte strings cannot decode to the same signed payload.
///
/// # Errors
///
/// Returns [`CoreError::Decode`] for malformed input or
/// [`CoreError::TrailingBytes`] when unconsumed bytes remain.
pub fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, CoreError> {
    let (value, rest) =
        postcard::take_from_bytes::<T>(bytes).map_err(|err| CoreError::Decode(err.to_string()))?;
    if !rest.is_empty() {
        return Err(CoreError::TrailingBytes(rest.len()));
    }
    Ok(value)
}
