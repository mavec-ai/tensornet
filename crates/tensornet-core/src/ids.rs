use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use crate::error::CoreError;

/// Length of a BLAKE3 digest in bytes.
pub const DIGEST_LEN: usize = 32;

/// BLAKE3 digest (32 bytes).
pub type Digest = [u8; DIGEST_LEN];

/// Ed25519 public key identifying a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId([u8; 32]);

impl NodeId {
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[must_use]
    pub fn from_slice(bytes: &[u8]) -> Option<Self> {
        let array: [u8; 32] = bytes.try_into().ok()?;
        Some(Self(array))
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&hex::encode(self.0))
    }
}

/// Opaque request identifier: 1..=128 ASCII bytes.
///
/// Deserialization is validating: an encoded empty, overlong, or non-ASCII
/// request id is rejected instead of producing an invalid value.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub struct RequestId(String);

impl<'de> Deserialize<'de> for RequestId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        Self::parse(value).map_err(serde::de::Error::custom)
    }
}

impl RequestId {
    /// Parses a request id, validating length and ASCII.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidRequestId`] when the value is empty,
    /// longer than 128 bytes, or contains non-ASCII bytes.
    pub fn parse(value: impl Into<String>) -> Result<Self, CoreError> {
        let request_id = Self(value.into());
        request_id.validate()?;
        Ok(request_id)
    }

    /// Re-checks the 1..=128 ASCII byte invariant.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidRequestId`] when the value is empty,
    /// longer than 128 bytes, or contains non-ASCII bytes.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.0.is_empty() || self.0.len() > 128 || !self.0.is_ascii() {
            return Err(CoreError::InvalidRequestId);
        }
        Ok(())
    }

    #[must_use]
    pub fn new_random() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
