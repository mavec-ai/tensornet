//! Signed self-revocations of node identities.
//!
//! A revocation is a permanent statement, signed by the node's own Ed25519
//! identity under `tensornet.revocation.v1`, that the key must no longer be
//! used for manifests or inference. Revocations are independent of manifest
//! TTLs and are distributed through the directory gossip protocol.

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_crypto::Identity;
use thiserror::Error;

use crate::manifest::MAX_MANIFEST_CLOCK_SKEW_MS;

/// Current revocation schema version.
pub const REVOCATION_SCHEMA_V1: u16 = 1;
/// Domain separator for self-revocation signatures.
pub const REVOCATION_SIGNING_DOMAIN: &[u8] = b"tensornet.revocation.v1";
/// Maximum tolerated clock skew for a revocation issued in the future.
pub const MAX_REVOCATION_CLOCK_SKEW_MS: u64 = MAX_MANIFEST_CLOCK_SKEW_MS;

/// Why a node identity was revoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RevocationReason {
    /// The node was decommissioned.
    Retired,
    /// The key is believed compromised.
    Compromised,
    /// The key was replaced by a newer identity (key rotation).
    Superseded,
}

impl RevocationReason {
    /// Stable lowercase label for logs and CLI output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Retired => "retired",
            Self::Compromised => "compromised",
            Self::Superseded => "superseded",
        }
    }
}

impl std::fmt::Display for RevocationReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Signed body of a self-revocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Revocation {
    pub schema: u16,
    /// Identity being revoked; must also be the signing identity.
    pub node_id: NodeId,
    pub issued_unix_ms: u64,
    pub reason: RevocationReason,
}

/// Self-revocation plus its Ed25519 signature by `revocation.node_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedRevocation {
    pub revocation: Revocation,
    pub signature: Vec<u8>,
}

/// Errors from revocation validation, signing, and verification.
#[derive(Debug, Error)]
pub enum RevocationError {
    #[error("unsupported revocation schema {0} (expected {REVOCATION_SCHEMA_V1})")]
    Schema(u16),
    #[error("revocation node id does not match the signing identity")]
    NodeIdMismatch,
    #[error("revocation issued_unix_ms must be positive")]
    InvalidIssued,
    #[error("revocation issued in the future at {issued} (now {now})")]
    NotYetValid { now: u64, issued: u64 },
    #[error("revocation signature must be 64 bytes, got {0}")]
    InvalidSignatureLength(usize),
    #[error("invalid revocation signature")]
    InvalidSignature,
    #[error("revocation encoding failed: {0}")]
    Encode(String),
    #[error("system clock is before the unix epoch: {0}")]
    Clock(String),
    #[error("directory cache persistence error: {0}")]
    Persistence(String),
}

impl RevocationError {
    /// Whether this error is a directory-cache persistence failure.
    #[must_use]
    pub fn is_persistence(&self) -> bool {
        matches!(self, Self::Persistence(_))
    }
}

fn signing_message(revocation: &Revocation) -> Result<Vec<u8>, RevocationError> {
    let encoded =
        codec::encode(revocation).map_err(|err| RevocationError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(REVOCATION_SIGNING_DOMAIN.len() + encoded.len());
    message.extend_from_slice(REVOCATION_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

impl Revocation {
    /// Validates schema and structural fields.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationError::Schema`] or [`RevocationError::InvalidIssued`].
    pub fn validate(&self) -> Result<(), RevocationError> {
        if self.schema != REVOCATION_SCHEMA_V1 {
            return Err(RevocationError::Schema(self.schema));
        }
        if self.issued_unix_ms == 0 {
            return Err(RevocationError::InvalidIssued);
        }
        Ok(())
    }
}

impl SignedRevocation {
    /// Validates and signs `revocation` with `identity`.
    ///
    /// Only self-revocations are accepted: `revocation.node_id` must equal
    /// `identity.node_id()`.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationError::NodeIdMismatch`] for a foreign subject,
    /// [`RevocationError::InvalidIssued`]/[`RevocationError::Schema`] for
    /// invalid fields, or an encoding error.
    pub fn sign(identity: &Identity, revocation: Revocation) -> Result<Self, RevocationError> {
        if revocation.node_id != identity.node_id() {
            return Err(RevocationError::NodeIdMismatch);
        }
        revocation.validate()?;
        let message = signing_message(&revocation)?;
        let signature = identity.sign(&message).to_vec();
        Ok(Self {
            revocation,
            signature,
        })
    }

    /// Validates structure, clock skew, and the Ed25519 signature at
    /// `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationError`] for invalid fields, a future-dated
    /// revocation, or a bad signature. Revocations do not expire.
    pub fn verify_at(&self, now_unix_ms: u64) -> Result<(), RevocationError> {
        self.revocation.validate()?;
        if self.revocation.issued_unix_ms > now_unix_ms.saturating_add(MAX_REVOCATION_CLOCK_SKEW_MS)
        {
            return Err(RevocationError::NotYetValid {
                now: now_unix_ms,
                issued: self.revocation.issued_unix_ms,
            });
        }
        if self.signature.len() != 64 {
            return Err(RevocationError::InvalidSignatureLength(
                self.signature.len(),
            ));
        }
        let message = signing_message(&self.revocation)?;
        Identity::verify(&self.revocation.node_id, &message, &self.signature)
            .map_err(|_| RevocationError::InvalidSignature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_800_000_000_000;

    fn revocation(identity: &Identity) -> Revocation {
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: identity.node_id(),
            issued_unix_ms: NOW,
            reason: RevocationReason::Retired,
        }
    }

    fn signed(identity: &Identity) -> SignedRevocation {
        SignedRevocation::sign(identity, revocation(identity)).expect("sign revocation")
    }

    #[test]
    fn signs_and_verifies_deterministically() {
        let identity = Identity::from_seed([11u8; 32]);
        let first = signed(&identity);
        let second = signed(&identity);
        assert_eq!(first, second, "Ed25519 signatures must be deterministic");
        assert_eq!(first.signature.len(), 64);
        first.verify_at(NOW).expect("valid at issue");
        first
            .verify_at(NOW + 10_000_000)
            .expect("revocations do not expire");
        let bytes = codec::encode(&first).expect("encode");
        let decoded: SignedRevocation = codec::decode(&bytes).expect("decode");
        assert_eq!(decoded, first);
        decoded.verify_at(NOW).expect("verified after roundtrip");
    }

    #[test]
    fn sign_rejects_foreign_subject_and_invalid_fields() {
        let signer = Identity::from_seed([11u8; 32]);
        let other = Identity::from_seed([12u8; 32]);
        let mut foreign = revocation(&signer);
        foreign.node_id = other.node_id();
        assert!(matches!(
            SignedRevocation::sign(&signer, foreign),
            Err(RevocationError::NodeIdMismatch)
        ));
        let mut bad_schema = revocation(&signer);
        bad_schema.schema = 2;
        assert!(matches!(
            SignedRevocation::sign(&signer, bad_schema),
            Err(RevocationError::Schema(2))
        ));
        let mut zero_issued = revocation(&signer);
        zero_issued.issued_unix_ms = 0;
        assert!(matches!(
            SignedRevocation::sign(&signer, zero_issued),
            Err(RevocationError::InvalidIssued)
        ));
    }

    #[test]
    fn tampered_fields_and_foreign_signatures_are_rejected() {
        let identity = Identity::from_seed([11u8; 32]);
        let base = signed(&identity);
        type Mutation = Box<dyn Fn(&mut Revocation)>;
        let mutations: Vec<(&str, Mutation)> = vec![
            ("node_id", Box::new(|r| r.node_id = NodeId::new([99u8; 32]))),
            ("schema", Box::new(|r| r.schema = 2)),
            ("issued", Box::new(|r| r.issued_unix_ms += 1)),
            (
                "reason",
                Box::new(|r| r.reason = RevocationReason::Compromised),
            ),
        ];
        for (name, mutate) in mutations {
            let mut tampered = base.clone();
            mutate(&mut tampered.revocation);
            assert!(
                matches!(
                    tampered.verify_at(NOW),
                    Err(RevocationError::InvalidSignature) | Err(RevocationError::Schema(2))
                ),
                "tampered {name} must fail verification"
            );
        }
        let other = Identity::from_seed([12u8; 32]);
        let message = signing_message(&base.revocation).expect("message");
        let foreign = SignedRevocation {
            revocation: base.revocation.clone(),
            signature: other.sign(&message).to_vec(),
        };
        assert!(matches!(
            foreign.verify_at(NOW),
            Err(RevocationError::InvalidSignature)
        ));
        let mut truncated = base;
        truncated.signature.pop();
        assert!(matches!(
            truncated.verify_at(NOW),
            Err(RevocationError::InvalidSignatureLength(63))
        ));
    }

    #[test]
    fn future_skew_is_rejected_at_boundary() {
        let identity = Identity::from_seed([11u8; 32]);
        let mut body = revocation(&identity);
        body.issued_unix_ms = NOW + MAX_REVOCATION_CLOCK_SKEW_MS;
        let at_boundary = SignedRevocation::sign(&identity, body).expect("sign");
        at_boundary.verify_at(NOW).expect("within skew");
        let mut too_future = revocation(&identity);
        too_future.issued_unix_ms = NOW + MAX_REVOCATION_CLOCK_SKEW_MS + 1;
        let too_future = SignedRevocation::sign(&identity, too_future).expect("sign");
        assert!(matches!(
            too_future.verify_at(NOW),
            Err(RevocationError::NotYetValid { .. })
        ));
    }
}
