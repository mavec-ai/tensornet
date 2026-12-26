//! Signed, time-bounded node manifests.
//!
//! A node manifest advertises a node's device capacity, models, and engine
//! digest. It is signed by the node's Ed25519 identity under
//! `tensornet.manifest.v1` and carries a bounded validity window so stale or
//! injected directory entries cannot be used indefinitely.

use std::collections::BTreeSet;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tensornet_core::{DeviceProfile, Digest, ModelProfile, NodeId, codec, validate_model_id};
use tensornet_crypto::Identity;
use thiserror::Error;

/// Current node manifest schema version.
pub const MANIFEST_SCHEMA_V1: u16 = 1;
/// Domain separator for manifest signatures.
pub const MANIFEST_SIGNING_DOMAIN: &[u8] = b"tensornet.manifest.v1";
/// Default manifest validity window (24 hours).
pub const DEFAULT_MANIFEST_TTL_MS: u64 = 24 * 60 * 60 * 1000;
/// Maximum manifest validity window (7 days).
pub const MAX_MANIFEST_TTL_MS: u64 = 7 * 24 * 60 * 60 * 1000;
/// Maximum tolerated clock skew for a manifest issued in the future (5 min).
pub const MAX_MANIFEST_CLOCK_SKEW_MS: u64 = 5 * 60 * 1000;

/// Errors from manifest validation, signing, verification, and time checks.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("unsupported manifest schema {0} (expected {MANIFEST_SCHEMA_V1})")]
    Schema(u16),
    #[error("manifest node id does not match the signing identity")]
    NodeIdMismatch,
    #[error("invalid device profile: {0}")]
    InvalidDevice(String),
    #[error("manifest must advertise at least one model")]
    NoModels,
    #[error("invalid model entry: {0}")]
    InvalidModel(String),
    #[error("duplicate model id in manifest: {0}")]
    DuplicateModel(String),
    #[error("invalid manifest validity window: {0}")]
    InvalidValidity(String),
    #[error("manifest expired at {expires} (now {now})")]
    Expired { now: u64, expires: u64 },
    #[error("manifest issued in the future at {issued} (now {now})")]
    NotYetValid { now: u64, issued: u64 },
    #[error("manifest signature must be 64 bytes, got {0}")]
    InvalidSignatureLength(usize),
    #[error("invalid manifest signature")]
    InvalidSignature,
    #[error("manifest encoding failed: {0}")]
    Encode(String),
    #[error("system clock is before the unix epoch: {0}")]
    Clock(String),
    #[error("directory cache persistence error: {0}")]
    Persistence(String),
}

impl ManifestError {
    /// Whether this error is a directory-cache persistence failure.
    #[must_use]
    pub fn is_persistence(&self) -> bool {
        matches!(self, Self::Persistence(_))
    }
}

/// Signed body of a node manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeManifest {
    pub schema: u16,
    pub node_id: NodeId,
    pub device: DeviceProfile,
    pub models: Vec<ModelProfile>,
    pub engine_digest: Digest,
    pub issued_unix_ms: u64,
    pub expires_unix_ms: u64,
}

/// Node manifest plus its Ed25519 signature by `manifest.node_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedNodeManifest {
    pub manifest: NodeManifest,
    pub signature: Vec<u8>,
}

/// Current wall-clock time in Unix milliseconds.
///
/// # Errors
///
/// Returns [`ManifestError::Clock`] when the system clock is before the Unix
/// epoch.
pub fn unix_ms_now() -> Result<u64, ManifestError> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|err| ManifestError::Clock(err.to_string()))?;
    Ok(u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
}

fn signing_message(manifest: &NodeManifest) -> Result<Vec<u8>, ManifestError> {
    let encoded = codec::encode(manifest).map_err(|err| ManifestError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(MANIFEST_SIGNING_DOMAIN.len() + encoded.len());
    message.extend_from_slice(MANIFEST_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

impl NodeManifest {
    /// Validates schema, device, models, and the validity window.
    ///
    /// Time relative to "now" is checked by
    /// [`SignedNodeManifest::verify_at`].
    ///
    /// # Errors
    ///
    /// Returns a [`ManifestError`] describing the first invalid field.
    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.schema != MANIFEST_SCHEMA_V1 {
            return Err(ManifestError::Schema(self.schema));
        }
        if self.device.memory_mb == 0 {
            return Err(ManifestError::InvalidDevice(
                "memory_mb must be positive".to_owned(),
            ));
        }
        if self.device.reserve_mb >= self.device.memory_mb {
            return Err(ManifestError::InvalidDevice(
                "reserve_mb must be smaller than memory_mb".to_owned(),
            ));
        }
        if self.models.is_empty() {
            return Err(ManifestError::NoModels);
        }
        let mut seen = BTreeSet::new();
        for model in &self.models {
            validate_model_id(&model.id)
                .map_err(|err| ManifestError::InvalidModel(err.to_string()))?;
            if model.layers == 0 {
                return Err(ManifestError::InvalidModel(format!(
                    "model {} has zero layers",
                    model.id
                )));
            }
            if model.weights_mb == 0 {
                return Err(ManifestError::InvalidModel(format!(
                    "model {} has zero weights_mb",
                    model.id
                )));
            }
            if model.kv_kb_per_token == 0 {
                return Err(ManifestError::InvalidModel(format!(
                    "model {} has zero kv_kb_per_token",
                    model.id
                )));
            }
            if !seen.insert(model.id.as_str()) {
                return Err(ManifestError::DuplicateModel(model.id.clone()));
            }
        }
        if self.issued_unix_ms == 0 {
            return Err(ManifestError::InvalidValidity(
                "issued_unix_ms must be positive".to_owned(),
            ));
        }
        if self.expires_unix_ms <= self.issued_unix_ms {
            return Err(ManifestError::InvalidValidity(
                "expires_unix_ms must be after issued_unix_ms".to_owned(),
            ));
        }
        let ttl = self.expires_unix_ms - self.issued_unix_ms;
        if ttl > MAX_MANIFEST_TTL_MS {
            return Err(ManifestError::InvalidValidity(format!(
                "validity window {ttl} ms exceeds maximum {MAX_MANIFEST_TTL_MS} ms"
            )));
        }
        Ok(())
    }
}

impl SignedNodeManifest {
    /// Validates and signs `manifest` with `identity`.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError::NodeIdMismatch`] if `manifest.node_id` is not
    /// `identity.node_id()`, or a validation/encoding error.
    pub fn sign(identity: &Identity, manifest: NodeManifest) -> Result<Self, ManifestError> {
        if manifest.node_id != identity.node_id() {
            return Err(ManifestError::NodeIdMismatch);
        }
        manifest.validate()?;
        let message = signing_message(&manifest)?;
        let signature = identity.sign(&message).to_vec();
        Ok(Self {
            manifest,
            signature,
        })
    }

    /// Verifies structure and the Ed25519 signature without time checks.
    ///
    /// # Errors
    ///
    /// Returns a [`ManifestError`] for invalid fields, signature length, or a
    /// bad signature.
    pub fn verify_signature(&self) -> Result<(), ManifestError> {
        self.manifest.validate()?;
        if self.signature.len() != 64 {
            return Err(ManifestError::InvalidSignatureLength(self.signature.len()));
        }
        let message = signing_message(&self.manifest)?;
        Identity::verify(&self.manifest.node_id, &message, &self.signature)
            .map_err(|_| ManifestError::InvalidSignature)
    }

    /// Verifies structure, validity window at `now_unix_ms`, and signature.
    ///
    /// # Errors
    ///
    /// Returns a [`ManifestError`] for invalid fields, an expired or
    /// future-dated manifest, or a bad signature.
    pub fn verify_at(&self, now_unix_ms: u64) -> Result<(), ManifestError> {
        self.manifest.validate()?;
        if now_unix_ms > self.manifest.expires_unix_ms {
            return Err(ManifestError::Expired {
                now: now_unix_ms,
                expires: self.manifest.expires_unix_ms,
            });
        }
        if self.manifest.issued_unix_ms > now_unix_ms.saturating_add(MAX_MANIFEST_CLOCK_SKEW_MS) {
            return Err(ManifestError::NotYetValid {
                now: now_unix_ms,
                issued: self.manifest.issued_unix_ms,
            });
        }
        if self.signature.len() != 64 {
            return Err(ManifestError::InvalidSignatureLength(self.signature.len()));
        }
        let message = signing_message(&self.manifest)?;
        Identity::verify(&self.manifest.node_id, &message, &self.signature)
            .map_err(|_| ManifestError::InvalidSignature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{DeviceKind, codec};

    const NOW: u64 = 1_800_000_000_000;

    type Mutation = Box<dyn Fn(&mut NodeManifest)>;

    fn device() -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 4_096,
            reserve_mb: 1_024,
        }
    }

    fn model(id: &str) -> ModelProfile {
        ModelProfile {
            id: id.to_owned(),
            digest: [3u8; 32],
            layers: 4,
            weights_mb: 16,
            kv_kb_per_token: 1,
        }
    }

    fn body(identity: &Identity) -> NodeManifest {
        NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: device(),
            models: vec![model("echo")],
            engine_digest: [9u8; 32],
            issued_unix_ms: NOW,
            expires_unix_ms: NOW + 60_000,
        }
    }

    fn signed(identity: &Identity) -> SignedNodeManifest {
        SignedNodeManifest::sign(identity, body(identity)).expect("sign")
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
            .verify_at(NOW + 60_000)
            .expect("valid at expiry boundary");
        let bytes = codec::encode(&first).expect("encode");
        let decoded: SignedNodeManifest = codec::decode(&bytes).expect("decode");
        assert_eq!(decoded, first);
        decoded
            .verify_at(NOW)
            .expect("verified after codec roundtrip");
    }

    #[test]
    fn sign_rejects_mismatched_identity() {
        let signer = Identity::from_seed([11u8; 32]);
        let other = Identity::from_seed([12u8; 32]);
        let mut manifest = body(&signer);
        manifest.node_id = other.node_id();
        assert!(matches!(
            SignedNodeManifest::sign(&signer, manifest),
            Err(ManifestError::NodeIdMismatch)
        ));
    }

    #[test]
    fn tampered_fields_and_foreign_signatures_are_rejected() {
        let identity = Identity::from_seed([11u8; 32]);
        let base = signed(&identity);
        let mutations: Vec<(&str, Mutation)> = vec![
            ("node_id", Box::new(|m| m.node_id = NodeId::new([99u8; 32]))),
            ("device", Box::new(|m| m.device.memory_mb = 8_192)),
            ("model digest", Box::new(|m| m.models[0].digest[0] ^= 0xff)),
            ("engine digest", Box::new(|m| m.engine_digest[0] ^= 0xff)),
            ("expiry", Box::new(|m| m.expires_unix_ms += 1)),
        ];
        for (name, mutate) in mutations {
            let mut tampered = base.clone();
            mutate(&mut tampered.manifest);
            assert!(
                matches!(
                    tampered.verify_at(NOW),
                    Err(ManifestError::InvalidSignature)
                ),
                "tampered {name} must fail signature verification"
            );
        }

        let other = Identity::from_seed([12u8; 32]);
        let message = signing_message(&base.manifest).expect("message");
        let foreign = SignedNodeManifest {
            manifest: base.manifest.clone(),
            signature: other.sign(&message).to_vec(),
        };
        assert!(matches!(
            foreign.verify_at(NOW),
            Err(ManifestError::InvalidSignature)
        ));
        let mut truncated = base;
        truncated.signature.pop();
        assert!(matches!(
            truncated.verify_at(NOW),
            Err(ManifestError::InvalidSignatureLength(63))
        ));
    }

    #[test]
    fn structural_validation_rejects_invalid_manifests() {
        let identity = Identity::from_seed([11u8; 32]);
        let valid = body(&identity);
        valid.validate().expect("valid baseline");

        let cases: Vec<(&str, Mutation)> = vec![
            ("schema", Box::new(|m| m.schema = 2)),
            ("zero memory", Box::new(|m| m.device.memory_mb = 0)),
            (
                "reserve >= memory",
                Box::new(|m| m.device.reserve_mb = m.device.memory_mb),
            ),
            ("no models", Box::new(|m| m.models.clear())),
            (
                "bad model id",
                Box::new(|m| m.models[0].id = "bad id".to_owned()),
            ),
            ("zero layers", Box::new(|m| m.models[0].layers = 0)),
            ("zero weights", Box::new(|m| m.models[0].weights_mb = 0)),
            ("zero kv", Box::new(|m| m.models[0].kv_kb_per_token = 0)),
            (
                "duplicate model",
                Box::new(|m| m.models.push(model("echo"))),
            ),
            ("zero issued", Box::new(|m| m.issued_unix_ms = 0)),
            (
                "expires <= issued",
                Box::new(|m| m.expires_unix_ms = m.issued_unix_ms),
            ),
            (
                "ttl too long",
                Box::new(|m| m.expires_unix_ms = m.issued_unix_ms + MAX_MANIFEST_TTL_MS + 1),
            ),
        ];
        for (name, mutate) in cases {
            let mut manifest = valid.clone();
            mutate(&mut manifest);
            assert!(
                manifest.validate().is_err(),
                "{name} must be rejected by validate"
            );
            assert!(
                SignedNodeManifest::sign(&identity, manifest).is_err(),
                "{name} must be rejected by sign"
            );
        }
    }

    #[test]
    fn validity_window_and_clock_skew_are_enforced() {
        let identity = Identity::from_seed([11u8; 32]);
        let manifest = signed(&identity);
        assert!(matches!(
            manifest.verify_at(manifest.manifest.expires_unix_ms + 1),
            Err(ManifestError::Expired { .. })
        ));

        let mut future = body(&identity);
        future.issued_unix_ms = NOW + MAX_MANIFEST_CLOCK_SKEW_MS;
        future.expires_unix_ms = future.issued_unix_ms + 1_000;
        let future = SignedNodeManifest::sign(&identity, future).expect("sign");
        future.verify_at(NOW).expect("within clock skew");

        let mut too_future = body(&identity);
        too_future.issued_unix_ms = NOW + MAX_MANIFEST_CLOCK_SKEW_MS + 1;
        too_future.expires_unix_ms = too_future.issued_unix_ms + 1_000;
        let too_future = SignedNodeManifest::sign(&identity, too_future).expect("sign");
        assert!(matches!(
            too_future.verify_at(NOW),
            Err(ManifestError::NotYetValid { .. })
        ));
    }

    #[test]
    fn unix_ms_now_is_plausible() {
        let now = unix_ms_now().expect("clock");
        assert!(now > 1_600_000_000_000, "clock looks wrong: {now}");
    }
}
