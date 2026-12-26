#![forbid(unsafe_code)]
//! Ed25519 identities, BLAKE3 digests, and signed receipts.

use std::fmt;

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use tensornet_core::{ChatMessage, Digest, NodeId, ReceiptBody, codec};

mod transcript;

pub use transcript::ShardTranscript;

/// Domain separator for receipt signatures.
pub const RECEIPT_SIGNING_DOMAIN: &[u8] = b"tensornet.receipt.v1";
/// Domain separator for every BLAKE3 digest we produce.
pub const DIGEST_DOMAIN: &[u8] = b"tensornet.digest.v1";
/// Domain separator for canonical chat-message digests.
pub const MESSAGES_DOMAIN: &[u8] = b"tensornet.messages.v1";

/// Errors from signing, verification, and hashing.
#[derive(Debug, thiserror::Error)]
pub enum CryptoError {
    #[error("OS random source unavailable: {0}")]
    Random(String),
    #[error("invalid public key")]
    InvalidPublicKey,
    #[error("signature must be 64 bytes, got {0}")]
    InvalidSignatureLength(usize),
    #[error("invalid signature")]
    InvalidSignature,
    #[error("encoding failed: {0}")]
    Encode(String),
}

/// Ed25519 identity of a node. The private seed never leaves this struct.
#[derive(Clone)]
pub struct Identity {
    signing: SigningKey,
}

impl fmt::Debug for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Identity")
            .field("node_id", &self.node_id().to_string())
            .finish()
    }
}

impl Identity {
    /// Deterministic identity from a 32-byte seed. Used by tests and demos;
    /// production keys come from [`Identity::generate`] or the OS keystore.
    #[must_use]
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Self {
            signing: SigningKey::from_bytes(&seed),
        }
    }

    /// Generates a fresh identity from the operating system CSPRNG.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError::Random`] when the OS random source fails.
    pub fn generate() -> Result<Self, CryptoError> {
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|err| CryptoError::Random(err.to_string()))?;
        Ok(Self::from_seed(seed))
    }

    /// Public key of this identity.
    #[must_use]
    pub fn node_id(&self) -> NodeId {
        NodeId::new(self.signing.verifying_key().to_bytes())
    }

    /// Signs `message`; Ed25519 signatures are deterministic.
    #[must_use]
    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        self.signing.sign(message).to_bytes()
    }

    /// Verifies `signature` over `message` for `public_key`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError::InvalidSignatureLength`] for wrong-length
    /// signatures, [`CryptoError::InvalidPublicKey`] for malformed keys, or
    /// [`CryptoError::InvalidSignature`] when verification fails.
    pub fn verify(
        public_key: &NodeId,
        message: &[u8],
        signature: &[u8],
    ) -> Result<(), CryptoError> {
        let signature_bytes: [u8; 64] = signature
            .try_into()
            .map_err(|_| CryptoError::InvalidSignatureLength(signature.len()))?;
        let signature = Signature::from_bytes(&signature_bytes);
        let verifying_key = VerifyingKey::from_bytes(public_key.as_bytes())
            .map_err(|_| CryptoError::InvalidPublicKey)?;
        verifying_key
            .verify_strict(message, &signature)
            .map_err(|_| CryptoError::InvalidSignature)
    }
}

/// BLAKE3 digest of `data`.
#[must_use]
pub fn digest(data: &[u8]) -> Digest {
    *blake3::hash(data).as_bytes()
}

/// Length-prefixed, domain-separated BLAKE3 digest.
#[must_use]
pub fn digest_domain(domain: &[u8], data: &[u8]) -> Digest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(DIGEST_DOMAIN);
    hasher.update(&len_prefix(domain.len()));
    hasher.update(domain);
    hasher.update(&len_prefix(data.len()));
    hasher.update(data);
    *hasher.finalize().as_bytes()
}

fn len_prefix(len: usize) -> [u8; 8] {
    u64::try_from(len).unwrap_or(u64::MAX).to_be_bytes()
}

/// Canonical digest of a chat-message list (roles and contents, in order).
///
/// # Errors
///
/// Returns [`CryptoError::Encode`] if the canonical encoding fails.
pub fn messages_digest(messages: &[ChatMessage]) -> Result<Digest, CryptoError> {
    let encoded = codec::encode(&messages).map_err(|err| CryptoError::Encode(err.to_string()))?;
    Ok(digest_domain(MESSAGES_DOMAIN, &encoded))
}

/// Receipt body plus the signer identity and Ed25519 signature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedReceipt {
    pub body: ReceiptBody,
    pub signer: NodeId,
    /// Ed25519 signature (64 bytes). Stored as `Vec<u8>` because serde does
    /// not implement arrays of length 64 on all versions; verified length
    /// on every check.
    pub signature: Vec<u8>,
}

/// Canonical message signed by a receipt: domain separator + postcard body.
///
/// # Errors
///
/// Returns [`CryptoError::Encode`] if the body cannot be encoded.
pub fn receipt_message(body: &ReceiptBody) -> Result<Vec<u8>, CryptoError> {
    let encoded = codec::encode(body).map_err(|err| CryptoError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(RECEIPT_SIGNING_DOMAIN.len() + encoded.len());
    message.extend_from_slice(RECEIPT_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

/// Signs a receipt body with `identity`.
///
/// # Errors
///
/// Returns [`CryptoError::Encode`] if the body cannot be encoded.
pub fn sign_receipt(identity: &Identity, body: ReceiptBody) -> Result<SignedReceipt, CryptoError> {
    let message = receipt_message(&body)?;
    let signature = identity.sign(&message);
    Ok(SignedReceipt {
        body,
        signer: identity.node_id(),
        signature: signature.to_vec(),
    })
}

/// Verifies the signature and signer of a receipt.
///
/// # Errors
///
/// Returns [`CryptoError::Encode`] if the body cannot be re-encoded, or a
/// verification error from [`Identity::verify`].
pub fn verify_receipt(receipt: &SignedReceipt) -> Result<(), CryptoError> {
    let message = receipt_message(&receipt.body)?;
    Identity::verify(&receipt.signer, &message, &receipt.signature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{RECEIPT_SCHEMA_V1, RequestId};

    fn body() -> ReceiptBody {
        ReceiptBody {
            schema: RECEIPT_SCHEMA_V1,
            request_id: RequestId::parse("req-crypto").expect("valid id"),
            chunk: 0,
            layer_lo: 0,
            layer_hi: 12,
            model_digest: digest(b"model"),
            engine_digest: digest(b"engine"),
            input_digest: digest(b"input"),
            output_digest: digest(b"output"),
            accepted_tokens: 7,
            nonce: [5u8; 16],
            issued_unix_ms: 42,
        }
    }

    #[test]
    fn sign_and_verify_roundtrip() {
        let identity = Identity::from_seed([1u8; 32]);
        let receipt = sign_receipt(&identity, body()).expect("sign");
        verify_receipt(&receipt).expect("verify");
        assert_eq!(receipt.signer, identity.node_id());
    }

    #[test]
    fn signing_is_deterministic() {
        let identity = Identity::from_seed([2u8; 32]);
        let first = sign_receipt(&identity, body()).expect("sign");
        let second = sign_receipt(&identity, body()).expect("sign");
        assert_eq!(first.signature, second.signature);
    }

    #[test]
    fn tampered_body_is_rejected() {
        let identity = Identity::from_seed([3u8; 32]);
        let mut receipt = sign_receipt(&identity, body()).expect("sign");
        receipt.body.accepted_tokens += 1;
        assert!(matches!(
            verify_receipt(&receipt),
            Err(CryptoError::InvalidSignature)
        ));
    }

    #[test]
    fn tampered_signature_and_wrong_signer_are_rejected() {
        let identity = Identity::from_seed([4u8; 32]);
        let mut receipt = sign_receipt(&identity, body()).expect("sign");
        let original = receipt.signature.clone();
        receipt.signature[0] ^= 0xff;
        assert!(verify_receipt(&receipt).is_err());

        receipt.signature = original;
        receipt.signer = Identity::from_seed([5u8; 32]).node_id();
        assert!(matches!(
            verify_receipt(&receipt),
            Err(CryptoError::InvalidSignature)
        ));

        receipt.signature.truncate(63);
        assert!(matches!(
            verify_receipt(&receipt),
            Err(CryptoError::InvalidSignatureLength(63))
        ));
    }

    #[test]
    fn digest_domains_are_separated() {
        assert_ne!(digest_domain(b"a", b"same"), digest_domain(b"b", b"same"));
        assert_eq!(digest(b"x"), digest(b"x"));
    }

    #[test]
    fn messages_digest_binds_role_content_and_order() {
        let first = vec![ChatMessage::new("user", "hello")];
        let same = vec![ChatMessage::new("user", "hello")];
        let other_role = vec![ChatMessage::new("system", "hello")];
        let other_content = vec![ChatMessage::new("user", "hello!")];
        let reordered = vec![
            ChatMessage::new("user", "hello"),
            ChatMessage::new("assistant", "hi"),
        ];
        let reversed = vec![
            ChatMessage::new("assistant", "hi"),
            ChatMessage::new("user", "hello"),
        ];
        assert_eq!(
            messages_digest(&first).expect("digest"),
            messages_digest(&same).expect("digest")
        );
        assert_ne!(
            messages_digest(&first).expect("digest"),
            messages_digest(&other_role).expect("digest")
        );
        assert_ne!(
            messages_digest(&first).expect("digest"),
            messages_digest(&other_content).expect("digest")
        );
        assert_ne!(
            messages_digest(&reordered).expect("digest"),
            messages_digest(&reversed).expect("digest")
        );
    }

    #[test]
    fn generated_identities_are_distinct() {
        let first = Identity::generate().expect("os rng");
        let second = Identity::generate().expect("os rng");
        assert_ne!(first.node_id(), second.node_id());
    }
}
