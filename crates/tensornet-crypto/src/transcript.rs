//! Incremental activation transcript hasher for shard receipts.

use tensornet_core::{ActivationTensor, Digest, codec};

use crate::CryptoError;

/// Domain separator for activation transcript hashing (fed raw).
pub const SHARD_TRANSCRIPT_DOMAIN: &[u8] = b"tensornet.shard.transcript.v1";

/// Incremental BLAKE3 transcript over a sequence of activation tensors.
#[derive(Clone, Debug)]
pub struct ShardTranscript {
    hasher: blake3::Hasher,
}

impl ShardTranscript {
    /// Creates an empty transcript hasher.
    #[must_use]
    pub fn new() -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(SHARD_TRANSCRIPT_DOMAIN);
        Self { hasher }
    }

    /// Feeds one tensor as `u64_be(encoded_len) || postcard(tensor)`.
    ///
    /// # Errors
    ///
    /// Returns [`CryptoError::Encode`] if canonical encoding fails; the hasher
    /// is not mutated in that case.
    pub fn update_tensor(&mut self, tensor: &ActivationTensor) -> Result<(), CryptoError> {
        let encoded = codec::encode(tensor).map_err(|err| CryptoError::Encode(err.to_string()))?;
        let len = u64::try_from(encoded.len()).unwrap_or(u64::MAX);
        self.hasher.update(&len.to_be_bytes());
        self.hasher.update(&encoded);
        Ok(())
    }

    /// Finalizes a copy of the hasher without consuming `self`.
    #[must_use]
    pub fn finalize(&self) -> Digest {
        let digest = self.hasher.clone().finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_bytes());
        out
    }
}

impl Default for ShardTranscript {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{ActivationEncoding, ActivationTensor, codec};

    fn tensor(values: &[f32]) -> ActivationTensor {
        ActivationTensor::from_f32(1, values.len() as u32, ActivationEncoding::F32Le, values)
            .expect("tensor")
    }

    fn manual_digest(domain: &[u8], encoded_tensors: &[Vec<u8>]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(domain);
        for encoded in encoded_tensors {
            hasher.update(&(encoded.len() as u64).to_be_bytes());
            hasher.update(encoded);
        }
        *hasher.finalize().as_bytes()
    }

    #[test]
    fn empty_digest_golden_literal() {
        let transcript = ShardTranscript::new();
        let digest = transcript.finalize();
        // Computed once independently as BLAKE3(raw domain bytes).
        let expected = manual_digest(b"tensornet.shard.transcript.v1", &[]);
        assert_eq!(digest, expected);
        assert_eq!(
            hex(&digest),
            "16e9dc95a031f6673257142adc820ddabfce97490e6d9fb0521871c01fc6df30"
        );
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn deterministic_and_framed_as_domain_len_postcard() {
        let first = tensor(&[1.0, -2.0]);
        let second = tensor(&[0.5]);
        let mut transcript = ShardTranscript::new();
        transcript.update_tensor(&first).expect("update 1");
        transcript.update_tensor(&second).expect("update 2");
        let expected = manual_digest(
            b"tensornet.shard.transcript.v1",
            &[
                codec::encode(&first).expect("enc1"),
                codec::encode(&second).expect("enc2"),
            ],
        );
        assert_eq!(transcript.finalize(), expected);
        let mut again = ShardTranscript::new();
        again.update_tensor(&first).expect("update");
        again.update_tensor(&second).expect("update");
        assert_eq!(transcript.finalize(), again.finalize());
    }

    #[test]
    fn order_and_encoding_sensitive() {
        let a = tensor(&[1.0, 2.0]);
        let b = tensor(&[3.0]);
        let mut ab = ShardTranscript::new();
        ab.update_tensor(&a).expect("a");
        ab.update_tensor(&b).expect("b");
        let mut ba = ShardTranscript::new();
        ba.update_tensor(&b).expect("b");
        ba.update_tensor(&a).expect("a");
        assert_ne!(ab.finalize(), ba.finalize());

        let f32_tensor =
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F32Le, &[1.0]).expect("f32");
        let f16_tensor =
            ActivationTensor::from_f32(1, 1, ActivationEncoding::F16Le, &[1.0]).expect("f16");
        let mut t1 = ShardTranscript::new();
        t1.update_tensor(&f32_tensor).expect("update");
        let mut t2 = ShardTranscript::new();
        t2.update_tensor(&f16_tensor).expect("update");
        assert_ne!(t1.finalize(), t2.finalize());
    }

    #[test]
    fn finalize_does_not_consume() {
        let mut transcript = ShardTranscript::new();
        let first = transcript.finalize();
        assert_eq!(first, transcript.finalize());
        transcript.update_tensor(&tensor(&[1.0])).expect("update");
        assert_ne!(first, transcript.finalize());
        let before = transcript.finalize();
        let cloned = transcript.clone();
        assert_eq!(before, cloned.finalize());
    }
}
