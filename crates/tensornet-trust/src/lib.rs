#![forbid(unsafe_code)]
//! Verification of receipt chains and deterministic audit selection.
//!
//! M2 scope: full receipt-chain signature/linkage verification and an audit
//! lottery over a caller-supplied seed. Production replaces the demo seed with
//! a public randomness beacon published after the worker's commitment; the
//! selection function itself stays the same.

use tensornet_core::{RECEIPT_SCHEMA_V1, RequestId, codec};
use tensornet_crypto::{SignedReceipt, digest_domain, verify_receipt};

/// Domain separator for the audit lottery hash.
pub const AUDIT_DOMAIN: &[u8] = b"tensornet.audit.v1";
/// Domain separator for deterministic demo audit seeds.
pub const AUDIT_SEED_DOMAIN: &[u8] = b"tensornet.audit-seed.v1";
/// Audit rates are expressed in basis points of 10_000 (100%).
pub const MAX_AUDIT_RATE_BPS: u16 = 10_000;

/// Errors from chain verification and audit selection.
#[derive(Debug, thiserror::Error)]
pub enum TrustError {
    #[error("receipt chain is empty")]
    EmptyChain,
    #[error("unsupported receipt schema {0} at index {1}")]
    UnsupportedSchema(u16, usize),
    #[error("receipt at index {0} belongs to a different request")]
    RequestMismatch(usize),
    #[error("receipt chunk sequence invalid at index {0}: expected {1}, got {2}")]
    ChunkSequence(usize, u32, u32),
    #[error("invalid layer range at index {0}: {1}..{2}")]
    InvalidLayerRange(usize, u32, u32),
    #[error("layer range is not contiguous at index {0}")]
    LayerGap(usize),
    #[error("layer coverage mismatch: expected {expected} layers, got {got}")]
    LayerCoverage { expected: u32, got: u32 },
    #[error("receipt signature invalid at index {0}: {1}")]
    Signature(usize, tensornet_crypto::CryptoError),
    #[error(
        "receipt chain link broken at index {0}: previous output digest does not match input digest"
    )]
    LinkBroken(usize),
    #[error("audit rate must be 0..={MAX_AUDIT_RATE_BPS} bps, got {0}")]
    InvalidAuditRate(u16),
    #[error("audit selector encoding failed: {0}")]
    Encode(String),
}

/// Verifies a receipt chain for one request.
///
/// Rules:
/// - at least one receipt; every receipt has schema v1, the same request id,
///   a valid Ed25519 signature, and chunk index `i` at position `i`;
/// - every receipt covers a non-empty layer range; ranges are contiguous with
///   the previous receipt's `layer_hi`;
/// - each receipt's `input_digest` equals the previous receipt's
///   `output_digest` (the pipeline chain of custody);
/// - when `expected_layers` is `Some(n)`, the chain covers exactly `0..n`.
///
/// # Errors
///
/// Returns a [`TrustError`] variant describing the first failed rule.
pub fn verify_chain(
    request_id: &RequestId,
    receipts: &[SignedReceipt],
    expected_layers: Option<u32>,
) -> Result<(), TrustError> {
    let Some(first) = receipts.first() else {
        return Err(TrustError::EmptyChain);
    };
    if let Some(expected) = expected_layers
        && first.body.layer_lo != 0
    {
        return Err(TrustError::LayerCoverage {
            expected,
            got: first.body.layer_hi,
        });
    }

    for (index, receipt) in receipts.iter().enumerate() {
        let body = &receipt.body;
        if body.schema != RECEIPT_SCHEMA_V1 {
            return Err(TrustError::UnsupportedSchema(body.schema, index));
        }
        if &body.request_id != request_id {
            return Err(TrustError::RequestMismatch(index));
        }
        let expected_chunk = u32::try_from(index).unwrap_or(u32::MAX);
        if body.chunk != expected_chunk {
            return Err(TrustError::ChunkSequence(index, expected_chunk, body.chunk));
        }
        if body.layer_lo >= body.layer_hi {
            return Err(TrustError::InvalidLayerRange(
                index,
                body.layer_lo,
                body.layer_hi,
            ));
        }
        verify_receipt(receipt).map_err(|err| TrustError::Signature(index, err))?;

        if let Some(previous) = index.checked_sub(1).and_then(|i| receipts.get(i)) {
            if previous.body.layer_hi != body.layer_lo {
                return Err(TrustError::LayerGap(index));
            }
            if previous.body.output_digest != body.input_digest {
                return Err(TrustError::LinkBroken(index));
            }
        }
    }

    if let Some(expected) = expected_layers {
        let Some(last) = receipts.last() else {
            return Err(TrustError::EmptyChain);
        };
        if last.body.layer_hi != expected {
            return Err(TrustError::LayerCoverage {
                expected,
                got: last.body.layer_hi,
            });
        }
    }
    Ok(())
}

/// Deterministic demo audit seed derived from the request id.
///
/// Production audit selection uses a public randomness beacon revealed after
/// the worker commits to its output; this helper exists so the M2 loopback
/// demo can exercise the same selection code without a beacon dependency.
#[must_use]
pub fn audit_seed_for(request_id: &RequestId) -> [u8; 32] {
    digest_domain(AUDIT_SEED_DOMAIN, request_id.as_str().as_bytes())
}

/// Audit lottery with a fixed sampling rate in basis points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditSelector {
    rate_bps: u16,
}

impl AuditSelector {
    /// Creates a selector for `rate_bps` out of 10_000 (10_000 = always audit).
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidAuditRate`] when `rate_bps > 10_000`.
    pub fn new(rate_bps: u16) -> Result<Self, TrustError> {
        if rate_bps > MAX_AUDIT_RATE_BPS {
            return Err(TrustError::InvalidAuditRate(rate_bps));
        }
        Ok(Self { rate_bps })
    }

    /// Audit rate in basis points.
    #[must_use]
    pub const fn rate_bps(self) -> u16 {
        self.rate_bps
    }

    /// Returns true when this receipt is selected for audit under `seed`.
    ///
    /// The hash covers the seed and the canonical encoding of the entire
    /// signed receipt, so a worker cannot adjust any field to dodge selection.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::Encode`] if the receipt cannot be encoded.
    pub fn is_selected(
        &self,
        seed: &[u8; 32],
        receipt: &SignedReceipt,
    ) -> Result<bool, TrustError> {
        if self.rate_bps == 0 {
            return Ok(false);
        }
        if self.rate_bps == MAX_AUDIT_RATE_BPS {
            return Ok(true);
        }
        let encoded = codec::encode(receipt).map_err(|err| TrustError::Encode(err.to_string()))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(AUDIT_DOMAIN);
        hasher.update(seed);
        hasher.update(&encoded);
        let digest = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&digest.as_bytes()[..8]);
        let value = u64::from_be_bytes(first);
        // Threshold over the full u64 range: rate_bps/10_000 of 2^64.
        let threshold = u128::from(self.rate_bps) * (1u128 << 64) / u128::from(MAX_AUDIT_RATE_BPS);
        Ok(u128::from(value) < threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{Digest, RECEIPT_SCHEMA_V1, ReceiptBody};
    use tensornet_crypto::{Identity, sign_receipt};

    fn request_id() -> RequestId {
        RequestId::parse("req-chain").expect("valid id")
    }

    fn receipt(
        identity: &Identity,
        chunk: u32,
        layer_lo: u32,
        layer_hi: u32,
        input: Digest,
        output: Digest,
    ) -> SignedReceipt {
        sign_receipt(
            identity,
            ReceiptBody {
                schema: RECEIPT_SCHEMA_V1,
                request_id: request_id(),
                chunk,
                layer_lo,
                layer_hi,
                model_digest: [1u8; 32],
                engine_digest: [2u8; 32],
                input_digest: input,
                output_digest: output,
                accepted_tokens: 4,
                nonce: [chunk as u8; 16],
                issued_unix_ms: 100 + u64::from(chunk),
            },
        )
        .expect("sign")
    }

    #[test]
    fn valid_single_receipt() {
        let id = Identity::from_seed([1u8; 32]);
        let receipts = vec![receipt(&id, 0, 0, 12, [0u8; 32], [9u8; 32])];
        verify_chain(&request_id(), &receipts, Some(12)).expect("valid chain");
    }

    #[test]
    fn valid_two_stage_chain() {
        let first = Identity::from_seed([1u8; 32]);
        let second = Identity::from_seed([2u8; 32]);
        let receipts = vec![
            receipt(&first, 0, 0, 6, [0u8; 32], [7u8; 32]),
            receipt(&second, 1, 6, 12, [7u8; 32], [9u8; 32]),
        ];
        verify_chain(&request_id(), &receipts, Some(12)).expect("valid chain");
    }

    #[test]
    fn tampered_chain_is_rejected() {
        let first = Identity::from_seed([3u8; 32]);
        let second = Identity::from_seed([4u8; 32]);

        // Broken digest link.
        let broken = vec![
            receipt(&first, 0, 0, 6, [0u8; 32], [7u8; 32]),
            receipt(&second, 1, 6, 12, [8u8; 32], [9u8; 32]),
        ];
        assert!(matches!(
            verify_chain(&request_id(), &broken, Some(12)),
            Err(TrustError::LinkBroken(1))
        ));

        // Layer gap.
        let gap = vec![
            receipt(&first, 0, 0, 6, [0u8; 32], [7u8; 32]),
            receipt(&second, 1, 7, 12, [7u8; 32], [9u8; 32]),
        ];
        assert!(matches!(
            verify_chain(&request_id(), &gap, Some(12)),
            Err(TrustError::LayerGap(1))
        ));

        // Tampered signature.
        let mut tampered = vec![receipt(&first, 0, 0, 12, [0u8; 32], [9u8; 32])];
        tampered[0].body.accepted_tokens += 1;
        assert!(matches!(
            verify_chain(&request_id(), &tampered, Some(12)),
            Err(TrustError::Signature(0, _))
        ));
    }

    #[test]
    fn structural_violations_are_rejected() {
        let id = Identity::from_seed([5u8; 32]);
        assert!(matches!(
            verify_chain(&request_id(), &[], None),
            Err(TrustError::EmptyChain)
        ));

        // Wrong request id.
        let mut other = receipt(&id, 0, 0, 12, [0u8; 32], [9u8; 32]);
        other.body.request_id = RequestId::parse("req-other").expect("valid id");
        assert!(matches!(
            verify_chain(&request_id(), &[other], Some(12)),
            Err(TrustError::RequestMismatch(0))
        ));

        // Chunk gap.
        let wrong_chunk = vec![receipt(&id, 3, 0, 12, [0u8; 32], [9u8; 32])];
        assert!(matches!(
            verify_chain(&request_id(), &wrong_chunk, Some(12)),
            Err(TrustError::ChunkSequence(0, 0, 3))
        ));

        // Coverage mismatch.
        let short = vec![receipt(&id, 0, 0, 10, [0u8; 32], [9u8; 32])];
        assert!(matches!(
            verify_chain(&request_id(), &short, Some(12)),
            Err(TrustError::LayerCoverage {
                expected: 12,
                got: 10
            })
        ));

        // Invalid layer range.
        let empty = vec![receipt(&id, 0, 5, 5, [0u8; 32], [9u8; 32])];
        assert!(matches!(
            verify_chain(&request_id(), &empty, None),
            Err(TrustError::InvalidLayerRange(0, 5, 5))
        ));
    }

    #[test]
    fn audit_selector_bounds() {
        let id = Identity::from_seed([6u8; 32]);
        let signed = receipt(&id, 0, 0, 12, [0u8; 32], [9u8; 32]);
        let seed = audit_seed_for(&request_id());

        let never = AuditSelector::new(0).expect("0 bps");
        assert!(!never.is_selected(&seed, &signed).expect("select"));

        let always = AuditSelector::new(MAX_AUDIT_RATE_BPS).expect("100%");
        assert!(always.is_selected(&seed, &signed).expect("select"));

        assert!(matches!(
            AuditSelector::new(10_001),
            Err(TrustError::InvalidAuditRate(10_001))
        ));
    }

    #[test]
    fn audit_selector_is_deterministic_and_roughly_ten_percent() {
        let id = Identity::from_seed([7u8; 32]);
        let selector = AuditSelector::new(1_000).expect("10%");
        let seed = audit_seed_for(&request_id());
        let mut selected = 0u32;
        for nonce in 0u8..=255 {
            let signed = sign_receipt(
                &id,
                ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id: request_id(),
                    chunk: 0,
                    layer_lo: 0,
                    layer_hi: 12,
                    model_digest: [1u8; 32],
                    engine_digest: [2u8; 32],
                    input_digest: [0u8; 32],
                    output_digest: [9u8; 32],
                    accepted_tokens: 4,
                    nonce: [nonce; 16],
                    issued_unix_ms: 100,
                },
            )
            .expect("sign");
            let first = selector.is_selected(&seed, &signed).expect("select");
            let second = selector.is_selected(&seed, &signed).expect("select");
            assert_eq!(first, second);
            if first {
                selected += 1;
            }
        }
        assert!(
            (8..=48).contains(&selected),
            "expected roughly 25 of 256 selected, got {selected}"
        );
    }
}
