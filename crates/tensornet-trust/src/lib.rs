#![forbid(unsafe_code)]
//! Verification of receipt chains and deterministic audit selection.
//!
//! M2 scope: full receipt-chain signature/linkage verification and an audit
//! lottery over a caller-supplied seed. Production replaces the demo seed with
//! a public randomness beacon published after the worker's commitment; the
//! selection function itself stays the same.

use tensornet_core::{RECEIPT_SCHEMA_V1, RequestId, codec};
use tensornet_crypto::{SignedReceipt, digest_domain, verify_receipt};

mod beacon;

pub use beacon::{
    AuditSeed, AuditSeedSource, BEACON_DOMAIN, BEACON_SCHEMA_V1, BeaconEntry, DemoAuditSeedSource,
    LocalBeacon, SignedBeaconEntry,
};

/// Domain separator for the audit lottery hash.
pub const AUDIT_DOMAIN: &[u8] = b"tensornet.audit.v1";
/// Domain separator for multi-receipt chain audit selection.
pub const AUDIT_CHAIN_DOMAIN: &[u8] = b"tensornet.audit-chain.v1";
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
    #[error("invalid beacon: {0}")]
    InvalidBeacon(String),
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

    /// Returns true when a multi-receipt chain is selected for audit under
    /// `seed`.
    ///
    /// The hash covers `AUDIT_CHAIN_DOMAIN`, the seed, and the canonical
    /// postcard encoding of the receipt slice, with the same threshold math as
    /// [`Self::is_selected`]. An empty slice is rejected with
    /// [`TrustError::EmptyChain`] before rate shortcuts apply.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::EmptyChain`] for an empty slice or
    /// [`TrustError::Encode`] if the slice cannot be encoded.
    pub fn is_selected_chain(
        &self,
        seed: &[u8; 32],
        receipts: &[SignedReceipt],
    ) -> Result<bool, TrustError> {
        if receipts.is_empty() {
            return Err(TrustError::EmptyChain);
        }
        if self.rate_bps == 0 {
            return Ok(false);
        }
        if self.rate_bps == MAX_AUDIT_RATE_BPS {
            return Ok(true);
        }
        let encoded =
            codec::encode(&receipts).map_err(|err| TrustError::Encode(err.to_string()))?;
        let mut hasher = blake3::Hasher::new();
        hasher.update(AUDIT_CHAIN_DOMAIN);
        hasher.update(seed);
        hasher.update(&encoded);
        let digest = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&digest.as_bytes()[..8]);
        let value = u64::from_be_bytes(first);
        let threshold = u128::from(self.rate_bps) * (1u128 << 64) / u128::from(MAX_AUDIT_RATE_BPS);
        Ok(u128::from(value) < threshold)
    }

    /// Selects a single receipt or a multi-receipt chain using the same domain
    /// rules as [`Self::is_selected`] and [`Self::is_selected_chain`].
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::EmptyChain`] for an empty slice before rate
    /// shortcuts apply, or a selector encoding error.
    pub fn selects(&self, seed: &[u8; 32], receipts: &[SignedReceipt]) -> Result<bool, TrustError> {
        match receipts {
            [] => Err(TrustError::EmptyChain),
            [receipt] => self.is_selected(seed, receipt),
            _ => self.is_selected_chain(seed, receipts),
        }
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

    fn three_stage_chain() -> Vec<SignedReceipt> {
        let id = Identity::from_seed([8u8; 32]);
        vec![
            receipt(&id, 0, 0, 4, [0u8; 32], [9u8; 32]),
            receipt(&id, 1, 4, 8, [9u8; 32], [10u8; 32]),
            receipt(&id, 2, 8, 12, [10u8; 32], [11u8; 32]),
        ]
    }

    #[test]
    fn audit_chain_empty_is_error() {
        let seed = audit_seed_for(&request_id());
        for rate in [0u16, 1_000, MAX_AUDIT_RATE_BPS] {
            let selector = AuditSelector::new(rate).expect("selector");
            assert!(matches!(
                selector.is_selected_chain(&seed, &[]),
                Err(TrustError::EmptyChain)
            ));
        }
    }

    #[test]
    fn audit_chain_zero_full_and_manual_hash() {
        let seed = audit_seed_for(&request_id());
        let chain = three_stage_chain();
        let never = AuditSelector::new(0).expect("0");
        assert!(!never.is_selected_chain(&seed, &chain).expect("select"));
        let always = AuditSelector::new(MAX_AUDIT_RATE_BPS).expect("10000");
        assert!(always.is_selected_chain(&seed, &chain).expect("select"));
        // Manual recomputation from the spec formula.
        let encoded = codec::encode(&chain).expect("encode chain");
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tensornet.audit-chain.v1");
        hasher.update(&seed);
        hasher.update(&encoded);
        let digest = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&digest.as_bytes()[..8]);
        let value = u64::from_be_bytes(first);
        // Find the exact transition rate where the manual predicate flips.
        let threshold_for =
            |rate: u16| u128::from(rate) * (1u128 << 64) / u128::from(MAX_AUDIT_RATE_BPS);
        let boundary = (0u16..=MAX_AUDIT_RATE_BPS)
            .find(|&rate| u128::from(value) < threshold_for(rate))
            .expect("some rate selects");
        assert!(boundary >= 1);
        for rate in [1u16, 5_000, 9_999] {
            assert_eq!(
                selector(rate)
                    .is_selected_chain(&seed, &chain)
                    .expect("select"),
                u128::from(value) < threshold_for(rate),
                "rate {rate}"
            );
        }
        assert!(
            !selector(boundary - 1)
                .is_selected_chain(&seed, &chain)
                .expect("below boundary")
        );
        assert!(
            selector(boundary)
                .is_selected_chain(&seed, &chain)
                .expect("at boundary")
        );
        assert!(std::str::from_utf8(AUDIT_CHAIN_DOMAIN).is_ok());
        assert_eq!(AUDIT_CHAIN_DOMAIN, b"tensornet.audit-chain.v1");
    }

    fn selector(rate: u16) -> AuditSelector {
        AuditSelector::new(rate).expect("selector")
    }

    #[test]
    fn single_receipt_selection_is_unchanged() {
        let seed = audit_seed_for(&request_id());
        let id = Identity::from_seed([9u8; 32]);
        let signed = receipt(&id, 0, 0, 12, [0u8; 32], [9u8; 32]);
        // Recompute the single-receipt hash with the original domain.
        let encoded = codec::encode(&signed).expect("encode receipt");
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"tensornet.audit.v1");
        hasher.update(&seed);
        hasher.update(&encoded);
        let digest = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&digest.as_bytes()[..8]);
        let value = u64::from_be_bytes(first);
        for rate in [0u16, 1, 1_000, 5_000, 9_999, MAX_AUDIT_RATE_BPS] {
            let selector = selector(rate);
            let expected = if rate == 0 {
                false
            } else if rate == MAX_AUDIT_RATE_BPS {
                true
            } else {
                u128::from(value)
                    < u128::from(rate) * (1u128 << 64) / u128::from(MAX_AUDIT_RATE_BPS)
            };
            assert_eq!(
                selector.is_selected(&seed, &signed).expect("select"),
                expected,
                "rate {rate}"
            );
        }
        // A one-receipt chain is hashed under the chain domain, distinct from
        // the single-receipt domain.
        let one = vec![signed];
        let mut chain_flip = false;
        for rate in 1u16..MAX_AUDIT_RATE_BPS {
            let selector = selector(rate);
            if selector.is_selected(&seed, &one[0]).expect("single")
                != selector.is_selected_chain(&seed, &one).expect("chain")
            {
                chain_flip = true;
                break;
            }
        }
        assert!(chain_flip, "one-receipt chain domain must be distinct");
    }

    #[test]
    fn audit_chain_tamper_and_order_sensitive() {
        let seed = audit_seed_for(&request_id());
        let chain = three_stage_chain();
        let mut tampered = chain.clone();
        tampered[1].body.accepted_tokens = 5;
        let mut swapped = chain.clone();
        swapped.swap(0, 2);
        let mut tamper_flip = false;
        let mut order_flip = false;
        let mut domain_flip = false;
        for rate in 1u16..MAX_AUDIT_RATE_BPS {
            let selector = AuditSelector::new(rate).expect("rate");
            let base = selector.is_selected_chain(&seed, &chain).expect("base");
            assert_eq!(
                base,
                selector
                    .is_selected_chain(&seed, &chain)
                    .expect("deterministic")
            );
            if base
                != selector
                    .is_selected_chain(&seed, &tampered)
                    .expect("tampered")
            {
                tamper_flip = true;
            }
            if base
                != selector
                    .is_selected_chain(&seed, &swapped)
                    .expect("swapped")
            {
                order_flip = true;
            }
            let single = selector.is_selected(&seed, &chain[0]).expect("single");
            if base != single {
                domain_flip = true;
            }
        }
        assert!(tamper_flip, "some rate must distinguish tampered chain");
        assert!(order_flip, "some rate must distinguish swapped chain order");
        assert!(domain_flip, "chain and single domains must separate");
    }

    #[test]
    fn selects_matches_single_chain_and_rejects_empty() {
        let identity_a = Identity::from_seed([21u8; 32]);
        let identity_b = Identity::from_seed([22u8; 32]);
        let seed = audit_seed_for(&request_id());
        let single = vec![receipt(&identity_b, 0, 0, 12, [0u8; 32], [9u8; 32])];
        let chain = vec![
            receipt(&identity_a, 0, 0, 6, [0u8; 32], [7u8; 32]),
            receipt(&identity_b, 1, 6, 12, [7u8; 32], [9u8; 32]),
        ];
        for rate in [0u16, 1_000, MAX_AUDIT_RATE_BPS] {
            let selector = AuditSelector::new(rate).expect("selector");
            assert_eq!(
                selector.selects(&seed, &single).expect("single"),
                selector.is_selected(&seed, &single[0]).expect("single")
            );
            assert_eq!(
                selector.selects(&seed, &chain).expect("chain"),
                selector.is_selected_chain(&seed, &chain).expect("chain")
            );
            assert!(matches!(
                selector.selects(&seed, &[]),
                Err(TrustError::EmptyChain)
            ));
        }

        // Discriminating fixed seed: single-receipt selection selects the
        // single fixture under the single domain but not the chain domain,
        // while the two-receipt chain is selected under the chain domain only.
        let domain_seed = [2u8; 32];
        let selector = AuditSelector::new(1_000).expect("selector");
        assert!(
            selector
                .is_selected(&domain_seed, &single[0])
                .expect("single domain")
        );
        assert!(
            !selector
                .is_selected_chain(&domain_seed, &single)
                .expect("wrong domain for single")
        );
        assert!(
            selector
                .is_selected_chain(&domain_seed, &chain)
                .expect("chain domain")
        );
        assert!(
            !selector
                .is_selected(&domain_seed, &chain[0])
                .expect("wrong domain for chain")
        );
        assert!(
            selector
                .selects(&domain_seed, &single)
                .expect("selects single")
        );
        assert!(
            selector
                .selects(&domain_seed, &chain)
                .expect("selects chain")
        );
    }
}
