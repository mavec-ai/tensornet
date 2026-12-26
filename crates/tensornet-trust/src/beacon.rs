//! Audit seed sources and signed local demo beacon.
//!
//! [`LocalBeacon`] is a single-operator signed local demo beacon: it draws
//! fresh seeds from the OS random source and signs each entry with its
//! operator identity. It is not a public, unbiasable randomness beacon; see
//! the M6-A spec and docs for the honest limits.

use std::fmt;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, RequestId, codec};
use tensornet_crypto::Identity;

use crate::{TrustError, audit_seed_for};

/// Schema version of a signed beacon entry.
pub const BEACON_SCHEMA_V1: u16 = 1;
/// Domain separator for signed beacon entries (fed before canonical postcard).
pub const BEACON_DOMAIN: &[u8] = b"tensornet.beacon.v1";

/// One beacon random seed entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BeaconEntry {
    /// Schema version (`BEACON_SCHEMA_V1`).
    pub schema: u16,
    /// Monotonic per-beacon round number (starts at 0).
    pub round: u64,
    /// Random seed bytes used for audit selection.
    pub seed: [u8; 32],
    /// Beacon timestamp in Unix milliseconds.
    pub issued_unix_ms: u64,
}

/// Ed25519-signed beacon entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedBeaconEntry {
    /// Signed payload.
    pub entry: BeaconEntry,
    /// Beacon operator identity.
    pub signer: NodeId,
    /// 64-byte Ed25519 signature over `BEACON_DOMAIN || postcard(entry)`.
    pub signature: Vec<u8>,
}

fn beacon_message(entry: &BeaconEntry) -> Result<Vec<u8>, TrustError> {
    let encoded = codec::encode(entry).map_err(|err| TrustError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(BEACON_DOMAIN.len() + encoded.len());
    message.extend_from_slice(BEACON_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

impl SignedBeaconEntry {
    /// Signs `entry` with `identity`.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidBeacon`] for unsupported schema or
    /// [`TrustError::Encode`] if canonical encoding fails.
    pub fn sign(identity: &Identity, entry: BeaconEntry) -> Result<Self, TrustError> {
        if entry.schema != BEACON_SCHEMA_V1 {
            return Err(TrustError::InvalidBeacon(format!(
                "unsupported beacon schema {}",
                entry.schema
            )));
        }
        let message = beacon_message(&entry)?;
        let signature = identity.sign(&message).to_vec();
        Ok(Self {
            entry,
            signer: identity.node_id(),
            signature,
        })
    }

    /// Verifies schema, signer identity and the Ed25519 signature.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidBeacon`] for an unsupported schema or any
    /// signature verification failure, or [`TrustError::Encode`] if canonical
    /// encoding fails.
    pub fn verify(&self) -> Result<(), TrustError> {
        if self.entry.schema != BEACON_SCHEMA_V1 {
            return Err(TrustError::InvalidBeacon(format!(
                "unsupported beacon schema {}",
                self.entry.schema
            )));
        }
        let message = beacon_message(&self.entry)?;
        Identity::verify(&self.signer, &message, &self.signature)
            .map_err(|err| TrustError::InvalidBeacon(err.to_string()))
    }
}

/// Audit seed plus optional signed beacon proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditSeed {
    /// 32-byte seed passed to [`crate::AuditSelector`].
    pub value: [u8; 32],
    /// Optional signed beacon entry binding `value` when not using the demo seed.
    pub beacon: Option<SignedBeaconEntry>,
}

impl AuditSeed {
    /// Deterministic demo seed derived from `request_id` (not a public beacon).
    #[must_use]
    pub fn demo(request_id: &RequestId) -> Self {
        Self {
            value: audit_seed_for(request_id),
            beacon: None,
        }
    }

    /// Validates the optional beacon proof and its binding to `value`.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidBeacon`] or [`TrustError::Encode`] when a
    /// present beacon proof is invalid or does not match `value`.
    pub fn validate(&self) -> Result<(), TrustError> {
        if let Some(beacon) = &self.beacon {
            beacon.verify()?;
            if beacon.entry.seed != self.value {
                return Err(TrustError::InvalidBeacon(
                    "beacon seed does not match audit seed".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// Source of audit seeds for the coordinator (called after receipt commitment).
pub trait AuditSeedSource: Send + Sync {
    /// Returns the audit seed for `request_id`.
    ///
    /// # Errors
    ///
    /// Returns a [`TrustError`] when the seed source cannot produce or attest
    /// a seed.
    fn seed_for(&self, request_id: &RequestId) -> Result<AuditSeed, TrustError>;
}

/// Deterministic demo seed source (same behavior as M5-A).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DemoAuditSeedSource;

impl AuditSeedSource for DemoAuditSeedSource {
    fn seed_for(&self, request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        Ok(AuditSeed::demo(request_id))
    }
}

/// Single-operator signed local demo beacon.
pub struct LocalBeacon {
    identity: Identity,
    round: Mutex<u64>,
}

impl fmt::Debug for LocalBeacon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalBeacon")
            .field("signer", &self.signer())
            .finish_non_exhaustive()
    }
}

impl LocalBeacon {
    /// Creates a beacon that signs with `identity`; the next round is 0.
    #[must_use]
    pub fn new(identity: Identity) -> Self {
        Self {
            identity,
            round: Mutex::new(0),
        }
    }

    /// Public identity of this beacon.
    #[must_use]
    pub fn signer(&self) -> NodeId {
        self.identity.node_id()
    }

    /// Publishes a fresh entry with the current wall-clock time.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidBeacon`] if the clock is before the Unix
    /// epoch, the OS random source fails, the lock is poisoned, or the round
    /// overflows.
    pub fn publish(&self) -> Result<SignedBeaconEntry, TrustError> {
        let issued_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| {
                TrustError::InvalidBeacon("system clock is before the unix epoch".to_owned())
            })?
            .as_millis();
        let issued_unix_ms = u64::try_from(issued_unix_ms).unwrap_or(u64::MAX);
        self.publish_at(issued_unix_ms)
    }

    /// Publishes a fresh entry stamped with `issued_unix_ms`.
    ///
    /// The round increments only after the entry is generated and signed; a
    /// failure leaves the round unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`TrustError::InvalidBeacon`] for round overflow, a poisoned
    /// lock, or an OS random failure, and signing errors from
    /// [`SignedBeaconEntry::sign`].
    pub fn publish_at(&self, issued_unix_ms: u64) -> Result<SignedBeaconEntry, TrustError> {
        let mut guard = self
            .round
            .lock()
            .map_err(|_| TrustError::InvalidBeacon("beacon round state poisoned".to_owned()))?;
        let round = *guard;
        let next = round
            .checked_add(1)
            .ok_or_else(|| TrustError::InvalidBeacon("beacon round overflow".to_owned()))?;
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|err| {
            TrustError::InvalidBeacon(format!("OS random source unavailable: {err}"))
        })?;
        let signed = SignedBeaconEntry::sign(
            &self.identity,
            BeaconEntry {
                schema: BEACON_SCHEMA_V1,
                round,
                seed,
                issued_unix_ms,
            },
        )?;
        *guard = next;
        Ok(signed)
    }

    #[cfg(test)]
    pub(crate) fn current_round(&self) -> u64 {
        *self.round.lock().expect("beacon round lock")
    }

    #[cfg(test)]
    pub(crate) fn force_round(&self, round: u64) {
        *self.round.lock().expect("beacon round lock") = round;
    }
}

impl AuditSeedSource for LocalBeacon {
    fn seed_for(&self, _request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        let entry = self.publish()?;
        Ok(AuditSeed {
            value: entry.entry.seed,
            beacon: Some(entry),
        })
    }
}

// Tests for the M6-A audit seed sources and signed local beacon.
#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{RequestId, codec};
    use tensornet_crypto::Identity;

    fn request_id() -> RequestId {
        RequestId::parse("req-beacon").expect("valid id")
    }

    fn entry(seed: u8, round: u64, issued_unix_ms: u64) -> BeaconEntry {
        BeaconEntry {
            schema: BEACON_SCHEMA_V1,
            round,
            seed: [seed; 32],
            issued_unix_ms,
        }
    }

    fn assert_invalid_beacon(result: Result<(), TrustError>) {
        assert!(
            matches!(result, Err(TrustError::InvalidBeacon(_))),
            "expected InvalidBeacon, got {result:?}"
        );
    }

    #[test]
    fn beacon_entry_signs_verifies_and_rejects_tamper() {
        let identity = Identity::from_seed([11u8; 32]);
        let payload = entry(9, 7, 1_234);
        let signed = SignedBeaconEntry::sign(&identity, payload.clone()).expect("sign");
        assert_eq!(signed.signer, identity.node_id());
        assert_eq!(signed.signature.len(), 64);
        signed.verify().expect("valid beacon verifies");

        // Signing is deterministic and uses BEACON_DOMAIN raw + postcard(entry).
        let again = SignedBeaconEntry::sign(&identity, payload.clone()).expect("sign again");
        assert_eq!(signed, again);
        let mut message = BEACON_DOMAIN.to_vec();
        message.extend_from_slice(&codec::encode(&payload).expect("encode entry"));
        assert_eq!(signed.signature, identity.sign(&message).to_vec());

        let mut tampered = signed.clone();
        tampered.entry.seed[0] ^= 0xff;
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.entry.round += 1;
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.entry.issued_unix_ms += 1;
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.entry.schema = BEACON_SCHEMA_V1 + 1;
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.signer = Identity::from_seed([12u8; 32]).node_id();
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.signature[0] ^= 0xff;
        assert_invalid_beacon(tampered.verify());

        let mut tampered = signed.clone();
        tampered.signature.truncate(63);
        assert_invalid_beacon(tampered.verify());

        let bad_schema = BeaconEntry {
            schema: BEACON_SCHEMA_V1 + 1,
            ..payload
        };
        assert!(matches!(
            SignedBeaconEntry::sign(&identity, bad_schema),
            Err(TrustError::InvalidBeacon(_))
        ));
    }

    #[test]
    fn local_beacon_publishes_rounds_and_valid_seeds() {
        let identity = Identity::from_seed([13u8; 32]);
        let beacon = LocalBeacon::new(identity.clone());
        assert_eq!(beacon.signer(), identity.node_id());

        let first = beacon.publish_at(1_000).expect("first publish");
        assert_eq!(first.entry.round, 0);
        assert_eq!(first.entry.issued_unix_ms, 1_000);
        first.verify().expect("verify first");
        let second = beacon.publish_at(2_000).expect("second publish");
        assert_eq!(second.entry.round, 1);
        assert_eq!(second.entry.issued_unix_ms, 2_000);
        second.verify().expect("verify second");
        let third = beacon.publish_at(3_000).expect("third publish");
        assert_eq!(third.entry.round, 2);
        third.verify().expect("verify third");

        let seed = beacon.seed_for(&request_id()).expect("seed for request");
        let proof = seed.beacon.as_ref().expect("beacon proof");
        assert_eq!(seed.value, proof.entry.seed);
        assert_eq!(proof.entry.round, 3);
        assert_eq!(proof.signer, identity.node_id());
        proof.verify().expect("verify seed proof");
        seed.validate().expect("validate audit seed");
        assert_eq!(beacon.current_round(), 4);

        beacon.force_round(u64::MAX);
        assert!(matches!(
            beacon.publish_at(4_000),
            Err(TrustError::InvalidBeacon(_))
        ));
        assert_eq!(beacon.current_round(), u64::MAX);
    }

    #[test]
    fn local_beacon_poisoned_round_lock_fails_closed() {
        let identity = Identity::from_seed([15u8; 32]);
        let beacon = LocalBeacon::new(identity);
        beacon.force_round(5);
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = beacon.round.lock().expect("lock round");
            panic!("poison beacon round");
        }));
        assert!(poisoned.is_err(), "helper thread must poison the lock");
        let error = beacon.publish_at(9_000).expect_err("poisoned beacon fails");
        assert!(
            matches!(error, TrustError::InvalidBeacon(ref message) if message == "beacon round state poisoned"),
            "got {error:?}"
        );
        let round = *beacon
            .round
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(round, 5);
    }

    #[test]
    fn audit_seed_validation_checks_beacon_binding() {
        let request_id = request_id();
        let demo = AuditSeed::demo(&request_id);
        assert_eq!(demo.value, audit_seed_for(&request_id));
        assert!(demo.beacon.is_none());
        demo.validate().expect("demo seed validates");

        let identity = Identity::from_seed([14u8; 32]);
        let signed = SignedBeaconEntry::sign(&identity, entry(7, 1, 1_500)).expect("sign");
        let bound = AuditSeed {
            value: [7u8; 32],
            beacon: Some(signed.clone()),
        };
        bound.validate().expect("bound seed validates");

        let mismatched = AuditSeed {
            value: [8u8; 32],
            beacon: Some(signed.clone()),
        };
        match mismatched.validate() {
            Err(TrustError::InvalidBeacon(message)) => {
                assert_eq!(message, "beacon seed does not match audit seed");
                assert_eq!(
                    TrustError::InvalidBeacon(message).to_string(),
                    "invalid beacon: beacon seed does not match audit seed"
                );
            }
            other => panic!("expected exact mismatch error, got {other:?}"),
        }

        let mut tampered = signed;
        tampered.entry.round += 1;
        let forged = AuditSeed {
            value: [7u8; 32],
            beacon: Some(tampered),
        };
        assert_invalid_beacon(forged.validate());
    }
}
