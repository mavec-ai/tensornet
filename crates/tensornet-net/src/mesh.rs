//! Signed private-mesh records: invitations, authority revocations, delegations,
//! membership snapshots and a bounded single-mesh directory cache.
//!
//! A mesh is identified by its authority Ed25519 public key ([`MeshId`]). The
//! authority signs identity-bound expiring [`MeshInvite`] records and permanent
//! [`MeshRevocation`] records (member node id or invite nonce). An invitee signs
//! [`MeshDelegation`] proofs to admit ephemeral client endpoints. A
//! [`MeshMember`] pairs a signed invite with the member's signed manifest, so
//! membership and manifest validity are verified together.
//!
//! [`MeshDirectoryCache`] is single-mesh, bounded, and never mixes records from
//! another mesh (`merge_view` rejects a mismatched view outright). It follows
//! the same freshness/canonicalization rules as the public directory cache and
//! adds a bounded revocation-subject tombstone floor so a valid authority
//! revocation cannot silently resurrect when the full-record cache is full.
//! The local node can pin its own member slot and self-subject revocation keys
//! so a running node always observes its own membership revocation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_crypto::Identity;
use tensornet_store::{ClaimGuard, Store, StoreError};
use thiserror::Error;

use crate::directory::ObserveOutcome;
use crate::manifest::{
    MAX_MANIFEST_CLOCK_SKEW_MS, ManifestError, NodeManifest, SignedNodeManifest,
};
use crate::revocation::RevocationReason;

/// Current mesh record schema version.
pub const MESH_SCHEMA_V1: u16 = 1;
/// Domain separator for authority-signed mesh invitations.
pub const MESH_INVITE_SIGNING_DOMAIN: &[u8] = b"tensornet.mesh.invite.v1";
/// Domain separator for authority-signed mesh revocations.
pub const MESH_REVOCATION_SIGNING_DOMAIN: &[u8] = b"tensornet.mesh.revocation.v1";
/// Domain separator for invitee-signed delegation proofs.
pub const MESH_DELEGATION_SIGNING_DOMAIN: &[u8] = b"tensornet.mesh.delegate.v1";
/// Maximum tolerated clock skew for mesh records issued in the future.
pub const MAX_MESH_CLOCK_SKEW_MS: u64 = MAX_MANIFEST_CLOCK_SKEW_MS;
/// Maximum invite lifetime (30 days).
pub const MAX_MESH_INVITE_TTL_MS: u64 = 30 * 24 * 60 * 60 * 1_000;
/// Maximum members kept in one mesh cache or exchanged in one mesh view.
pub const MAX_MESH_MEMBERS: usize = 64;
/// Maximum full mesh revocation records kept/exchanged.
pub const MAX_MESH_REVOCATIONS: usize = 64;
/// Maximum valid-but-unstored remote revocation subjects remembered locally
/// when the full revocation record cache is at capacity.
pub const MAX_MESH_REVOCATION_TOMBSTONES: usize = 64;
/// Schema version of a persisted mesh cache snapshot payload.
pub const MESH_CACHE_SCHEMA_V1: u16 = 1;
/// Maximum mesh snapshot payload size accepted on load.
pub const MAX_MESH_SNAPSHOT_BYTES: usize = 32 * 1024 * 1024;

const MESH_SNAPSHOT_FILE: &str = "mesh.snapshot";

/// Errors from mesh record validation, signing, verification, and cache use.
#[derive(Debug, Error)]
pub enum MeshError {
    #[error("unsupported mesh record schema {0} (expected {MESH_SCHEMA_V1})")]
    Schema(u16),
    #[error("mesh id does not match the signing authority")]
    AuthorityMismatch,
    #[error("mesh record mesh id does not match the expected mesh")]
    MeshIdMismatch,
    #[error("mesh invitee mismatch: {0}")]
    InviteeMismatch(String),
    #[error("invalid mesh record validity: {0}")]
    InvalidValidity(String),
    #[error("mesh invite nonce must not be all zero")]
    InvalidNonce,
    #[error("pinned mesh member must carry the pinned invite nonce")]
    PinnedInviteMismatch,
    #[error("mesh record issued in the future at {issued} (now {now})")]
    NotYetValid { now: u64, issued: u64 },
    #[error("mesh invite expired at {expires} (now {now})")]
    Expired { now: u64, expires: u64 },
    #[error("mesh signature must be 64 bytes, got {0}")]
    InvalidSignatureLength(usize),
    #[error("invalid mesh signature")]
    InvalidSignature,
    #[error("manifest error: {0}")]
    Manifest(#[from] ManifestError),
    #[error("mesh record encoding failed: {0}")]
    Encode(String),
    #[error("mesh cache persistence error: {0}")]
    Persistence(String),
    #[error("invalid mesh cache state: {0}")]
    InvalidState(String),
}

impl MeshError {
    /// Whether this error is a mesh-cache persistence failure.
    #[must_use]
    pub fn is_persistence(&self) -> bool {
        matches!(self, Self::Persistence(_))
    }
}

/// Identifier of a private mesh: the authority's Ed25519 public key bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MeshId([u8; 32]);

impl MeshId {
    /// Builds a mesh id from raw authority public-key bytes.
    #[must_use]
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Derives the mesh id from an authority identity.
    #[must_use]
    pub fn from_authority(authority: &Identity) -> Self {
        Self(*authority.node_id().as_bytes())
    }

    /// Raw public-key bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// The authority's [`NodeId`] used to verify mesh signatures.
    #[must_use]
    pub fn authority_node_id(&self) -> NodeId {
        NodeId::new(self.0)
    }
}

impl fmt::Display for MeshId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.authority_node_id())
    }
}

/// Signed body of a mesh invitation (an identity-bound expiring capability).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshInvite {
    pub schema: u16,
    pub mesh_id: MeshId,
    pub invitee: NodeId,
    pub issued_unix_ms: u64,
    pub expires_unix_ms: u64,
    pub nonce: [u8; 16],
}

impl MeshInvite {
    /// Validates schema, validity window, TTL cap, and nonce.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid fields.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.schema != MESH_SCHEMA_V1 {
            return Err(MeshError::Schema(self.schema));
        }
        if self.issued_unix_ms == 0 {
            return Err(MeshError::InvalidValidity(
                "issued_unix_ms must be positive".to_owned(),
            ));
        }
        if self.expires_unix_ms <= self.issued_unix_ms {
            return Err(MeshError::InvalidValidity(
                "expires_unix_ms must be after issued_unix_ms".to_owned(),
            ));
        }
        let ttl = self.expires_unix_ms - self.issued_unix_ms;
        if ttl > MAX_MESH_INVITE_TTL_MS {
            return Err(MeshError::InvalidValidity(format!(
                "invite lifetime {ttl} ms exceeds maximum {MAX_MESH_INVITE_TTL_MS} ms"
            )));
        }
        if self.nonce == [0u8; 16] {
            return Err(MeshError::InvalidNonce);
        }
        Ok(())
    }
}

fn invite_message(invite: &MeshInvite) -> Result<Vec<u8>, MeshError> {
    let encoded = codec::encode(invite).map_err(|err| MeshError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(MESH_INVITE_SIGNING_DOMAIN.len() + encoded.len());
    message.extend_from_slice(MESH_INVITE_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

/// Mesh invitation plus its authority Ed25519 signature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedMeshInvite {
    pub invite: MeshInvite,
    pub signature: Vec<u8>,
}

impl SignedMeshInvite {
    /// Validates and signs `invite` with the mesh authority identity.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::AuthorityMismatch`] when `invite.mesh_id` is not
    /// the signer's node id, or a validation/encoding error.
    pub fn sign(authority: &Identity, invite: MeshInvite) -> Result<Self, MeshError> {
        if invite.mesh_id.authority_node_id() != authority.node_id() {
            return Err(MeshError::AuthorityMismatch);
        }
        invite.validate()?;
        let message = invite_message(&invite)?;
        let signature = authority.sign(&message).to_vec();
        Ok(Self { invite, signature })
    }

    /// Mesh id encoded in the invite.
    #[must_use]
    pub const fn mesh_id(&self) -> MeshId {
        self.invite.mesh_id
    }

    /// Invited node id.
    #[must_use]
    pub const fn invitee(&self) -> NodeId {
        self.invite.invitee
    }

    /// Invite nonce (revocation/canonicalization id).
    #[must_use]
    pub const fn nonce(&self) -> [u8; 16] {
        self.invite.nonce
    }

    /// Expiration timestamp in Unix milliseconds.
    #[must_use]
    pub const fn expires_unix_ms(&self) -> u64 {
        self.invite.expires_unix_ms
    }

    fn verify_signature_only(&self) -> Result<(), MeshError> {
        if self.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(self.signature.len()));
        }
        let message = invite_message(&self.invite)?;
        Identity::verify(
            &self.invite.mesh_id.authority_node_id(),
            &message,
            &self.signature,
        )
        .map_err(|_| MeshError::InvalidSignature)
    }

    /// Verifies structure and the authority signature without a time check.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid fields/length or a bad signature.
    pub fn verify_signature(&self) -> Result<(), MeshError> {
        self.invite.validate()?;
        self.verify_signature_only()
    }

    /// Verifies structure, time window at `now_unix_ms`, and authority signature.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NotYetValid`], [`MeshError::Expired`], signature
    /// errors, or validation errors.
    pub fn verify_at(&self, now_unix_ms: u64) -> Result<(), MeshError> {
        self.verify_signature()?;
        if self.invite.issued_unix_ms > now_unix_ms.saturating_add(MAX_MESH_CLOCK_SKEW_MS) {
            return Err(MeshError::NotYetValid {
                now: now_unix_ms,
                issued: self.invite.issued_unix_ms,
            });
        }
        if now_unix_ms > self.invite.expires_unix_ms {
            return Err(MeshError::Expired {
                now: now_unix_ms,
                expires: self.invite.expires_unix_ms,
            });
        }
        Ok(())
    }
}

/// What a mesh-authority revocation targets.
///
/// Schema-1 variant order is wire/token format: `Member` before `Invite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MeshRevocationSubject {
    Member(NodeId),
    Invite([u8; 16]),
}

/// Signed body of a mesh-authority revocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshRevocation {
    pub schema: u16,
    pub mesh_id: MeshId,
    pub subject: MeshRevocationSubject,
    pub issued_unix_ms: u64,
    pub reason: RevocationReason,
}

impl MeshRevocation {
    /// Validates schema, issued timestamp, and invite-nonce subject.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid fields.
    pub fn validate(&self) -> Result<(), MeshError> {
        if self.schema != MESH_SCHEMA_V1 {
            return Err(MeshError::Schema(self.schema));
        }
        if self.issued_unix_ms == 0 {
            return Err(MeshError::InvalidValidity(
                "issued_unix_ms must be positive".to_owned(),
            ));
        }
        if let MeshRevocationSubject::Invite(nonce) = self.subject
            && nonce == [0u8; 16]
        {
            return Err(MeshError::InvalidNonce);
        }
        Ok(())
    }
}

fn revocation_message(revocation: &MeshRevocation) -> Result<Vec<u8>, MeshError> {
    let encoded = codec::encode(revocation).map_err(|err| MeshError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(MESH_REVOCATION_SIGNING_DOMAIN.len() + encoded.len());
    message.extend_from_slice(MESH_REVOCATION_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    Ok(message)
}

/// Mesh-authority revocation plus its Ed25519 signature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedMeshRevocation {
    pub revocation: MeshRevocation,
    pub signature: Vec<u8>,
}

impl SignedMeshRevocation {
    /// Validates and signs `revocation` with the mesh authority identity.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::AuthorityMismatch`] when `revocation.mesh_id` is
    /// not the signer's node id, or a validation/encoding error.
    pub fn sign(authority: &Identity, revocation: MeshRevocation) -> Result<Self, MeshError> {
        if revocation.mesh_id.authority_node_id() != authority.node_id() {
            return Err(MeshError::AuthorityMismatch);
        }
        revocation.validate()?;
        let message = revocation_message(&revocation)?;
        let signature = authority.sign(&message).to_vec();
        Ok(Self {
            revocation,
            signature,
        })
    }

    /// Mesh id encoded in the revocation.
    #[must_use]
    pub const fn mesh_id(&self) -> MeshId {
        self.revocation.mesh_id
    }

    /// Validates structure and signature length (no cryptographic check).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid fields or signature length.
    pub fn validate_structure(&self) -> Result<(), MeshError> {
        self.revocation.validate()?;
        if self.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(self.signature.len()));
        }
        Ok(())
    }

    fn verify_signature_only(&self) -> Result<(), MeshError> {
        if self.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(self.signature.len()));
        }
        let message = revocation_message(&self.revocation)?;
        Identity::verify(
            &self.revocation.mesh_id.authority_node_id(),
            &message,
            &self.signature,
        )
        .map_err(|_| MeshError::InvalidSignature)
    }

    /// Verifies structure and the authority signature without a time check.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid fields/length or a bad signature.
    pub fn verify_signature(&self) -> Result<(), MeshError> {
        self.revocation.validate()?;
        self.verify_signature_only()
    }

    /// Verifies structure, future-skew bound at `now_unix_ms`, and signature.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::NotYetValid`], signature errors, or validation
    /// errors. Revocations are permanent and do not expire.
    pub fn verify_at(&self, now_unix_ms: u64) -> Result<(), MeshError> {
        self.revocation.validate()?;
        if self.revocation.issued_unix_ms > now_unix_ms.saturating_add(MAX_MESH_CLOCK_SKEW_MS) {
            return Err(MeshError::NotYetValid {
                now: now_unix_ms,
                issued: self.revocation.issued_unix_ms,
            });
        }
        self.verify_signature_only()
    }
}

/// Invitee-signed proof admitting a delegate endpoint to the invite's mesh.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshDelegation {
    pub invite: SignedMeshInvite,
    pub delegate: NodeId,
    pub proof: Vec<u8>,
}

fn delegation_message(invite: &SignedMeshInvite, delegate: NodeId) -> Result<Vec<u8>, MeshError> {
    let encoded = codec::encode(invite).map_err(|err| MeshError::Encode(err.to_string()))?;
    let mut message = Vec::with_capacity(
        MESH_DELEGATION_SIGNING_DOMAIN.len() + encoded.len() + delegate.as_bytes().len(),
    );
    message.extend_from_slice(MESH_DELEGATION_SIGNING_DOMAIN);
    message.extend_from_slice(&encoded);
    message.extend_from_slice(delegate.as_bytes());
    Ok(message)
}

impl MeshDelegation {
    /// Signs an admission delegation for `delegate` using the invitee identity.
    ///
    /// The invite's authority signature is verified (without time checks);
    /// time checks happen at admission via [`Self::verify_at`].
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InviteeMismatch`] when `invitee` is not the invited
    /// node id, or an invite signature/validation/encoding error.
    pub fn sign(
        invitee: &Identity,
        invite: SignedMeshInvite,
        delegate: NodeId,
    ) -> Result<Self, MeshError> {
        if invite.invite.invitee != invitee.node_id() {
            return Err(MeshError::InviteeMismatch(format!(
                "signer {} is not the invited node {}",
                invitee.node_id(),
                invite.invite.invitee
            )));
        }
        invite.verify_signature()?;
        let message = delegation_message(&invite, delegate)?;
        let proof = invitee.sign(&message).to_vec();
        Ok(Self {
            invite,
            delegate,
            proof,
        })
    }

    /// Validates structure and signature/proof lengths (no crypto/time check).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid invite fields/lengths or proof length.
    pub fn validate_structure(&self) -> Result<(), MeshError> {
        self.invite.invite.validate()?;
        if self.invite.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(
                self.invite.signature.len(),
            ));
        }
        if self.proof.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(self.proof.len()));
        }
        Ok(())
    }

    /// Verifies the embedded invite at `now_unix_ms` and the invitee proof.
    ///
    /// Callers must additionally bind [`Self::delegate`] to the authenticated
    /// connection remote id and check the invite mesh id.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invite time/signature errors or a bad proof.
    pub fn verify_at(&self, now_unix_ms: u64) -> Result<(), MeshError> {
        self.invite.verify_at(now_unix_ms)?;
        if self.proof.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(self.proof.len()));
        }
        let message = delegation_message(&self.invite, self.delegate)?;
        Identity::verify(&self.invite.invite.invitee, &message, &self.proof)
            .map_err(|_| MeshError::InvalidSignature)
    }
}

/// Membership proof pairing an authority-signed invite with a signed manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshMember {
    pub invite: SignedMeshInvite,
    pub manifest: SignedNodeManifest,
}

impl MeshMember {
    /// Member node id.
    #[must_use]
    pub fn node_id(&self) -> NodeId {
        self.manifest.manifest.node_id
    }

    /// Invite nonce carried by this membership record.
    #[must_use]
    pub const fn invite_nonce(&self) -> [u8; 16] {
        self.invite.invite.nonce
    }

    /// Validates structure and lengths without time/signature math.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for wrong mesh, invitee mismatch, invalid
    /// invite/manifest fields, or non-64-byte signatures.
    pub fn validate_structure(&self, expected_mesh: MeshId) -> Result<(), MeshError> {
        if self.invite.invite.mesh_id != expected_mesh {
            return Err(MeshError::MeshIdMismatch);
        }
        self.invite.invite.validate()?;
        if self.invite.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(
                self.invite.signature.len(),
            ));
        }
        if self.invite.invite.invitee != self.manifest.manifest.node_id {
            return Err(MeshError::InviteeMismatch(
                "invite invitee does not match manifest node id".to_owned(),
            ));
        }
        self.manifest.manifest.validate()?;
        if self.manifest.signature.len() != 64 {
            return Err(MeshError::InvalidSignatureLength(
                self.manifest.signature.len(),
            ));
        }
        Ok(())
    }

    /// Verifies structure and signatures without time checks.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for wrong mesh, invitee mismatch, invalid fields,
    /// or bad signatures.
    pub fn verify_signature(&self, expected_mesh: MeshId) -> Result<(), MeshError> {
        self.validate_structure(expected_mesh)?;
        self.invite.verify_signature()?;
        self.manifest.verify_signature()?;
        Ok(())
    }

    /// Verifies mesh id, invite, invitee/manifest binding, and manifest at `now`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for any invalid, expired, future-dated, or
    /// wrongly signed field.
    pub fn verify_at(&self, expected_mesh: MeshId, now_unix_ms: u64) -> Result<(), MeshError> {
        if self.invite.invite.mesh_id != expected_mesh {
            return Err(MeshError::MeshIdMismatch);
        }
        self.invite.verify_at(now_unix_ms)?;
        if self.invite.invite.invitee != self.manifest.manifest.node_id {
            return Err(MeshError::InviteeMismatch(
                "invite invitee does not match manifest node id".to_owned(),
            ));
        }
        self.manifest.verify_at(now_unix_ms)?;
        Ok(())
    }
}

/// Bounded mesh directory snapshot exchanged by mesh peers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshDirectoryView {
    pub mesh_id: MeshId,
    pub members: Vec<MeshMember>,
    pub revocations: Vec<SignedMeshRevocation>,
}

impl MeshDirectoryView {
    /// Structural validation (counts, signature lengths, mesh consistency).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for over-cap or structurally invalid records.
    pub fn validate_structure(&self) -> Result<(), MeshError> {
        if self.members.len() > MAX_MESH_MEMBERS {
            return Err(MeshError::InvalidValidity(format!(
                "mesh view contains {} members (max {MAX_MESH_MEMBERS})",
                self.members.len()
            )));
        }
        if self.revocations.len() > MAX_MESH_REVOCATIONS {
            return Err(MeshError::InvalidValidity(format!(
                "mesh view contains {} revocations (max {MAX_MESH_REVOCATIONS})",
                self.revocations.len()
            )));
        }
        for member in &self.members {
            member.validate_structure(self.mesh_id)?;
        }
        for revocation in &self.revocations {
            if revocation.revocation.mesh_id != self.mesh_id {
                return Err(MeshError::MeshIdMismatch);
            }
            revocation.validate_structure()?;
        }
        Ok(())
    }

    fn verified_revoked_at(&self, now_unix_ms: u64) -> (BTreeSet<NodeId>, BTreeSet<[u8; 16]>) {
        let mut nodes = BTreeSet::new();
        let mut invites = BTreeSet::new();
        for revocation in &self.revocations {
            if revocation.revocation.mesh_id != self.mesh_id
                || revocation.verify_at(now_unix_ms).is_err()
            {
                continue;
            }
            match revocation.revocation.subject {
                MeshRevocationSubject::Member(node) => {
                    nodes.insert(node);
                }
                MeshRevocationSubject::Invite(nonce) => {
                    invites.insert(nonce);
                }
            }
        }
        (nodes, invites)
    }

    /// Valid, unrevoked members at `now_unix_ms`.
    ///
    /// Revocations are verified before members; invalid or wrong-mesh records
    /// are ignored per record.
    #[must_use]
    pub fn verified_members_at(&self, now_unix_ms: u64) -> Vec<MeshMember> {
        let (revoked_nodes, revoked_invites) = self.verified_revoked_at(now_unix_ms);
        self.members
            .iter()
            .filter(|member| {
                member.verify_at(self.mesh_id, now_unix_ms).is_ok()
                    && !revoked_nodes.contains(&member.node_id())
                    && !revoked_invites.contains(&member.invite_nonce())
            })
            .cloned()
            .collect()
    }

    /// Manifests of valid, unrevoked members at `now_unix_ms`.
    #[must_use]
    pub fn verified_manifests_at(&self, now_unix_ms: u64) -> Vec<NodeManifest> {
        self.verified_members_at(now_unix_ms)
            .into_iter()
            .map(|member| member.manifest.manifest)
            .collect()
    }
}

/// Validates, canonicalizes, and caps a list of mesh revocations.
///
/// Every input must verify at `now_unix_ms` and belong to `mesh_id`. Duplicates
/// and canonical-losing records are allowed; at most [`MAX_MESH_REVOCATIONS`]
/// distinct subjects are accepted. Output is canonical (smallest
/// `(issued_unix_ms, signature)` per subject) and sorted by subject.
///
/// # Errors
///
/// Returns [`MeshError`] for invalid/not-yet-valid/wrong-mesh revocations or
/// too many distinct subjects.
pub fn canonicalize_mesh_revocations(
    revocations: Vec<SignedMeshRevocation>,
    mesh_id: MeshId,
    now_unix_ms: u64,
) -> Result<Vec<SignedMeshRevocation>, MeshError> {
    let mut canonical: BTreeMap<MeshRevocationSubject, SignedMeshRevocation> = BTreeMap::new();
    for revocation in revocations {
        if revocation.revocation.mesh_id != mesh_id {
            return Err(MeshError::MeshIdMismatch);
        }
        revocation.verify_at(now_unix_ms)?;
        let subject = revocation.revocation.subject;
        let replace = match canonical.get(&subject) {
            None => true,
            Some(existing) => {
                let existing_key = (
                    existing.revocation.issued_unix_ms,
                    existing.signature.as_slice(),
                );
                let incoming_key = (
                    revocation.revocation.issued_unix_ms,
                    revocation.signature.as_slice(),
                );
                incoming_key < existing_key
            }
        };
        if replace {
            canonical.insert(subject, revocation);
        }
    }
    if canonical.len() > MAX_MESH_REVOCATIONS {
        return Err(MeshError::InvalidValidity(format!(
            "too many distinct mesh revocations ({} max {MAX_MESH_REVOCATIONS})",
            canonical.len()
        )));
    }
    Ok(canonical.into_values().collect())
}

/// Outcome of merging one [`MeshDirectoryView`] into a cache.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MeshMergeOutcome {
    revoked_subjects: BTreeSet<MeshRevocationSubject>,
}

impl MeshMergeOutcome {
    /// Whether `node`'s membership or `invite_nonce` was validly revoked by
    /// the merged view (including revocations that could not be stored).
    #[must_use]
    pub fn revokes_member(&self, node: NodeId, invite_nonce: [u8; 16]) -> bool {
        self.revoked_subjects
            .contains(&MeshRevocationSubject::Member(node))
            || self
                .revoked_subjects
                .contains(&MeshRevocationSubject::Invite(invite_nonce))
    }

    /// All valid revocation subjects observed in the merged view.
    #[must_use]
    pub fn revoked_subjects(&self) -> &BTreeSet<MeshRevocationSubject> {
        &self.revoked_subjects
    }
}

fn is_pinned_subject_for(
    pinned_node: Option<NodeId>,
    pinned_invite: Option<[u8; 16]>,
    subject: MeshRevocationSubject,
) -> bool {
    match subject {
        MeshRevocationSubject::Member(node) => pinned_node == Some(node),
        MeshRevocationSubject::Invite(nonce) => pinned_invite == Some(nonce),
    }
}

/// Serializable mesh cache state persisted as a snapshot payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshDirectoryCacheState {
    pub schema: u16,
    pub mesh_id: MeshId,
    pub members: Vec<MeshMember>,
    pub revocations: Vec<SignedMeshRevocation>,
    pub tombstones: Vec<MeshRevocationSubject>,
    pub pinned_node: Option<NodeId>,
    pub pinned_invite: Option<[u8; 16]>,
}

/// Bounded single-mesh directory state with optional persistence.
pub struct MeshDirectoryCache {
    mesh_id: MeshId,
    members: BTreeMap<NodeId, MeshMember>,
    revocations: BTreeMap<MeshRevocationSubject, SignedMeshRevocation>,
    tombstones: BTreeSet<MeshRevocationSubject>,
    pinned_node: Option<NodeId>,
    pinned_invite: Option<[u8; 16]>,
    store: Option<Arc<Store>>,
    claim: Option<Arc<ClaimGuard>>,
}

impl Clone for MeshDirectoryCache {
    fn clone(&self) -> Self {
        Self {
            mesh_id: self.mesh_id,
            members: self.members.clone(),
            revocations: self.revocations.clone(),
            tombstones: self.tombstones.clone(),
            pinned_node: self.pinned_node,
            pinned_invite: self.pinned_invite,
            store: None,
            claim: None,
        }
    }
}

impl fmt::Debug for MeshDirectoryCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MeshDirectoryCache")
            .field("mesh_id", &self.mesh_id)
            .field("members", &self.members.len())
            .field("revocations", &self.revocations.len())
            .field("tombstones", &self.tombstones.len())
            .field("pinned_node", &self.pinned_node)
            .field("store", &self.store.as_ref().map(|store| store.path()))
            .finish()
    }
}

impl MeshDirectoryCache {
    /// Creates an empty cache for `mesh_id`.
    #[must_use]
    pub fn new(mesh_id: MeshId) -> Self {
        Self {
            mesh_id,
            members: BTreeMap::new(),
            revocations: BTreeMap::new(),
            tombstones: BTreeSet::new(),
            pinned_node: None,
            pinned_invite: None,
            store: None,
            claim: None,
        }
    }

    fn clone_attached(&self) -> Self {
        Self {
            mesh_id: self.mesh_id,
            members: self.members.clone(),
            revocations: self.revocations.clone(),
            tombstones: self.tombstones.clone(),
            pinned_node: self.pinned_node,
            pinned_invite: self.pinned_invite,
            store: self.store.clone(),
            claim: self.claim.clone(),
        }
    }

    fn state_changed(&self, before: &Self) -> bool {
        self.members != before.members
            || self.revocations != before.revocations
            || self.tombstones != before.tombstones
            || self.pinned_node != before.pinned_node
            || self.pinned_invite != before.pinned_invite
    }

    fn is_empty_state(&self) -> bool {
        self.members.is_empty()
            && self.revocations.is_empty()
            && self.tombstones.is_empty()
            && self.pinned_node.is_none()
            && self.pinned_invite.is_none()
    }

    /// Mesh id this cache is scoped to.
    #[must_use]
    pub const fn mesh_id(&self) -> MeshId {
        self.mesh_id
    }

    /// Pins one local node id and invite nonce. The first call wins; later
    /// calls are ignored so at most one pinned self slot exists.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidNonce`] for an all-zero invite nonce or
    /// [`MeshError::Persistence`] if persisting the pin fails.
    pub fn pin_self(&mut self, node_id: NodeId, invite_nonce: [u8; 16]) -> Result<(), MeshError> {
        if invite_nonce == [0u8; 16] {
            return Err(MeshError::InvalidNonce);
        }
        if self.pinned_node.is_some() {
            return Ok(());
        }
        let before = self.clone_attached();
        self.pinned_node = Some(node_id);
        self.pinned_invite = Some(invite_nonce);
        if self
            .members
            .get(&node_id)
            .is_some_and(|member| member.invite_nonce() != invite_nonce)
        {
            self.members.remove(&node_id);
        }
        if let Err(error) = self.persist() {
            *self = before;
            return Err(error);
        }
        Ok(())
    }

    /// Rotates the pinned invite for the same pinned node id (invite renewal).
    ///
    /// Revocations and tombstones are retained; the old own member entry is
    /// dropped when it carries a different invite nonce. The remote full
    /// revocation cap is enforced after the old pinned invite revocation (if
    /// present) becomes a remote subject.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::InvalidNonce`] for an all-zero invite nonce,
    /// [`MeshError::PinnedInviteMismatch`] for a different pinned node,
    /// [`MeshError::InvalidState`] when rotation would exceed the remote
    /// revocation cap, or [`MeshError::Persistence`] on store failure.
    pub fn rotate_pinned_invite(
        &mut self,
        node_id: NodeId,
        invite_nonce: [u8; 16],
    ) -> Result<(), MeshError> {
        if invite_nonce == [0u8; 16] {
            return Err(MeshError::InvalidNonce);
        }
        if self.pinned_node.is_none() {
            return self.pin_self(node_id, invite_nonce);
        }
        if self.pinned_node != Some(node_id) {
            return Err(MeshError::PinnedInviteMismatch);
        }
        if self.pinned_invite == Some(invite_nonce) {
            return Ok(());
        }
        let before = self.clone_attached();
        if self
            .members
            .get(&node_id)
            .is_some_and(|member| member.invite_nonce() != invite_nonce)
        {
            self.members.remove(&node_id);
        }
        let old_invite = self.pinned_invite;
        self.pinned_invite = Some(invite_nonce);
        if let Some(old_nonce) = old_invite
            && self
                .revocations
                .contains_key(&MeshRevocationSubject::Invite(old_nonce))
        {
            let remote_revocations = self
                .revocations
                .keys()
                .filter(|subject| !self.is_pinned_subject(**subject))
                .count();
            if remote_revocations > MAX_MESH_REVOCATIONS {
                *self = before;
                return Err(MeshError::InvalidState(
                    "cannot rotate invite: remote revocation cache is full".to_owned(),
                ));
            }
        }
        if let Err(error) = self.persist() {
            *self = before;
            return Err(error);
        }
        Ok(())
    }

    /// Pinned `(node_id, invite_nonce)` if [`Self::pin_self`] was called.
    #[must_use]
    pub const fn pinned_self(&self) -> Option<(NodeId, [u8; 16])> {
        match (self.pinned_node, self.pinned_invite) {
            (Some(node), Some(nonce)) => Some((node, nonce)),
            _ => None,
        }
    }

    fn is_pinned_subject(&self, subject: MeshRevocationSubject) -> bool {
        is_pinned_subject_for(self.pinned_node, self.pinned_invite, subject)
    }

    fn pinned_member_present(&self) -> bool {
        self.pinned_node
            .is_some_and(|node| self.members.contains_key(&node))
    }

    fn remote_member_count(&self) -> usize {
        self.members
            .len()
            .saturating_sub(usize::from(self.pinned_member_present()))
    }

    fn remote_revocation_count(&self) -> usize {
        self.revocations
            .keys()
            .filter(|subject| !self.is_pinned_subject(**subject))
            .count()
    }

    /// Number of cached members (including pinned/expired unpruned entries).
    #[must_use]
    pub fn member_count(&self) -> usize {
        self.members.len()
    }

    /// Number of stored full revocation records (excluding tombstones).
    #[must_use]
    pub fn revocation_count(&self) -> usize {
        self.revocations.len()
    }

    /// Number of valid-but-unstored remote revocation subject tombstones.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    /// Whether `node` or its invite `invite_nonce` is revoked in this cache
    /// (stored revocation record or bounded tombstone floor).
    #[must_use]
    pub fn is_revoked(&self, node: NodeId, invite_nonce: [u8; 16]) -> bool {
        self.is_subject_revoked(MeshRevocationSubject::Member(node))
            || self.is_subject_revoked(MeshRevocationSubject::Invite(invite_nonce))
    }

    fn is_subject_revoked(&self, subject: MeshRevocationSubject) -> bool {
        self.revocations.contains_key(&subject) || self.tombstones.contains(&subject)
    }

    /// Cached member record for `node_id`, if present (including expired).
    #[must_use]
    pub fn member(&self, node_id: NodeId) -> Option<&MeshMember> {
        self.members.get(&node_id)
    }

    /// Serializable snapshot of the cache state.
    #[must_use]
    pub fn snapshot_state(&self) -> MeshDirectoryCacheState {
        MeshDirectoryCacheState {
            schema: MESH_CACHE_SCHEMA_V1,
            mesh_id: self.mesh_id,
            members: self.members.values().cloned().collect(),
            revocations: self.revocations.values().cloned().collect(),
            tombstones: self.tombstones.iter().copied().collect(),
            pinned_node: self.pinned_node,
            pinned_invite: self.pinned_invite,
        }
    }

    /// Validates and restores a mesh cache from persisted state.
    ///
    /// Expired members are retained as freshness floors; future-dated records
    /// beyond skew are rejected. A valid cache may hold up to
    /// `MAX_MESH_REVOCATIONS + 2` full revocations (64 remote plus the pinned
    /// member and pinned invite revocations).
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid schema/counts/signatures/timestamps,
    /// wrong mesh ids, pinned mismatches, or revoked-member invariants.
    pub fn from_state(
        state: MeshDirectoryCacheState,
        mesh_id: MeshId,
        now_unix_ms: u64,
    ) -> Result<Self, MeshError> {
        if state.schema != MESH_CACHE_SCHEMA_V1 {
            return Err(MeshError::InvalidState(format!(
                "unsupported mesh cache schema {}",
                state.schema
            )));
        }
        if state.mesh_id != mesh_id {
            return Err(MeshError::MeshIdMismatch);
        }
        if state.pinned_node.is_some() != state.pinned_invite.is_some() {
            return Err(MeshError::InvalidState(
                "pinned node and pinned invite must both be present or absent".to_owned(),
            ));
        }
        if let Some(nonce) = state.pinned_invite
            && nonce == [0u8; 16]
        {
            return Err(MeshError::InvalidState(
                "pinned invite nonce must not be all zero".to_owned(),
            ));
        }
        if state.members.len() > MAX_MESH_MEMBERS + 1 {
            return Err(MeshError::InvalidState(format!(
                "mesh cache has {} members (max {})",
                state.members.len(),
                MAX_MESH_MEMBERS + 1
            )));
        }
        if state.revocations.len() > MAX_MESH_REVOCATIONS + 2 {
            return Err(MeshError::InvalidState(format!(
                "mesh cache has {} revocations (max {})",
                state.revocations.len(),
                MAX_MESH_REVOCATIONS + 2
            )));
        }
        if state.tombstones.len() > MAX_MESH_REVOCATION_TOMBSTONES {
            return Err(MeshError::InvalidState(format!(
                "mesh cache has {} tombstones (max {MAX_MESH_REVOCATION_TOMBSTONES})",
                state.tombstones.len()
            )));
        }
        let mut members = BTreeMap::new();
        for member in state.members {
            member.verify_signature(mesh_id)?;
            let invite = &member.invite.invite;
            if invite.issued_unix_ms > now_unix_ms.saturating_add(MAX_MESH_CLOCK_SKEW_MS) {
                return Err(MeshError::NotYetValid {
                    now: now_unix_ms,
                    issued: invite.issued_unix_ms,
                });
            }
            let manifest = &member.manifest.manifest;
            if manifest.issued_unix_ms > now_unix_ms.saturating_add(MAX_MANIFEST_CLOCK_SKEW_MS) {
                return Err(MeshError::NotYetValid {
                    now: now_unix_ms,
                    issued: manifest.issued_unix_ms,
                });
            }
            if state.pinned_node == Some(member.node_id())
                && state.pinned_invite != Some(member.invite_nonce())
            {
                return Err(MeshError::PinnedInviteMismatch);
            }
            let node_id = member.node_id();
            if members.insert(node_id, member).is_some() {
                return Err(MeshError::InvalidState(format!(
                    "duplicate mesh member for node {node_id}"
                )));
            }
        }
        let mut revocations = BTreeMap::new();
        for revocation in state.revocations {
            if revocation.revocation.mesh_id != mesh_id {
                return Err(MeshError::MeshIdMismatch);
            }
            revocation.verify_at(now_unix_ms)?;
            let subject = revocation.revocation.subject;
            if revocations.insert(subject, revocation).is_some() {
                return Err(MeshError::InvalidState(
                    "duplicate mesh revocation subject".to_owned(),
                ));
            }
        }
        let mut tombstones = BTreeSet::new();
        for subject in state.tombstones {
            if let MeshRevocationSubject::Invite(nonce) = subject
                && nonce == [0u8; 16]
            {
                return Err(MeshError::InvalidState(
                    "tombstone invite nonce must not be all zero".to_owned(),
                ));
            }
            if !tombstones.insert(subject) {
                return Err(MeshError::InvalidState(
                    "duplicate mesh revocation tombstone".to_owned(),
                ));
            }
        }
        for member in members.values() {
            let node_id = member.node_id();
            let nonce = member.invite_nonce();
            if revocations.contains_key(&MeshRevocationSubject::Member(node_id))
                || revocations.contains_key(&MeshRevocationSubject::Invite(nonce))
                || tombstones.contains(&MeshRevocationSubject::Member(node_id))
                || tombstones.contains(&MeshRevocationSubject::Invite(nonce))
            {
                return Err(MeshError::InvalidState(format!(
                    "mesh member {node_id} is revoked but still cached"
                )));
            }
        }
        let pinned_member_present = state
            .pinned_node
            .is_some_and(|node| members.contains_key(&node));
        let remote_members = members
            .len()
            .saturating_sub(usize::from(pinned_member_present));
        if remote_members > MAX_MESH_MEMBERS {
            return Err(MeshError::InvalidState(format!(
                "mesh cache has {remote_members} remote members (max {MAX_MESH_MEMBERS})"
            )));
        }
        let remote_revocations = revocations
            .keys()
            .filter(|subject| {
                !is_pinned_subject_for(state.pinned_node, state.pinned_invite, **subject)
            })
            .count();
        if remote_revocations > MAX_MESH_REVOCATIONS {
            return Err(MeshError::InvalidState(format!(
                "mesh cache has {remote_revocations} remote revocations (max {MAX_MESH_REVOCATIONS})"
            )));
        }
        Ok(Self {
            mesh_id,
            members,
            revocations,
            tombstones,
            pinned_node: state.pinned_node,
            pinned_invite: state.pinned_invite,
            store: None,
            claim: None,
        })
    }

    /// Loads a persisted mesh cache from `store`, or an empty attached cache
    /// when no snapshot exists.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for corrupt snapshots, wrong mesh id, claim
    /// conflicts, or store I/O errors.
    pub fn load(store: Arc<Store>, mesh_id: MeshId, now_unix_ms: u64) -> Result<Self, MeshError> {
        let claim = match store.claim(MESH_SNAPSHOT_FILE) {
            Ok(claim) => claim,
            Err(StoreError::AlreadyClaimed(name)) => {
                return Err(MeshError::Persistence(format!(
                    "mesh snapshot already attached: {name}"
                )));
            }
            Err(error) => return Err(MeshError::Persistence(error.to_string())),
        };
        let snapshot = store
            .read_snapshot(MESH_SNAPSHOT_FILE, MAX_MESH_SNAPSHOT_BYTES)
            .map_err(|error| MeshError::Persistence(error.to_string()))?;
        let mut cache = match snapshot {
            Some(data) => {
                let state: MeshDirectoryCacheState =
                    codec::decode(&data.payload).map_err(|err| {
                        MeshError::InvalidState(format!("mesh snapshot decode failed: {err}"))
                    })?;
                Self::from_state(state, mesh_id, now_unix_ms)?
            }
            None => Self::new(mesh_id),
        };
        cache.store = Some(store);
        cache.claim = Some(Arc::new(claim));
        Ok(cache)
    }

    /// Attaches `store` to this cache, claiming `mesh.snapshot`.
    ///
    /// If a snapshot already exists it must validate for this mesh and equal
    /// this cache's state; an in-memory cache never overwrites existing data.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for claim conflicts, existing-snapshot mismatches,
    /// or persistence failures.
    pub fn attach_store(&mut self, store: Arc<Store>) -> Result<(), MeshError> {
        let now_unix_ms = crate::manifest::unix_ms_now().map_err(MeshError::Manifest)?;
        if let Some(existing) = &self.store {
            if Arc::ptr_eq(existing, &store) {
                return Ok(());
            }
            return Err(MeshError::InvalidState(
                "mesh cache is already attached to a different store".to_owned(),
            ));
        }
        let claim = match store.claim(MESH_SNAPSHOT_FILE) {
            Ok(claim) => claim,
            Err(StoreError::AlreadyClaimed(name)) => {
                return Err(MeshError::InvalidState(format!(
                    "mesh snapshot already attached: {name}"
                )));
            }
            Err(error) => return Err(MeshError::Persistence(error.to_string())),
        };
        let existing_snapshot = store
            .read_snapshot(MESH_SNAPSHOT_FILE, MAX_MESH_SNAPSHOT_BYTES)
            .map_err(|error| MeshError::Persistence(error.to_string()))?;
        if let Some(data) = existing_snapshot {
            let state: MeshDirectoryCacheState = codec::decode(&data.payload).map_err(|err| {
                MeshError::InvalidState(format!("mesh snapshot decode failed: {err}"))
            })?;
            let existing = Self::from_state(state, self.mesh_id, now_unix_ms)?;
            if existing.snapshot_state() != self.snapshot_state() {
                return Err(MeshError::InvalidState(
                    "mesh snapshot already exists; load it instead of attaching an in-memory cache"
                        .to_owned(),
                ));
            }
            self.store = Some(store);
            self.claim = Some(Arc::new(claim));
            return Ok(());
        }
        self.store = Some(store);
        self.claim = Some(Arc::new(claim));
        if !self.is_empty_state()
            && let Err(error) = self.persist()
        {
            self.store = None;
            self.claim = None;
            return Err(error);
        }
        Ok(())
    }

    /// Persists the current state to the attached store, if any.
    ///
    /// Refuses to write a snapshot larger than [`MAX_MESH_SNAPSHOT_BYTES`] so
    /// an attached cache can never persist state that restart rejects.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::Persistence`] for encoding, snapshot-size, or
    /// store errors.
    pub fn persist(&self) -> Result<(), MeshError> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let state = self.snapshot_state();
        let bytes = codec::encode(&state)
            .map_err(|err| MeshError::Persistence(format!("mesh snapshot encode failed: {err}")))?;
        if bytes.len() > MAX_MESH_SNAPSHOT_BYTES {
            return Err(MeshError::Persistence(format!(
                "mesh snapshot exceeds {MAX_MESH_SNAPSHOT_BYTES} bytes"
            )));
        }
        store
            .write_snapshot(MESH_SNAPSHOT_FILE, 0, 0, &bytes)
            .map_err(|error| MeshError::Persistence(error.to_string()))?;
        Ok(())
    }

    fn observe_member_inner(
        &mut self,
        member: MeshMember,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, MeshError> {
        member.verify_at(self.mesh_id, now_unix_ms)?;
        let node_id = member.node_id();
        let nonce = member.invite_nonce();
        if self.pinned_node == Some(node_id) && self.pinned_invite != Some(nonce) {
            return Err(MeshError::PinnedInviteMismatch);
        }
        if self.is_revoked(node_id, nonce) {
            return Ok(ObserveOutcome::Revoked);
        }
        if let Some(existing) = self.members.get(&node_id) {
            if *existing == member {
                return Ok(ObserveOutcome::Unchanged);
            }
            let existing_issue = existing.manifest.manifest.issued_unix_ms;
            let incoming_issue = member.manifest.manifest.issued_unix_ms;
            if incoming_issue < existing_issue {
                return Ok(ObserveOutcome::Stale);
            }
            if incoming_issue > existing_issue {
                self.members.insert(node_id, member);
                return Ok(ObserveOutcome::Updated);
            }
            let existing_key = (
                existing.manifest.signature.as_slice(),
                existing.invite.signature.as_slice(),
            );
            let incoming_key = (
                member.manifest.signature.as_slice(),
                member.invite.signature.as_slice(),
            );
            if incoming_key < existing_key {
                self.members.insert(node_id, member);
                return Ok(ObserveOutcome::Updated);
            }
            return Ok(ObserveOutcome::Stale);
        }
        let is_pinned = self.pinned_node == Some(node_id);
        if !is_pinned && self.remote_member_count() >= MAX_MESH_MEMBERS {
            let mesh_id = self.mesh_id;
            let pinned = self.pinned_node;
            self.members.retain(|node, cached| {
                Some(*node) == pinned || cached.verify_at(mesh_id, now_unix_ms).is_ok()
            });
            if self.remote_member_count() >= MAX_MESH_MEMBERS {
                return Ok(ObserveOutcome::CapacityReached);
            }
        }
        self.members.insert(node_id, member);
        Ok(ObserveOutcome::Accepted)
    }

    /// Verifies and observes one membership record at `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for invalid/revoked-mesh membership, pinned
    /// mismatch, or persistence failure.
    pub fn observe_member(
        &mut self,
        member: MeshMember,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, MeshError> {
        let before = self.clone_attached();
        let outcome = self.observe_member_inner(member, now_unix_ms)?;
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(error);
        }
        Ok(outcome)
    }

    fn remove_revoked_members(&mut self, subject: MeshRevocationSubject) {
        match subject {
            MeshRevocationSubject::Member(node) => {
                self.members.remove(&node);
            }
            MeshRevocationSubject::Invite(nonce) => {
                self.members
                    .retain(|_, member| member.invite_nonce() != nonce);
            }
        }
    }

    fn observe_revocation_inner(
        &mut self,
        revocation: SignedMeshRevocation,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, MeshError> {
        if revocation.revocation.mesh_id != self.mesh_id {
            return Err(MeshError::MeshIdMismatch);
        }
        revocation.verify_at(now_unix_ms)?;
        let subject = revocation.revocation.subject;
        if let Some(existing) = self.revocations.get(&subject) {
            if *existing == revocation {
                return Ok(ObserveOutcome::Unchanged);
            }
            let existing_key = (
                existing.revocation.issued_unix_ms,
                existing.signature.as_slice(),
            );
            let incoming_key = (
                revocation.revocation.issued_unix_ms,
                revocation.signature.as_slice(),
            );
            if incoming_key < existing_key {
                self.revocations.insert(subject, revocation);
                self.remove_revoked_members(subject);
                return Ok(ObserveOutcome::Updated);
            }
            return Ok(ObserveOutcome::Stale);
        }
        let is_pinned = self.is_pinned_subject(subject);
        if !is_pinned && self.remote_revocation_count() >= MAX_MESH_REVOCATIONS {
            self.remove_revoked_members(subject);
            if self.tombstones.len() < MAX_MESH_REVOCATION_TOMBSTONES {
                self.tombstones.insert(subject);
            }
            return Ok(ObserveOutcome::CapacityReached);
        }
        self.revocations.insert(subject, revocation);
        self.remove_revoked_members(subject);
        Ok(ObserveOutcome::Accepted)
    }

    /// Verifies and observes one authority revocation at `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError`] for wrong mesh, invalid fields, future-skew, bad
    /// signature, or persistence failure.
    pub fn observe_revocation(
        &mut self,
        revocation: SignedMeshRevocation,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, MeshError> {
        let before = self.clone_attached();
        let outcome = self.observe_revocation_inner(revocation, now_unix_ms)?;
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(error);
        }
        Ok(outcome)
    }

    /// Applies one view: wrong mesh is rejected without mutation; otherwise
    /// revocations first, then members, skipping all per-record rejections.
    ///
    /// # Errors
    ///
    /// Returns [`MeshError::MeshIdMismatch`] when `view.mesh_id` differs from
    /// this cache's mesh id, or [`MeshError::Persistence`] if persisting fails.
    pub fn merge_view(
        &mut self,
        view: MeshDirectoryView,
        now_unix_ms: u64,
    ) -> Result<MeshMergeOutcome, MeshError> {
        if view.mesh_id != self.mesh_id {
            return Err(MeshError::MeshIdMismatch);
        }
        let before = self.clone_attached();
        let mut outcome = MeshMergeOutcome::default();
        for revocation in view.revocations {
            let subject = revocation.revocation.subject;
            if self
                .observe_revocation_inner(revocation, now_unix_ms)
                .is_ok()
            {
                outcome.revoked_subjects.insert(subject);
            }
        }
        for member in view.members {
            let node = member.node_id();
            let nonce = member.invite_nonce();
            if outcome.revokes_member(node, nonce) || self.is_revoked(node, nonce) {
                continue;
            }
            let _ = self.observe_member_inner(member, now_unix_ms);
        }
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(error);
        }
        Ok(outcome)
    }

    /// Valid, unrevoked members at `now_unix_ms`, sorted by `NodeId`.
    #[must_use]
    pub fn members_at(&self, now_unix_ms: u64) -> Vec<MeshMember> {
        self.members
            .values()
            .filter(|member| {
                member.verify_at(self.mesh_id, now_unix_ms).is_ok()
                    && !self.is_revoked(member.node_id(), member.invite_nonce())
            })
            .cloned()
            .collect()
    }

    /// Manifests of valid, unrevoked members at `now_unix_ms`.
    #[must_use]
    pub fn manifests_at(&self, now_unix_ms: u64) -> Vec<NodeManifest> {
        self.members_at(now_unix_ms)
            .into_iter()
            .map(|member| member.manifest.manifest)
            .collect()
    }

    /// Whether the pinned local member is valid, carries the pinned invite
    /// nonce, and is not revoked at `now_unix_ms`.
    #[must_use]
    pub fn pinned_member_active(&self, now_unix_ms: u64) -> bool {
        let (Some(node), Some(nonce)) = (self.pinned_node, self.pinned_invite) else {
            return false;
        };
        self.members.get(&node).is_some_and(|member| {
            member.invite_nonce() == nonce
                && member.verify_at(self.mesh_id, now_unix_ms).is_ok()
                && !self.is_revoked(node, nonce)
        })
    }

    /// Stored full revocation records sorted by subject (no tombstones).
    #[must_use]
    pub fn revocations(&self) -> Vec<SignedMeshRevocation> {
        self.revocations.values().cloned().collect()
    }

    /// Snapshot of valid members and stored revocations at `now_unix_ms`.
    #[must_use]
    pub fn directory_view_at(&self, now_unix_ms: u64) -> MeshDirectoryView {
        MeshDirectoryView {
            mesh_id: self.mesh_id,
            members: self.members_at(now_unix_ms),
            revocations: self.revocations(),
        }
    }

    /// Whether `node` has a valid, unrevoked membership record at `now_unix_ms`.
    #[must_use]
    pub fn is_active_member(&self, node: NodeId, now_unix_ms: u64) -> bool {
        self.members.get(&node).is_some_and(|member| {
            member.verify_at(self.mesh_id, now_unix_ms).is_ok()
                && !self.is_revoked(node, member.invite_nonce())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::manifest::{DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1};
    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile};
    use tensornet_store::Store;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tensornet-mesh-persist-{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("clock")
                    .as_nanos(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("temp dir");
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod");
            Self { path }
        }

        fn state(&self) -> PathBuf {
            self.path.join("state")
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn open_store(path: &Path) -> Arc<Store> {
        Arc::new(Store::open(path).expect("open store"))
    }

    fn write_private(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("write");
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod");
    }

    fn wall_now() -> u64 {
        crate::manifest::unix_ms_now().expect("clock")
    }

    fn unique_identity(index: u32) -> Identity {
        let mut seed = [0u8; 32];
        seed[0..4].copy_from_slice(&index.to_be_bytes());
        Identity::from_seed(seed)
    }

    const NOW: u64 = 1_800_000_000_000;
    const DAY_MS: u64 = 24 * 60 * 60 * 1_000;

    fn authority() -> Identity {
        Identity::from_seed([20u8; 32])
    }

    fn other_authority() -> Identity {
        Identity::from_seed([21u8; 32])
    }

    fn mesh_of(authority: &Identity) -> MeshId {
        MeshId::from_authority(authority)
    }

    fn nonce(seed: u8) -> [u8; 16] {
        let mut nonce = [0u8; 16];
        nonce[0] = seed;
        nonce[15] = seed.wrapping_add(1).max(1);
        nonce
    }

    fn invite_record(
        authority: &Identity,
        invitee: NodeId,
        issued: u64,
        ttl: u64,
        nonce: [u8; 16],
    ) -> MeshInvite {
        MeshInvite {
            schema: MESH_SCHEMA_V1,
            mesh_id: mesh_of(authority),
            invitee,
            issued_unix_ms: issued,
            expires_unix_ms: issued + ttl,
            nonce,
        }
    }

    fn signed_invite(
        authority: &Identity,
        invitee: &Identity,
        issued: u64,
        ttl: u64,
        nonce_seed: u8,
    ) -> SignedMeshInvite {
        SignedMeshInvite::sign(
            authority,
            invite_record(authority, invitee.node_id(), issued, ttl, nonce(nonce_seed)),
        )
        .expect("sign invite")
    }

    fn signed_revocation(
        authority: &Identity,
        subject: MeshRevocationSubject,
        issued: u64,
    ) -> SignedMeshRevocation {
        SignedMeshRevocation::sign(
            authority,
            MeshRevocation {
                schema: MESH_SCHEMA_V1,
                mesh_id: mesh_of(authority),
                subject,
                issued_unix_ms: issued,
                reason: RevocationReason::Compromised,
            },
        )
        .expect("sign mesh revocation")
    }

    fn oversized_models() -> Vec<ModelProfile> {
        (0..380_000u32)
            .map(|index| ModelProfile {
                id: format!("{index:064}"),
                digest: [3u8; 32],
                layers: 4,
                weights_mb: 16,
                kv_kb_per_token: 1,
            })
            .collect()
    }

    fn manifest(identity: &Identity, issued: u64) -> SignedNodeManifest {
        SignedNodeManifest::sign(
            identity,
            NodeManifest {
                schema: MANIFEST_SCHEMA_V1,
                node_id: identity.node_id(),
                device: DeviceProfile {
                    kind: DeviceKind::Cpu,
                    memory_mb: 4_096,
                    reserve_mb: 1_024,
                },
                models: vec![ModelProfile {
                    id: "echo".to_owned(),
                    digest: [3u8; 32],
                    layers: 4,
                    weights_mb: 16,
                    kv_kb_per_token: 1,
                }],
                engine_digest: [9u8; 32],
                issued_unix_ms: issued,
                expires_unix_ms: issued + DEFAULT_MANIFEST_TTL_MS,
            },
        )
        .expect("sign manifest")
    }

    fn member_for(
        authority: &Identity,
        identity: &Identity,
        issued: u64,
        nonce_seed: u8,
    ) -> MeshMember {
        MeshMember {
            invite: signed_invite(authority, identity, issued, DAY_MS, nonce_seed),
            manifest: manifest(identity, issued),
        }
    }

    fn cache_with_member(
        authority: &Identity,
        identity: &Identity,
        nonce_seed: u8,
    ) -> (MeshDirectoryCache, MeshMember) {
        let mut cache = MeshDirectoryCache::new(mesh_of(authority));
        let member = member_for(authority, identity, NOW, nonce_seed);
        assert_eq!(
            cache.observe_member(member.clone(), NOW).expect("member"),
            ObserveOutcome::Accepted
        );
        (cache, member)
    }

    #[test]
    fn invite_sign_verify_and_accessors() {
        let authority = authority();
        let invitee = Identity::from_seed([31u8; 32]);
        let invite = signed_invite(&authority, &invitee, NOW, DAY_MS, 5);
        assert_eq!(invite.mesh_id(), mesh_of(&authority));
        assert_eq!(invite.invitee(), invitee.node_id());
        assert_eq!(invite.nonce(), nonce(5));
        assert_eq!(invite.expires_unix_ms(), NOW + DAY_MS);
        invite.verify_signature().expect("authority signature");
        invite.verify_at(NOW).expect("valid at issue");
        invite
            .verify_at(NOW + DAY_MS)
            .expect("valid at expiry boundary");
        let first = SignedMeshInvite::sign(
            &authority,
            invite_record(&authority, invitee.node_id(), NOW, DAY_MS, nonce(6)),
        )
        .expect("sign");
        let second = SignedMeshInvite::sign(
            &authority,
            invite_record(&authority, invitee.node_id(), NOW, DAY_MS, nonce(6)),
        )
        .expect("sign");
        assert_eq!(first, second, "Ed25519 signatures must be deterministic");
        let encoded = codec::encode(&invite).expect("encode invite");
        let decoded: SignedMeshInvite = codec::decode(&encoded).expect("decode invite");
        assert_eq!(decoded, invite);
        decoded.verify_at(NOW).expect("roundtrip verifies");
    }

    #[test]
    fn invite_rejects_bad_fields_and_time_boundaries() {
        let authority = authority();
        let invitee = Identity::from_seed([31u8; 32]);
        let sign = |record: MeshInvite| SignedMeshInvite::sign(&authority, record);

        let mut bad_schema = invite_record(&authority, invitee.node_id(), NOW, DAY_MS, nonce(1));
        bad_schema.schema = 2;
        assert!(matches!(sign(bad_schema), Err(MeshError::Schema(2))));

        let zero_issued = invite_record(&authority, invitee.node_id(), 0, DAY_MS, nonce(1));
        assert!(matches!(
            sign(zero_issued),
            Err(MeshError::InvalidValidity(_))
        ));

        let zero_window = MeshInvite {
            expires_unix_ms: NOW,
            ..invite_record(&authority, invitee.node_id(), NOW, DAY_MS, nonce(1))
        };
        assert!(matches!(
            sign(zero_window),
            Err(MeshError::InvalidValidity(_))
        ));

        let max_ttl = invite_record(
            &authority,
            invitee.node_id(),
            NOW,
            MAX_MESH_INVITE_TTL_MS,
            nonce(1),
        );
        let valid_max = sign(max_ttl).expect("max ttl accepted");
        valid_max
            .verify_at(NOW + MAX_MESH_INVITE_TTL_MS)
            .expect("at max expiry");
        let over_ttl = invite_record(
            &authority,
            invitee.node_id(),
            NOW,
            MAX_MESH_INVITE_TTL_MS + 1,
            nonce(1),
        );
        assert!(matches!(sign(over_ttl), Err(MeshError::InvalidValidity(_))));

        let zero_nonce = invite_record(&authority, invitee.node_id(), NOW, DAY_MS, [0u8; 16]);
        assert!(matches!(sign(zero_nonce), Err(MeshError::InvalidNonce)));

        let valid = signed_invite(&authority, &invitee, NOW, DAY_MS, 2);
        assert!(matches!(
            valid.verify_at(NOW + DAY_MS + 1),
            Err(MeshError::Expired { .. })
        ));
        let future_ok = signed_invite(&authority, &invitee, NOW, DAY_MS, 3);
        future_ok
            .verify_at(NOW - MAX_MESH_CLOCK_SKEW_MS)
            .expect("issued exactly at skew boundary is accepted");
        assert!(matches!(
            future_ok.verify_at(NOW - MAX_MESH_CLOCK_SKEW_MS - 1),
            Err(MeshError::NotYetValid { .. })
        ));
    }

    #[test]
    fn invite_rejects_tampering_foreign_authority_and_wrong_mesh_signing() {
        let authority = authority();
        let other = other_authority();
        let invitee = Identity::from_seed([31u8; 32]);
        let base = signed_invite(&authority, &invitee, NOW, DAY_MS, 7);

        let mut tampered = base.clone();
        tampered.invite.invitee = Identity::from_seed([32u8; 32]).node_id();
        assert!(matches!(
            tampered.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut tampered_mesh = base.clone();
        tampered_mesh.invite.mesh_id = mesh_of(&other);
        assert!(matches!(
            tampered_mesh.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut foreign_signature = base.clone();
        foreign_signature.signature = other.sign(b"bad").to_vec();
        assert!(matches!(
            foreign_signature.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut short = base;
        short.signature.pop();
        assert!(matches!(
            short.verify_at(NOW),
            Err(MeshError::InvalidSignatureLength(63))
        ));

        let record = MeshInvite {
            mesh_id: mesh_of(&other),
            ..invite_record(&authority, invitee.node_id(), NOW, DAY_MS, nonce(8))
        };
        assert!(matches!(
            SignedMeshInvite::sign(&authority, record),
            Err(MeshError::AuthorityMismatch)
        ));
    }

    #[test]
    fn revocation_sign_verify_and_frozen_subject_order() {
        let authority = authority();
        let node = Identity::from_seed([33u8; 32]).node_id();
        let member = signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW);
        member.verify_signature().expect("signature");
        member.verify_at(NOW).expect("valid");
        member.verify_at(NOW + 10_000_000).expect("permanent");
        let encoded = codec::encode(&member).expect("encode");
        let decoded: SignedMeshRevocation = codec::decode(&encoded).expect("decode");
        assert_eq!(decoded, member);

        let invite = signed_revocation(&authority, MeshRevocationSubject::Invite(nonce(9)), NOW);
        invite.verify_at(NOW).expect("invite revocation");
        assert_eq!(mesh_of(&authority), member.mesh_id());
        assert!(MeshRevocationSubject::Member(node) < MeshRevocationSubject::Invite(nonce(9)));
        let member_bytes = codec::encode(&MeshRevocationSubject::Member(node)).expect("member");
        let invite_bytes = codec::encode(&MeshRevocationSubject::Invite(nonce(9))).expect("invite");
        assert_eq!(member_bytes[0], 0, "Member variant index is frozen as 0");
        assert_eq!(invite_bytes[0], 1, "Invite variant index is frozen as 1");
    }

    #[test]
    fn revocation_rejects_tampering_wrong_mesh_and_future_skew() {
        let authority = authority();
        let other = other_authority();
        let subject = MeshRevocationSubject::Member(Identity::from_seed([34u8; 32]).node_id());
        let base = signed_revocation(&authority, subject, NOW);

        let mut tampered = base.clone();
        tampered.revocation.reason = RevocationReason::Retired;
        assert!(matches!(
            tampered.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut wrong_mesh = base.clone();
        wrong_mesh.revocation.mesh_id = mesh_of(&other);
        assert!(matches!(
            wrong_mesh.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut short = base.clone();
        short.signature.pop();
        assert!(matches!(
            short.verify_at(NOW),
            Err(MeshError::InvalidSignatureLength(63))
        ));

        let future = signed_revocation(
            &authority,
            MeshRevocationSubject::Invite(nonce(3)),
            NOW + MAX_MESH_CLOCK_SKEW_MS + 1,
        );
        assert!(matches!(
            future.verify_at(NOW),
            Err(MeshError::NotYetValid { .. })
        ));

        let zero_invite = MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: mesh_of(&authority),
            subject: MeshRevocationSubject::Invite([0u8; 16]),
            issued_unix_ms: NOW,
            reason: RevocationReason::Retired,
        };
        assert!(matches!(
            SignedMeshRevocation::sign(&authority, zero_invite),
            Err(MeshError::InvalidNonce)
        ));

        let foreign = MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: mesh_of(&other),
            subject,
            issued_unix_ms: NOW,
            reason: RevocationReason::Retired,
        };
        assert!(matches!(
            SignedMeshRevocation::sign(&authority, foreign),
            Err(MeshError::AuthorityMismatch)
        ));
    }

    #[test]
    fn canonicalize_mesh_revocations_handles_duplicates_losers_and_caps() {
        let authority = authority();
        let first_node = Identity::from_seed([40u8; 32]).node_id();
        let second_node = Identity::from_seed([41u8; 32]).node_id();
        let first_old =
            signed_revocation(&authority, MeshRevocationSubject::Member(first_node), NOW);
        let first_new = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(first_node),
            NOW + 100,
        );
        let second = signed_revocation(&authority, MeshRevocationSubject::Invite(nonce(4)), NOW);
        let raw = vec![
            first_new.clone(),
            second.clone(),
            first_old.clone(),
            second.clone(),
            first_new,
        ];
        let canonical =
            canonicalize_mesh_revocations(raw, mesh_of(&authority), NOW).expect("canonicalize");
        assert_eq!(canonical, vec![first_old.clone(), second.clone()]);

        // Subject ordering: Member before Invite; NodeId ascending.
        let second_old =
            signed_revocation(&authority, MeshRevocationSubject::Member(second_node), NOW);
        let ordered = canonicalize_mesh_revocations(
            vec![second.clone(), second_old.clone(), first_old.clone()],
            mesh_of(&authority),
            NOW,
        )
        .expect("ordered");
        let mut expected = vec![first_old, second_old, second];
        expected.sort_by_key(|revocation| revocation.revocation.subject);
        assert_eq!(ordered, expected);

        let mut too_many = Vec::new();
        for index in 0..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let mut seed = [0u8; 32];
            seed[0] = index;
            let node = Identity::from_seed(seed).node_id();
            too_many.push(signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node),
                NOW,
            ));
        }
        assert_eq!(too_many.len(), MAX_MESH_REVOCATIONS + 1);
        assert!(matches!(
            canonicalize_mesh_revocations(too_many, mesh_of(&authority), NOW),
            Err(MeshError::InvalidValidity(_))
        ));

        let wrong_mesh = signed_revocation(
            &other_authority(),
            MeshRevocationSubject::Member(first_node),
            NOW,
        );
        assert!(matches!(
            canonicalize_mesh_revocations(vec![wrong_mesh], mesh_of(&authority), NOW),
            Err(MeshError::MeshIdMismatch)
        ));
        let future = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(first_node),
            NOW + MAX_MESH_CLOCK_SKEW_MS + 1,
        );
        assert!(matches!(
            canonicalize_mesh_revocations(vec![future], mesh_of(&authority), NOW),
            Err(MeshError::NotYetValid { .. })
        ));
    }

    #[test]
    fn delegation_signs_for_invitee_and_binds_delegate() {
        let authority = authority();
        let invitee = Identity::from_seed([42u8; 32]);
        let delegate = Identity::from_seed([43u8; 32]).node_id();
        let invite = signed_invite(&authority, &invitee, NOW, DAY_MS, 11);
        let delegation =
            MeshDelegation::sign(&invitee, invite.clone(), delegate).expect("sign delegation");
        delegation.validate_structure().expect("structure");
        delegation.verify_at(NOW).expect("valid");
        delegation.verify_at(NOW + DAY_MS).expect("expiry boundary");

        let direct =
            MeshDelegation::sign(&invitee, invite, invitee.node_id()).expect("direct delegation");
        direct.verify_at(NOW).expect("direct valid");

        let mut tampered_delegate = delegation.clone();
        tampered_delegate.delegate = Identity::from_seed([44u8; 32]).node_id();
        assert!(matches!(
            tampered_delegate.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut tampered_proof = delegation.clone();
        tampered_proof.proof[0] ^= 0xff;
        assert!(matches!(
            tampered_proof.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));

        let mut short_proof = delegation.clone();
        short_proof.proof.pop();
        assert!(matches!(
            short_proof.verify_at(NOW),
            Err(MeshError::InvalidSignatureLength(63))
        ));

        let mut tampered_invite = delegation;
        tampered_invite.invite.invite.nonce = nonce(12);
        assert!(matches!(
            tampered_invite.verify_at(NOW),
            Err(MeshError::InvalidSignature)
        ));
    }

    #[test]
    fn delegation_rejects_wrong_signer_tampering_and_expiry() {
        let authority = authority();
        let invitee = Identity::from_seed([42u8; 32]);
        let outsider = Identity::from_seed([45u8; 32]);
        let invite = signed_invite(&authority, &invitee, NOW, DAY_MS, 13);
        assert!(matches!(
            MeshDelegation::sign(&outsider, invite.clone(), outsider.node_id()),
            Err(MeshError::InviteeMismatch(_))
        ));

        // A degenerate signed invite whose authority signature is forged cannot
        // be used for a delegation even if structure is valid.
        let mut forged_invite = invite;
        forged_invite.signature = outsider.sign(b"forged").to_vec();
        assert!(matches!(
            MeshDelegation::sign(&invitee, forged_invite, invitee.node_id()),
            Err(MeshError::InvalidSignature)
        ));

        let expired_invite = signed_invite(&authority, &invitee, NOW, DAY_MS, 14);
        let delegation =
            MeshDelegation::sign(&invitee, expired_invite, invitee.node_id()).expect("sign");
        assert!(matches!(
            delegation.verify_at(NOW + DAY_MS + 1),
            Err(MeshError::Expired { .. })
        ));

        let mut delegation = delegation;
        delegation.invite.signature.pop();
        assert!(matches!(
            delegation.validate_structure(),
            Err(MeshError::InvalidSignatureLength(63))
        ));
    }

    #[test]
    fn mesh_member_and_view_validation() {
        let authority = authority();
        let alice = Identity::from_seed([50u8; 32]);
        let member = member_for(&authority, &alice, NOW, 20);
        member
            .validate_structure(mesh_of(&authority))
            .expect("valid structure");
        member
            .verify_at(mesh_of(&authority), NOW)
            .expect("valid member");
        assert!(matches!(
            member.verify_at(mesh_of(&other_authority()), NOW),
            Err(MeshError::MeshIdMismatch)
        ));

        let mut wrong_invitee = member.clone();
        wrong_invitee.invite.invite.invitee = Identity::from_seed([51u8; 32]).node_id();
        // Signature was made over the original invitee; structural mismatch is
        // checked before signature verification.
        assert!(matches!(
            wrong_invitee.validate_structure(mesh_of(&authority)),
            Err(MeshError::InviteeMismatch(_))
        ));

        let mut wrong_mesh = member.clone();
        wrong_mesh.invite.invite.mesh_id = mesh_of(&other_authority());
        assert!(matches!(
            wrong_mesh.validate_structure(mesh_of(&authority)),
            Err(MeshError::MeshIdMismatch)
        ));

        let mut bad_manifest_sig = member.clone();
        bad_manifest_sig.manifest.signature.pop();
        assert!(matches!(
            bad_manifest_sig.validate_structure(mesh_of(&authority)),
            Err(MeshError::InvalidSignatureLength(63))
        ));

        let mut bad_invite_sig = member;
        bad_invite_sig.invite.signature.pop();
        assert!(matches!(
            bad_invite_sig.validate_structure(mesh_of(&authority)),
            Err(MeshError::InvalidSignatureLength(63))
        ));

        let view = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: Vec::new(),
            revocations: Vec::new(),
        };
        view.validate_structure().expect("empty view valid");

        let over_members = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: (0..=u8::try_from(MAX_MESH_MEMBERS).expect("fits"))
                .map(|index| {
                    let mut seed = [0u8; 32];
                    seed[0] = index;
                    let identity = Identity::from_seed(seed);
                    member_for(&authority, &identity, NOW, index.wrapping_add(1).max(1))
                })
                .collect(),
            revocations: Vec::new(),
        };
        assert!(matches!(
            over_members.validate_structure(),
            Err(MeshError::InvalidValidity(_))
        ));
    }

    #[test]
    fn view_verification_ignores_invalid_and_revoked_records() {
        let authority = authority();
        let other = other_authority();
        let alice = Identity::from_seed([52u8; 32]);
        let bob = Identity::from_seed([53u8; 32]);
        let carol = Identity::from_seed([54u8; 32]);
        let dave = Identity::from_seed([55u8; 32]);
        let alice_member = member_for(&authority, &alice, NOW, 30);
        let bob_member = member_for(&authority, &bob, NOW, 31);
        let carol_member = member_for(&authority, &carol, NOW, 32);
        let dave_member = member_for(&authority, &dave, NOW, 35);

        let bob_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(bob.node_id()),
            NOW,
        );
        let mut tampered_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(dave.node_id()),
            NOW,
        );
        tampered_revocation.signature[0] ^= 0xff;
        let invite_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Invite(carol_member.invite_nonce()),
            NOW,
        );
        let foreign_member = member_for(&other, &alice, NOW, 33);
        let expired_identity = Identity::from_seed([57u8; 32]);
        let expired_member = MeshMember {
            invite: SignedMeshInvite::sign(
                &authority,
                MeshInvite {
                    schema: MESH_SCHEMA_V1,
                    mesh_id: mesh_of(&authority),
                    invitee: expired_identity.node_id(),
                    issued_unix_ms: NOW - 100,
                    expires_unix_ms: NOW - 1,
                    nonce: nonce(34),
                },
            )
            .expect("expired invite"),
            manifest: manifest(&expired_identity, NOW),
        };

        let view = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: vec![
                foreign_member,
                alice_member.clone(),
                bob_member,
                carol_member,
                dave_member.clone(),
                expired_member,
            ],
            revocations: vec![
                tampered_revocation,
                bob_revocation,
                invite_revocation,
                signed_revocation(&other, MeshRevocationSubject::Member(alice.node_id()), NOW),
            ],
        };
        let verified = view.verified_members_at(NOW);
        assert_eq!(verified, vec![alice_member.clone(), dave_member]);
        assert_eq!(
            view.verified_manifests_at(NOW),
            vec![
                manifest(&alice, NOW).manifest,
                manifest(&dave, NOW).manifest
            ]
        );
    }

    #[test]
    fn cache_member_freshness_and_equal_issue_tie_break() {
        let authority = authority();
        let alice = Identity::from_seed([56u8; 32]);
        let (mut cache, base) = cache_with_member(&authority, &alice, 40);
        assert_eq!(
            cache.observe_member(base.clone(), NOW).expect("repeat"),
            ObserveOutcome::Unchanged
        );

        let newer = MeshMember {
            invite: signed_invite(&authority, &alice, NOW + 1_000, DAY_MS, 41),
            manifest: manifest(&alice, NOW + 1_000),
        };
        assert_eq!(
            cache
                .observe_member(newer.clone(), NOW + 1_000)
                .expect("newer"),
            ObserveOutcome::Updated
        );
        assert_eq!(
            cache
                .observe_member(base.clone(), NOW + 1_000)
                .expect("rollback"),
            ObserveOutcome::Stale
        );
        assert_eq!(cache.members_at(NOW + 1_000), vec![newer]);

        // Equal manifest issue: two signed invites (same manifest) tie-break by
        // smaller (manifest signature, invite signature), order-independent.
        let invite_a = signed_invite(&authority, &alice, NOW + 2_000, DAY_MS, 42);
        let invite_b = signed_invite(&authority, &alice, NOW + 2_000, DAY_MS, 43);
        let member_a = MeshMember {
            invite: invite_a,
            manifest: manifest(&alice, NOW + 2_000),
        };
        let member_b = MeshMember {
            invite: invite_b,
            manifest: member_a.manifest.clone(),
        };
        assert_ne!(member_a.invite.signature, member_b.invite.signature);
        let expected = if member_a.invite.signature < member_b.invite.signature {
            member_a.clone()
        } else {
            member_b.clone()
        };
        let mut ab = MeshDirectoryCache::new(mesh_of(&authority));
        ab.observe_member(member_a.clone(), NOW + 2_000).expect("a");
        ab.observe_member(member_b.clone(), NOW + 2_000).expect("b");
        let mut ba = MeshDirectoryCache::new(mesh_of(&authority));
        ba.observe_member(member_b, NOW + 2_000).expect("b");
        ba.observe_member(member_a, NOW + 2_000).expect("a");
        assert_eq!(ab.members_at(NOW + 2_000), vec![expected.clone()]);
        assert_eq!(ba.members_at(NOW + 2_000), vec![expected]);
    }

    #[test]
    fn cache_member_capacity_prunes_expired_and_pins_own_slot() {
        let authority = authority();
        let pinned = Identity::from_seed([200u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        cache.pin_self(pinned.node_id(), nonce(200)).expect("pin");
        let own = member_for(&authority, &pinned, NOW, 200);
        assert_eq!(
            cache.observe_member(own.clone(), NOW).expect("own"),
            ObserveOutcome::Accepted
        );

        let later = NOW + DAY_MS + 1_000;
        for index in 1..=u8::try_from(MAX_MESH_MEMBERS).expect("fits") {
            let identity = Identity::from_seed([index; 32]);
            let member = member_for(&authority, &identity, later, index);
            assert_eq!(
                cache.observe_member(member, later).expect("remote"),
                ObserveOutcome::Accepted
            );
        }
        assert_eq!(cache.member_count(), MAX_MESH_MEMBERS + 1);

        // Expired own member survives pruning; 65th remote is refused.
        let extra_identity = Identity::from_seed([201u8; 32]);
        let extra = member_for(&authority, &extra_identity, later, 201);
        assert_eq!(
            cache.observe_member(extra, later).expect("extra"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.member_count(), MAX_MESH_MEMBERS + 1);
        assert!(!cache.pinned_member_active(later), "own invite expired");

        // Refresh own membership with the pinned nonce -> active again.
        let own_refreshed = MeshMember {
            invite: signed_invite(&authority, &pinned, later, DAY_MS, 200),
            manifest: manifest(&pinned, later),
        };
        assert_eq!(
            cache.observe_member(own_refreshed, later).expect("refresh"),
            ObserveOutcome::Updated
        );
        assert!(cache.pinned_member_active(later));
        assert_eq!(cache.member_count(), MAX_MESH_MEMBERS + 1);

        // A fresh remote with expired remote entries prunes only remote ones.
        let mut pruning = MeshDirectoryCache::new(mesh_of(&authority));
        let pinned_id = Identity::from_seed([203u8; 32]);
        pruning
            .pin_self(pinned_id.node_id(), nonce(203))
            .expect("pin");
        // Fill 63 fresh remotes + 1 short-lived remote + own = 65.
        for index in 1..=63u8 {
            let identity = Identity::from_seed([index; 32]);
            pruning
                .observe_member(member_for(&authority, &identity, NOW, index), NOW)
                .expect("remote");
        }
        let short = Identity::from_seed([210u8; 32]);
        let short_member = MeshMember {
            invite: signed_invite(&authority, &short, NOW, 10, 210),
            manifest: manifest(&short, NOW),
        };
        assert_eq!(
            pruning.observe_member(short_member, NOW).expect("short"),
            ObserveOutcome::Accepted
        );
        let pinned_member = member_for(&authority, &pinned_id, NOW, 203);
        assert_eq!(
            pruning.observe_member(pinned_member, NOW).expect("pinned"),
            ObserveOutcome::Accepted
        );
        let new_remote = Identity::from_seed([211u8; 32]);
        assert_eq!(
            pruning
                .observe_member(
                    member_for(&authority, &new_remote, NOW + 100, 211),
                    NOW + 100,
                )
                .expect("new remote after prune"),
            ObserveOutcome::Accepted
        );
        assert_eq!(pruning.member_count(), MAX_MESH_MEMBERS + 1);
        assert!(pruning.pinned_member_active(NOW + 100));
        assert_eq!(cache.member_count(), MAX_MESH_MEMBERS + 1);
    }

    #[test]
    fn cache_pinned_node_rejects_different_invite_nonce() {
        let authority = authority();
        let pinned = Identity::from_seed([60u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        cache.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        // First pin wins.
        cache
            .pin_self(Identity::from_seed([61u8; 32]).node_id(), nonce(61))
            .expect("pin");
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));

        assert_eq!(
            cache
                .observe_member(member_for(&authority, &pinned, NOW, 60), NOW)
                .expect("pinned member"),
            ObserveOutcome::Accepted
        );
        let different = MeshMember {
            invite: signed_invite(&authority, &pinned, NOW + 1_000, DAY_MS, 62),
            manifest: manifest(&pinned, NOW + 1_000),
        };
        assert!(matches!(
            cache.observe_member(different.clone(), NOW + 1_000),
            Err(MeshError::PinnedInviteMismatch)
        ));
        assert_eq!(cache.member_count(), 1);
        assert_eq!(
            cache
                .members_at(NOW + 1_000)
                .iter()
                .find(|member| member.node_id() == pinned.node_id())
                .expect("pinned member")
                .invite_nonce(),
            nonce(60),
            "pinned invite nonce must not be replaced"
        );

        // merge_view skips the pinned mismatch without failing the whole view.
        let other = Identity::from_seed([63u8; 32]);
        let view = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: vec![different, member_for(&authority, &other, NOW + 1_000, 63)],
            revocations: Vec::new(),
        };
        let outcome = cache.merge_view(view, NOW + 1_000).expect("merge succeeds");
        assert!(outcome.revoked_subjects().is_empty());
        assert_eq!(cache.member_count(), 2);
        assert!(cache.is_active_member(other.node_id(), NOW + 1_000));
        assert_eq!(
            cache
                .members_at(NOW + 1_000)
                .iter()
                .find(|member| member.node_id() == pinned.node_id())
                .expect("pinned member")
                .invite_nonce(),
            nonce(60)
        );
    }

    #[test]
    fn cache_revocation_canonical_and_removes_member_or_invite() {
        let authority = authority();
        let alice = Identity::from_seed([64u8; 32]);
        let bob = Identity::from_seed([65u8; 32]);
        let (mut cache, _) = cache_with_member(&authority, &alice, 70);
        let bob_member = member_for(&authority, &bob, NOW, 71);
        cache.observe_member(bob_member.clone(), NOW).expect("bob");

        let old = SignedMeshRevocation::sign(
            &authority,
            MeshRevocation {
                schema: MESH_SCHEMA_V1,
                mesh_id: mesh_of(&authority),
                subject: MeshRevocationSubject::Member(alice.node_id()),
                issued_unix_ms: NOW,
                reason: RevocationReason::Retired,
            },
        )
        .expect("old");
        let newer = SignedMeshRevocation::sign(
            &authority,
            MeshRevocation {
                schema: MESH_SCHEMA_V1,
                mesh_id: mesh_of(&authority),
                subject: MeshRevocationSubject::Member(alice.node_id()),
                issued_unix_ms: NOW + 10,
                reason: RevocationReason::Compromised,
            },
        )
        .expect("newer");
        assert_eq!(
            cache
                .observe_revocation(newer.clone(), NOW + 10)
                .expect("newer"),
            ObserveOutcome::Accepted
        );
        assert!(!cache.is_active_member(alice.node_id(), NOW + 10));
        assert_eq!(
            cache
                .observe_revocation(old.clone(), NOW + 10)
                .expect("old"),
            ObserveOutcome::Updated
        );
        assert_eq!(cache.revocations(), vec![old.clone()]);
        assert_eq!(
            cache.observe_revocation(newer, NOW + 10).expect("loser"),
            ObserveOutcome::Stale
        );
        assert_eq!(
            cache
                .observe_revocation(old.clone(), NOW + 10)
                .expect("repeat"),
            ObserveOutcome::Unchanged
        );
        // Revoked node cannot be re-added.
        assert_eq!(
            cache
                .observe_member(member_for(&authority, &alice, NOW + 20, 72), NOW + 20)
                .expect("revoked member"),
            ObserveOutcome::Revoked
        );
        // Earlier reason is retained canonically.
        assert_eq!(old.revocation.reason, RevocationReason::Retired);

        // Invite-nonce revocation removes the member carrying that nonce.
        let invite_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Invite(bob_member.invite_nonce()),
            NOW,
        );
        assert_eq!(
            cache
                .observe_revocation(invite_revocation.clone(), NOW)
                .expect("invite revocation"),
            ObserveOutcome::Accepted
        );
        assert!(!cache.is_active_member(bob.node_id(), NOW));
        assert!(cache.is_revoked(bob.node_id(), bob_member.invite_nonce()));
        assert_eq!(
            cache
                .observe_member(bob_member, NOW)
                .expect("revoked invite member"),
            ObserveOutcome::Revoked
        );
        assert_eq!(cache.revocation_count(), 2);
    }

    #[test]
    fn cache_revocation_capacity_tombstone_prevents_next_merge_resurrection() {
        let authority = authority();
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        // Fill 64 remote revocation records.
        for index in 1..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            assert_eq!(
                cache
                    .observe_revocation(
                        signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                        NOW,
                    )
                    .expect("fill"),
                ObserveOutcome::Accepted
            );
        }
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);
        assert_eq!(cache.tombstone_count(), 0);

        let target = Identity::from_seed([220u8; 32]);
        let target_member = member_for(&authority, &target, NOW, 220);
        // Cannot cache member before revoking? Inserting target as member is
        // allowed at capacity? member cache has room (64 max, 0 used).
        assert_eq!(
            cache
                .observe_member(target_member.clone(), NOW)
                .expect("member"),
            ObserveOutcome::Accepted
        );
        let revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(target.node_id()),
            NOW,
        );
        assert_eq!(
            cache
                .observe_revocation(revocation.clone(), NOW)
                .expect("revoke"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);
        assert_eq!(cache.tombstone_count(), 1);
        assert!(!cache.is_active_member(target.node_id(), NOW));
        assert!(cache.is_revoked(target.node_id(), target_member.invite_nonce()));

        // Next merge offering the member without the revocation cannot
        // resurrect it because the tombstone floor remembers the subject.
        let resurrect = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: vec![target_member.clone()],
            revocations: Vec::new(),
        };
        let outcome = cache.merge_view(resurrect, NOW).expect("merge");
        assert!(outcome.revoked_subjects().is_empty());
        assert!(!cache.is_active_member(target.node_id(), NOW));

        // Offering both member and revocation skips the member.
        let mut same_merge = MeshDirectoryCache::new(mesh_of(&authority));
        for index in 1..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            same_merge
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                    NOW,
                )
                .expect("fill");
        }
        let outcome = same_merge
            .merge_view(
                MeshDirectoryView {
                    mesh_id: mesh_of(&authority),
                    members: vec![target_member],
                    revocations: vec![revocation],
                },
                NOW,
            )
            .expect("same merge");
        assert!(outcome.revokes_member(target.node_id(), nonce(220)));
        assert!(!same_merge.is_active_member(target.node_id(), NOW));
        assert_eq!(same_merge.tombstone_count(), 1);
    }

    #[test]
    fn cache_tombstone_floor_full_merge_outcome_still_denies_member() {
        let authority = authority();
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        for index in 1..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            cache
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                    NOW,
                )
                .expect("fill stored");
        }
        for index in 100..100 + u8::try_from(MAX_MESH_REVOCATION_TOMBSTONES).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            assert_eq!(
                cache
                    .observe_revocation(
                        signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                        NOW,
                    )
                    .expect("fill tombstone"),
                ObserveOutcome::CapacityReached
            );
        }
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);
        assert_eq!(cache.tombstone_count(), MAX_MESH_REVOCATION_TOMBSTONES);

        let extra = Identity::from_seed([230u8; 32]);
        let extra_member = member_for(&authority, &extra, NOW, 230);
        let revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(extra.node_id()),
            NOW,
        );
        // Beyond both caps: tombstone not stored, but the merge outcome still
        // reports the valid revocation and skips the member in this merge.
        let outcome = cache
            .merge_view(
                MeshDirectoryView {
                    mesh_id: mesh_of(&authority),
                    members: vec![extra_member.clone()],
                    revocations: vec![revocation],
                },
                NOW,
            )
            .expect("merge beyond floor");
        assert!(outcome.revokes_member(extra.node_id(), extra_member.invite_nonce()));
        assert!(!cache.is_active_member(extra.node_id(), NOW));
        assert_eq!(cache.tombstone_count(), MAX_MESH_REVOCATION_TOMBSTONES);
        // Once forgotten after the merge (floor full), a later member-only
        // offer can be accepted: documented bounded residual.
        cache
            .merge_view(
                MeshDirectoryView {
                    mesh_id: mesh_of(&authority),
                    members: vec![extra_member],
                    revocations: Vec::new(),
                },
                NOW,
            )
            .expect("later merge");
        assert!(cache.is_active_member(extra.node_id(), NOW));
    }

    #[test]
    fn cache_pinned_self_revocations_bypass_full_capacity_and_floor() {
        let authority = authority();
        let pinned = Identity::from_seed([231u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        cache.pin_self(pinned.node_id(), nonce(231)).expect("pin");
        cache
            .observe_member(member_for(&authority, &pinned, NOW, 231), NOW)
            .expect("own member");
        for index in 1..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            cache
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                    NOW,
                )
                .expect("fill stored");
        }
        for index in 100..100 + u8::try_from(MAX_MESH_REVOCATION_TOMBSTONES).expect("fits") {
            let node = Identity::from_seed([index; 32]).node_id();
            cache
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                    NOW,
                )
                .expect("fill floor");
        }
        assert_eq!(cache.tombstone_count(), MAX_MESH_REVOCATION_TOMBSTONES);
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);

        let own_member_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(pinned.node_id()),
            NOW,
        );
        assert_eq!(
            cache
                .observe_revocation(own_member_revocation.clone(), NOW)
                .expect("pinned member revocation"),
            ObserveOutcome::Accepted
        );
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS + 1);
        assert_eq!(cache.tombstone_count(), MAX_MESH_REVOCATION_TOMBSTONES);
        assert!(cache.is_revoked(pinned.node_id(), nonce(231)));
        assert!(!cache.pinned_member_active(NOW));
        assert!(!cache.is_active_member(pinned.node_id(), NOW));

        let own_invite_revocation =
            signed_revocation(&authority, MeshRevocationSubject::Invite(nonce(231)), NOW);
        assert_eq!(
            cache
                .observe_revocation(own_invite_revocation, NOW)
                .expect("pinned invite revocation"),
            ObserveOutcome::Accepted
        );
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS + 2);
        // A fresh remote revocation is still capacity-rejected.
        let extra = Identity::from_seed([232u8; 32]).node_id();
        assert_eq!(
            cache
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(extra), NOW),
                    NOW,
                )
                .expect("extra remote"),
            ObserveOutcome::CapacityReached
        );
        // Pinned member cannot be replaced in absentia (manifest re-add).
        let resurrect = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: vec![member_for(&authority, &pinned, NOW + 1, 233)],
            revocations: Vec::new(),
        };
        assert!(
            cache
                .merge_view(resurrect, NOW + 1)
                .expect("merge")
                .revoked_subjects()
                .is_empty()
        );
        assert!(!cache.is_active_member(pinned.node_id(), NOW + 1));
    }

    #[test]
    fn cache_old_invite_revoked_new_invite_readmitted_but_member_revocation_blocks() {
        let authority = authority();
        let alice = Identity::from_seed([66u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        let old_member = member_for(&authority, &alice, NOW, 80);
        cache.observe_member(old_member.clone(), NOW).expect("old");
        let _ = cache
            .observe_revocation(
                signed_revocation(
                    &authority,
                    MeshRevocationSubject::Invite(old_member.invite_nonce()),
                    NOW,
                ),
                NOW,
            )
            .expect("revoke old invite");
        assert!(!cache.is_active_member(alice.node_id(), NOW));
        let new_member = MeshMember {
            invite: signed_invite(&authority, &alice, NOW + 1_000, DAY_MS, 81),
            manifest: manifest(&alice, NOW + 1_000),
        };
        assert_eq!(
            cache
                .observe_member(new_member.clone(), NOW + 1_000)
                .expect("new invite"),
            ObserveOutcome::Accepted
        );
        assert!(cache.is_active_member(alice.node_id(), NOW + 1_000));
        // Member revocation blocks any invite.
        cache
            .observe_revocation(
                signed_revocation(
                    &authority,
                    MeshRevocationSubject::Member(alice.node_id()),
                    NOW + 1_000,
                ),
                NOW + 1_000,
            )
            .expect("member revocation");
        let newest_member = MeshMember {
            invite: signed_invite(&authority, &alice, NOW + 2_000, DAY_MS, 82),
            manifest: manifest(&alice, NOW + 2_000),
        };
        assert_eq!(
            cache
                .observe_member(newest_member, NOW + 2_000)
                .expect("member revoked"),
            ObserveOutcome::Revoked
        );
    }

    #[test]
    fn merge_view_rejects_wrong_mesh_without_mutation_and_skips_invalid() {
        let authority = authority();
        let other = other_authority();
        let alice = Identity::from_seed([67u8; 32]);
        let bob = Identity::from_seed([68u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        let foreign_view = MeshDirectoryView {
            mesh_id: mesh_of(&other),
            members: vec![member_for(&other, &alice, NOW, 90)],
            revocations: vec![signed_revocation(
                &other,
                MeshRevocationSubject::Member(bob.node_id()),
                NOW,
            )],
        };
        assert!(matches!(
            cache.merge_view(foreign_view, NOW),
            Err(MeshError::MeshIdMismatch)
        ));
        assert_eq!(cache.member_count(), 0);
        assert_eq!(cache.revocation_count(), 0);
        assert_eq!(cache.tombstone_count(), 0);

        let valid_member = member_for(&authority, &alice, NOW, 91);
        let mut tampered_member = member_for(&authority, &bob, NOW, 92);
        tampered_member.invite.signature[0] ^= 0xff;
        let mut tampered_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(bob.node_id()),
            NOW,
        );
        tampered_revocation.signature[0] ^= 0xff;
        let view = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: vec![valid_member.clone(), tampered_member],
            revocations: vec![tampered_revocation],
        };
        let outcome = cache.merge_view(view, NOW).expect("merge");
        assert!(outcome.revoked_subjects().is_empty());
        assert_eq!(cache.member_count(), 1);
        assert!(!cache.is_revoked(bob.node_id(), nonce(92)));
        assert!(cache.is_active_member(alice.node_id(), NOW));
    }

    #[test]
    fn cache_views_expire_and_filter_and_are_sorted() {
        let authority = authority();
        let first = Identity::from_seed([241u8; 32]);
        let second = Identity::from_seed([242u8; 32]);
        let mut expected_nodes = vec![first.node_id(), second.node_id()];
        expected_nodes.sort();

        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        cache
            .observe_member(member_for(&authority, &second, NOW, 101), NOW)
            .expect("second");
        cache
            .observe_member(member_for(&authority, &first, NOW, 102), NOW)
            .expect("first");
        let ids: Vec<NodeId> = cache
            .members_at(NOW)
            .iter()
            .map(MeshMember::node_id)
            .collect();
        assert_eq!(ids, expected_nodes);
        let manifest_ids: Vec<NodeId> = cache
            .manifests_at(NOW)
            .iter()
            .map(|manifest| manifest.node_id)
            .collect();
        assert_eq!(manifest_ids, expected_nodes);

        // Expired members/manifests are filtered without pruning.
        let later = NOW + DAY_MS + 1;
        assert!(cache.members_at(later).is_empty());
        assert!(cache.directory_view_at(later).members.is_empty());
        assert_eq!(cache.member_count(), 2);

        // Revocations sorted by subject.
        let first_revocation =
            signed_revocation(&authority, MeshRevocationSubject::Invite(nonce(1)), NOW);
        let second_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(first.node_id()),
            NOW,
        );
        cache
            .observe_revocation(first_revocation.clone(), NOW)
            .expect("invite revocation");
        cache
            .observe_revocation(second_revocation.clone(), NOW)
            .expect("member revocation");
        assert_eq!(cache.revocations().len(), 2);
        let subjects: Vec<MeshRevocationSubject> = cache
            .revocations()
            .iter()
            .map(|revocation| revocation.revocation.subject)
            .collect();
        let mut expected = vec![
            second_revocation.revocation.subject,
            first_revocation.revocation.subject,
        ];
        expected.sort();
        assert_eq!(subjects, expected);
        assert_eq!(cache.directory_view_at(NOW).mesh_id, mesh_of(&authority));
        assert_eq!(cache.pinned_self(), None);
        assert!(!cache.pinned_member_active(NOW));
    }

    #[test]
    fn pin_self_reconciles_pre_existing_different_nonce_member() {
        let authority = authority();
        let node = Identity::from_seed([70u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        assert_eq!(
            cache
                .observe_member(member_for(&authority, &node, NOW, 70), NOW)
                .expect("pre-pin member"),
            ObserveOutcome::Accepted
        );
        assert!(cache.is_active_member(node.node_id(), NOW));
        cache.pin_self(node.node_id(), nonce(71)).expect("pin");
        assert_eq!(cache.member_count(), 0, "mismatched pre-pin member dropped");
        assert!(!cache.pinned_member_active(NOW));
        assert!(!cache.is_active_member(node.node_id(), NOW));
        assert!(matches!(
            cache.observe_member(member_for(&authority, &node, NOW, 70), NOW),
            Err(MeshError::PinnedInviteMismatch)
        ));
        assert_eq!(
            cache
                .observe_member(member_for(&authority, &node, NOW, 71), NOW)
                .expect("pinned nonce member"),
            ObserveOutcome::Accepted
        );
        assert!(cache.pinned_member_active(NOW));
        assert!(cache.is_active_member(node.node_id(), NOW));
    }

    #[test]
    fn equal_issue_revocations_tie_break_order_independent() {
        let authority = authority();
        let subject = MeshRevocationSubject::Member(Identity::from_seed([71u8; 32]).node_id());
        let retired = SignedMeshRevocation::sign(
            &authority,
            MeshRevocation {
                schema: MESH_SCHEMA_V1,
                mesh_id: mesh_of(&authority),
                subject,
                issued_unix_ms: NOW,
                reason: RevocationReason::Retired,
            },
        )
        .expect("retired");
        let compromised = SignedMeshRevocation::sign(
            &authority,
            MeshRevocation {
                schema: MESH_SCHEMA_V1,
                mesh_id: mesh_of(&authority),
                subject,
                issued_unix_ms: NOW,
                reason: RevocationReason::Compromised,
            },
        )
        .expect("compromised");
        assert_ne!(retired.signature, compromised.signature);
        let expected = if retired.signature < compromised.signature {
            retired.clone()
        } else {
            compromised.clone()
        };
        let loser = if expected == retired {
            compromised.clone()
        } else {
            retired.clone()
        };

        assert_eq!(
            canonicalize_mesh_revocations(
                vec![retired.clone(), compromised.clone()],
                mesh_of(&authority),
                NOW
            )
            .expect("canonicalize both"),
            vec![expected.clone()]
        );
        assert_eq!(
            canonicalize_mesh_revocations(
                vec![compromised.clone(), retired.clone()],
                mesh_of(&authority),
                NOW
            )
            .expect("canonicalize reverse"),
            vec![expected.clone()]
        );

        for order in [
            [retired.clone(), compromised.clone()],
            [compromised.clone(), retired.clone()],
        ] {
            let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
            cache
                .observe_revocation(order[0].clone(), NOW)
                .expect("first");
            let _ = cache
                .observe_revocation(order[1].clone(), NOW)
                .expect("second");
            assert_eq!(cache.revocations(), vec![expected.clone()]);
            assert_eq!(
                cache.observe_revocation(loser.clone(), NOW).expect("loser"),
                ObserveOutcome::Stale
            );
        }
    }

    #[test]
    fn revocation_skew_boundary_and_tombstoned_invite_blocks_member() {
        let authority = authority();
        let exact = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(Identity::from_seed([72u8; 32]).node_id()),
            NOW + MAX_MESH_CLOCK_SKEW_MS,
        );
        exact
            .verify_at(NOW)
            .expect("issued exactly at skew boundary accepted");

        let mut cache = MeshDirectoryCache::new(mesh_of(&authority));
        for index in 1..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits") {
            let mut seed = [0u8; 32];
            seed[0] = index;
            let node = Identity::from_seed(seed).node_id();
            cache
                .observe_revocation(
                    signed_revocation(&authority, MeshRevocationSubject::Member(node), NOW),
                    NOW,
                )
                .expect("fill stored");
        }
        let target = Identity::from_seed([221u8; 32]);
        let target_member = member_for(&authority, &target, NOW, 221);
        let invite_revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Invite(target_member.invite_nonce()),
            NOW,
        );
        assert_eq!(
            cache
                .observe_revocation(invite_revocation, NOW)
                .expect("invite revocation at capacity"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.tombstone_count(), 1);
        // Tombstones are local-only: not part of directory view revocations.
        assert_eq!(cache.revocations().len(), MAX_MESH_REVOCATIONS);
        assert_eq!(
            cache.directory_view_at(NOW).revocations.len(),
            MAX_MESH_REVOCATIONS
        );
        let outcome = cache
            .merge_view(
                MeshDirectoryView {
                    mesh_id: mesh_of(&authority),
                    members: vec![target_member],
                    revocations: Vec::new(),
                },
                NOW,
            )
            .expect("merge member only");
        assert!(outcome.revoked_subjects().is_empty());
        assert!(!cache.is_active_member(target.node_id(), NOW));
        assert!(
            !cache
                .members_at(NOW)
                .iter()
                .any(|m| m.node_id() == target.node_id())
        );
    }

    #[test]
    fn view_rejects_overcap_revocations_and_wrong_mesh_revocation() {
        let authority = authority();
        let other = other_authority();
        let mut over = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: Vec::new(),
            revocations: (0..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits"))
                .map(|index| {
                    let mut seed = [0u8; 32];
                    seed[0] = index;
                    signed_revocation(
                        &authority,
                        MeshRevocationSubject::Member(Identity::from_seed(seed).node_id()),
                        NOW,
                    )
                })
                .collect(),
        };
        assert!(matches!(
            over.validate_structure(),
            Err(MeshError::InvalidValidity(_))
        ));
        over.revocations.pop();
        over.validate_structure().expect("64 revocations valid");

        let wrong_mesh = MeshDirectoryView {
            mesh_id: mesh_of(&authority),
            members: Vec::new(),
            revocations: vec![signed_revocation(
                &other,
                MeshRevocationSubject::Member(Identity::from_seed([73u8; 32]).node_id()),
                NOW,
            )],
        };
        assert!(matches!(
            wrong_mesh.validate_structure(),
            Err(MeshError::MeshIdMismatch)
        ));
    }
    fn revocation_for(
        authority: &Identity,
        subject: MeshRevocationSubject,
        issued: u64,
    ) -> SignedMeshRevocation {
        signed_revocation(authority, subject, issued)
    }

    #[test]
    fn mesh_cache_snapshot_roundtrips_tombstones_and_pinned_self() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let pinned = Identity::from_seed([70u8; 32]);
        let remote = Identity::from_seed([71u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_id);
        cache.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        cache
            .observe_member(member_for(&authority, &pinned, base, 60), base)
            .expect("own member");
        cache
            .observe_member(member_for(&authority, &remote, base, 61), base)
            .expect("remote member");
        for index in 0..MAX_MESH_REVOCATIONS {
            let identity = unique_identity(index as u32 + 1);
            assert_eq!(
                cache
                    .observe_revocation(
                        revocation_for(
                            &authority,
                            MeshRevocationSubject::Member(identity.node_id()),
                            base,
                        ),
                        base,
                    )
                    .expect("remote revocation"),
                ObserveOutcome::Accepted
            );
        }
        let tombstoned = unique_identity(10_000);
        assert_eq!(
            cache
                .observe_revocation(
                    revocation_for(
                        &authority,
                        MeshRevocationSubject::Member(tombstoned.node_id()),
                        base,
                    ),
                    base,
                )
                .expect("tombstone"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.tombstone_count(), 1);
        assert!(cache.is_revoked(tombstoned.node_id(), nonce(99)));
        let expected = cache.snapshot_state();
        cache.attach_store(Arc::clone(&store)).expect("attach");
        drop(cache);

        let mut cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        assert_eq!(cache.snapshot_state(), expected);
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));
        assert!(cache.is_revoked(tombstoned.node_id(), nonce(99)));
        assert_eq!(cache.tombstone_count(), 1);
        let older = member_for(&authority, &remote, base - 1_000, 61);
        assert_eq!(
            cache.observe_member(older, base).expect("stale"),
            ObserveOutcome::Stale
        );
        drop(cache);

        let later = base + 2 * DAY_MS;
        let cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, later).expect("later");
        assert_eq!(cache.snapshot_state(), expected);
        assert!(cache.member(remote.node_id()).is_some());
        assert!(
            cache
                .members_at(later)
                .iter()
                .all(|m| m.node_id() != remote.node_id())
        );
    }

    #[test]
    fn mesh_cache_pinned_member_and_invite_revocations_roundtrip_at_capacity() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let pinned = Identity::from_seed([70u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_id);
        cache.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        for index in 0..MAX_MESH_REVOCATIONS {
            let identity = unique_identity(index as u32 + 1);
            cache
                .observe_revocation(
                    revocation_for(
                        &authority,
                        MeshRevocationSubject::Member(identity.node_id()),
                        base,
                    ),
                    base,
                )
                .expect("remote revocation");
        }
        cache
            .observe_revocation(
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(pinned.node_id()),
                    base,
                ),
                base,
            )
            .expect("pinned member revocation");
        cache
            .observe_revocation(
                revocation_for(&authority, MeshRevocationSubject::Invite(nonce(60)), base),
                base,
            )
            .expect("pinned invite revocation");
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS + 2);
        let expected = cache.snapshot_state();
        cache.attach_store(Arc::clone(&store)).expect("attach");
        drop(cache);
        let cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        assert_eq!(cache.snapshot_state(), expected);
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS + 2);
    }

    #[test]
    fn mesh_cache_restore_rejects_invalid_states() {
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let base = wall_now();
        let pinned = Identity::from_seed([70u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_id);
        cache.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        cache
            .observe_member(member_for(&authority, &pinned, base, 60), base)
            .expect("member");
        let valid = cache.snapshot_state();
        MeshDirectoryCache::from_state(valid.clone(), mesh_id, base).expect("valid");

        let mut wrong_schema = valid.clone();
        wrong_schema.schema = 2;
        assert!(matches!(
            MeshDirectoryCache::from_state(wrong_schema, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));
        assert!(matches!(
            MeshDirectoryCache::from_state(valid.clone(), mesh_of(&other_authority()), base),
            Err(MeshError::MeshIdMismatch)
        ));

        let mut pinned_pair = valid.clone();
        pinned_pair.pinned_invite = None;
        assert!(matches!(
            MeshDirectoryCache::from_state(pinned_pair, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));
        let mut zero_pin = valid.clone();
        zero_pin.pinned_invite = Some([0u8; 16]);
        assert!(matches!(
            MeshDirectoryCache::from_state(zero_pin, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let mut duplicate_member = valid.clone();
        duplicate_member
            .members
            .push(duplicate_member.members[0].clone());
        assert!(matches!(
            MeshDirectoryCache::from_state(duplicate_member, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let mut over_members = valid.clone();
        over_members.pinned_node = None;
        over_members.pinned_invite = None;
        over_members.members = (0..=MAX_MESH_MEMBERS)
            .map(|index| {
                let identity = unique_identity(index as u32 + 100);
                member_for(&authority, &identity, base, (index % 250 + 1) as u8)
            })
            .collect();
        assert!(matches!(
            MeshDirectoryCache::from_state(over_members, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let mut over_revocations = valid.clone();
        over_revocations.pinned_node = None;
        over_revocations.pinned_invite = None;
        over_revocations.members.clear();
        over_revocations.revocations = (0..MAX_MESH_REVOCATIONS + 3)
            .map(|index| {
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(unique_identity(index as u32 + 1).node_id()),
                    base,
                )
            })
            .collect();
        assert!(matches!(
            MeshDirectoryCache::from_state(over_revocations, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let mut duplicate_revocation = valid.clone();
        duplicate_revocation.revocations = vec![
            revocation_for(
                &authority,
                MeshRevocationSubject::Member(unique_identity(500).node_id()),
                base,
            ),
            revocation_for(
                &authority,
                MeshRevocationSubject::Member(unique_identity(500).node_id()),
                base,
            ),
        ];
        assert!(matches!(
            MeshDirectoryCache::from_state(duplicate_revocation, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let mut duplicate_tombstone = valid.clone();
        duplicate_tombstone.tombstones = vec![
            MeshRevocationSubject::Member(unique_identity(501).node_id()),
            MeshRevocationSubject::Member(unique_identity(501).node_id()),
        ];
        assert!(matches!(
            MeshDirectoryCache::from_state(duplicate_tombstone, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));
        let mut zero_tombstone = valid.clone();
        zero_tombstone.tombstones = vec![MeshRevocationSubject::Invite([0u8; 16])];
        assert!(matches!(
            MeshDirectoryCache::from_state(zero_tombstone, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        // Tombstones may target the pinned member and pinned invite subjects.
        let mut pinned_tombstones = valid.clone();
        pinned_tombstones.members.clear();
        pinned_tombstones.tombstones = vec![
            MeshRevocationSubject::Member(pinned.node_id()),
            MeshRevocationSubject::Invite(nonce(60)),
        ];
        let restored = MeshDirectoryCache::from_state(pinned_tombstones, mesh_id, base)
            .expect("pinned subject tombstones allowed");
        assert_eq!(restored.tombstone_count(), 2);

        let mut pinned_mismatch = valid.clone();
        pinned_mismatch.pinned_invite = Some(nonce(99));
        assert!(matches!(
            MeshDirectoryCache::from_state(pinned_mismatch, mesh_id, base),
            Err(MeshError::PinnedInviteMismatch)
        ));

        let mut revoked_member = valid.clone();
        revoked_member.revocations = vec![revocation_for(
            &authority,
            MeshRevocationSubject::Member(pinned.node_id()),
            base,
        )];
        assert!(matches!(
            MeshDirectoryCache::from_state(revoked_member, mesh_id, base),
            Err(MeshError::InvalidState(_))
        ));

        let future_issued = base + MAX_MESH_CLOCK_SKEW_MS + 1;
        let mut future_invite = valid.clone();
        future_invite.members = vec![member_for(&authority, &pinned, future_issued, 60)];
        assert!(matches!(
            MeshDirectoryCache::from_state(future_invite, mesh_id, base),
            Err(MeshError::NotYetValid { .. })
        ));
        let mut future_manifest = valid.clone();
        future_manifest.members = vec![MeshMember {
            invite: signed_invite(&authority, &pinned, base, DAY_MS, 60),
            manifest: manifest(
                &pinned,
                base + crate::manifest::MAX_MANIFEST_CLOCK_SKEW_MS + 1,
            ),
        }];
        assert!(matches!(
            MeshDirectoryCache::from_state(future_manifest, mesh_id, base),
            Err(MeshError::NotYetValid { .. })
        ));

        let mut future_revocation = valid.clone();
        future_revocation.revocations = vec![revocation_for(
            &authority,
            MeshRevocationSubject::Member(unique_identity(502).node_id()),
            base + MAX_MESH_CLOCK_SKEW_MS + 1,
        )];
        assert!(matches!(
            MeshDirectoryCache::from_state(future_revocation, mesh_id, base),
            Err(MeshError::NotYetValid { .. })
        ));

        let mut bad_signature = valid.clone();
        bad_signature.members[0].invite.signature[0] ^= 0xff;
        assert!(matches!(
            MeshDirectoryCache::from_state(bad_signature, mesh_id, base),
            Err(MeshError::InvalidSignature)
        ));

        let mut bad_manifest_signature = valid.clone();
        bad_manifest_signature.members[0].manifest.signature[0] ^= 0xff;
        assert!(matches!(
            MeshDirectoryCache::from_state(bad_manifest_signature, mesh_id, base),
            Err(MeshError::Manifest(ManifestError::InvalidSignature))
        ));

        let mut bad_revocation_signature = valid.clone();
        bad_revocation_signature.revocations = vec![revocation_for(
            &authority,
            MeshRevocationSubject::Member(unique_identity(504).node_id()),
            base,
        )];
        bad_revocation_signature.revocations[0].signature[0] ^= 0xff;
        assert!(matches!(
            MeshDirectoryCache::from_state(bad_revocation_signature, mesh_id, base),
            Err(MeshError::InvalidSignature)
        ));

        let other_authority = other_authority();
        let mut wrong_mesh_revocation = valid.clone();
        wrong_mesh_revocation.revocations = vec![
            SignedMeshRevocation::sign(
                &other_authority,
                MeshRevocation {
                    schema: MESH_SCHEMA_V1,
                    mesh_id: mesh_of(&other_authority),
                    subject: MeshRevocationSubject::Member(unique_identity(503).node_id()),
                    issued_unix_ms: base,
                    reason: RevocationReason::Retired,
                },
            )
            .expect("sign other mesh"),
        ];
        assert!(matches!(
            MeshDirectoryCache::from_state(wrong_mesh_revocation, mesh_id, base),
            Err(MeshError::MeshIdMismatch)
        ));

        MeshDirectoryCache::from_state(valid, mesh_id, u64::MAX).expect("max clock");

        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        write_private(&state.join("mesh.snapshot"), b"corrupt");
        assert!(MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).is_err());
        assert!(MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).is_err());
        store.remove_file("mesh.snapshot").expect("remove");
        let empty = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("empty");
        assert_eq!(empty.member_count(), 0);
        assert_eq!(empty.revocation_count(), 0);
    }

    #[test]
    fn mesh_cache_persistence_failure_rolls_back() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let pinned = Identity::from_seed([72u8; 32]);
        let mut cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        fs::create_dir(state.join("mesh.snapshot")).expect("block snapshot");
        assert!(matches!(
            cache.pin_self(pinned.node_id(), nonce(60)),
            Err(MeshError::Persistence(_))
        ));
        assert_eq!(cache.pinned_self(), None);
        assert!(matches!(
            cache.observe_member(member_for(&authority, &pinned, base, 60), base),
            Err(MeshError::Persistence(_))
        ));
        assert_eq!(cache.member_count(), 0);
        assert!(matches!(
            cache.observe_revocation(
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(unique_identity(600).node_id()),
                    base,
                ),
                base,
            ),
            Err(MeshError::Persistence(_))
        ));
        assert_eq!(cache.revocation_count(), 0);
        assert!(matches!(
            cache.merge_view(
                MeshDirectoryView {
                    mesh_id,
                    members: vec![member_for(&authority, &pinned, base, 60)],
                    revocations: Vec::new(),
                },
                base,
            ),
            Err(MeshError::Persistence(_))
        ));
        assert_eq!(cache.member_count(), 0);
        fs::remove_dir(state.join("mesh.snapshot")).expect("unblock");
        cache
            .observe_member(member_for(&authority, &pinned, base, 60), base)
            .expect("persist after unblock");
        assert!(state.join("mesh.snapshot").is_file());
        assert_eq!(cache.member_count(), 1);

        cache
            .pin_self(pinned.node_id(), nonce(60))
            .expect("persist pin");
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));
        assert!(cache.member(pinned.node_id()).is_some());
        let before_rotation = cache.snapshot_state();
        fs::set_permissions(&state, fs::Permissions::from_mode(0o500)).expect("block dir");
        assert!(matches!(
            cache.rotate_pinned_invite(pinned.node_id(), nonce(61)),
            Err(MeshError::Persistence(_))
        ));
        assert_eq!(cache.snapshot_state(), before_rotation);
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));
        assert!(cache.member(pinned.node_id()).is_some());
        fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("unblock dir");
        cache
            .rotate_pinned_invite(pinned.node_id(), nonce(61))
            .expect("rotate after unblock");
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(61))));
        assert!(cache.member(pinned.node_id()).is_none());
        drop(cache);
        let reloaded =
            MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("reload rotation");
        assert_eq!(reloaded.pinned_self(), Some((pinned.node_id(), nonce(61))));
        assert!(reloaded.member(pinned.node_id()).is_none());
    }

    #[test]
    fn mesh_cache_invite_rotation_preserves_floors() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let pinned = Identity::from_seed([73u8; 32]);
        let mut cache = MeshDirectoryCache::new(mesh_id);
        assert!(matches!(
            cache.pin_self(pinned.node_id(), [0u8; 16]),
            Err(MeshError::InvalidNonce)
        ));
        assert_eq!(cache.pinned_self(), None);
        cache.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        assert!(matches!(
            cache.rotate_pinned_invite(pinned.node_id(), [0u8; 16]),
            Err(MeshError::InvalidNonce)
        ));
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));
        assert!(matches!(
            cache.rotate_pinned_invite(unique_identity(60).node_id(), nonce(99)),
            Err(MeshError::PinnedInviteMismatch)
        ));
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(60))));
        cache
            .observe_member(member_for(&authority, &pinned, base, 60), base)
            .expect("own member");
        for index in 0..MAX_MESH_REVOCATIONS {
            let identity = unique_identity(index as u32 + 1);
            cache
                .observe_revocation(
                    revocation_for(
                        &authority,
                        MeshRevocationSubject::Member(identity.node_id()),
                        base,
                    ),
                    base,
                )
                .expect("remote revocation");
        }
        let tombstoned = unique_identity(20_000);
        cache
            .observe_revocation(
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(tombstoned.node_id()),
                    base,
                ),
                base,
            )
            .expect("tombstone");
        cache
            .rotate_pinned_invite(pinned.node_id(), nonce(70))
            .expect("rotate");
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(70))));
        assert!(cache.member(pinned.node_id()).is_none());
        assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);
        assert_eq!(cache.tombstone_count(), 1);
        assert!(cache.is_revoked(tombstoned.node_id(), nonce(99)));
        cache.attach_store(Arc::clone(&store)).expect("attach");
        drop(cache);
        let cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        assert_eq!(cache.pinned_self(), Some((pinned.node_id(), nonce(70))));
        assert_eq!(cache.tombstone_count(), 1);

        // Old invite revocation blocks the old invite; rotation fails closed
        // when it would push remote revocations over the cap, without
        // persisting any mutation.
        let temp_full = TempDir::new();
        let state_full = temp_full.state();
        let store_full = open_store(&state_full);
        let mut full = MeshDirectoryCache::new(mesh_id);
        full.pin_self(pinned.node_id(), nonce(60)).expect("pin");
        for index in 0..MAX_MESH_REVOCATIONS {
            let identity = unique_identity(index as u32 + 30_000);
            full.observe_revocation(
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(identity.node_id()),
                    base,
                ),
                base,
            )
            .expect("remote revocation");
        }
        full.observe_revocation(
            revocation_for(&authority, MeshRevocationSubject::Invite(nonce(60)), base),
            base,
        )
        .expect("old invite revocation");
        full.attach_store(Arc::clone(&store_full))
            .expect("attach full");
        let before = full.snapshot_state();
        assert!(matches!(
            full.rotate_pinned_invite(pinned.node_id(), nonce(71)),
            Err(MeshError::InvalidState(_))
        ));
        assert_eq!(full.pinned_self(), Some((pinned.node_id(), nonce(60))));
        assert_eq!(full.snapshot_state(), before);
        assert!(full.is_revoked(pinned.node_id(), nonce(60)));
        drop(full);
        let reloaded_full =
            MeshDirectoryCache::load(Arc::clone(&store_full), mesh_id, base).expect("reload full");
        assert_eq!(
            reloaded_full.pinned_self(),
            Some((pinned.node_id(), nonce(60)))
        );
        assert_eq!(reloaded_full.revocation_count(), MAX_MESH_REVOCATIONS + 1);
        assert_eq!(reloaded_full.snapshot_state(), before);
        assert!(reloaded_full.is_revoked(pinned.node_id(), nonce(60)));
    }

    #[test]
    fn mesh_cache_attach_store_never_overwrites() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let first = Identity::from_seed([74u8; 32]);
        let second = Identity::from_seed([75u8; 32]);

        let mut first_cache = MeshDirectoryCache::new(mesh_id);
        first_cache
            .observe_member(member_for(&authority, &first, base, 60), base)
            .expect("first member");
        first_cache
            .attach_store(Arc::clone(&store))
            .expect("attach first");
        drop(first_cache);

        let mut second_cache = MeshDirectoryCache::new(mesh_id);
        second_cache
            .observe_member(member_for(&authority, &second, base, 61), base)
            .expect("second member");
        assert!(matches!(
            second_cache.attach_store(Arc::clone(&store)),
            Err(MeshError::InvalidState(_))
        ));
        let reloaded = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        assert_eq!(reloaded.member_count(), 1);
        assert!(reloaded.member(first.node_id()).is_some());
        assert!(reloaded.member(second.node_id()).is_none());
        assert!(matches!(
            MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base),
            Err(MeshError::Persistence(_))
        ));
        let mut equal = MeshDirectoryCache::from_state(reloaded.snapshot_state(), mesh_id, base)
            .expect("from state");
        assert!(matches!(
            equal.attach_store(Arc::clone(&store)),
            Err(MeshError::InvalidState(_))
        ));
        drop(reloaded);
        equal
            .attach_store(Arc::clone(&store))
            .expect("attach equal");
        equal
            .attach_store(Arc::clone(&store))
            .expect("same store idempotent");
        let other_temp = TempDir::new();
        let other_store = open_store(&other_temp.state());
        assert!(matches!(
            equal.attach_store(other_store),
            Err(MeshError::InvalidState(_))
        ));
        let mut detached = equal.clone();
        detached
            .observe_member(member_for(&authority, &second, base, 61), base)
            .expect("clone memory");
        assert_eq!(detached.member_count(), 2);
        drop(equal);
        let on_disk =
            MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load disk");
        assert!(on_disk.member(second.node_id()).is_none());
        drop(on_disk);

        // A stored snapshot for another mesh fails closed for load and attach.
        let foreign_mesh = mesh_of(&other_authority());
        assert!(matches!(
            MeshDirectoryCache::load(Arc::clone(&store), foreign_mesh, base),
            Err(MeshError::MeshIdMismatch)
        ));
        assert!(matches!(
            MeshDirectoryCache::new(foreign_mesh).attach_store(Arc::clone(&store)),
            Err(MeshError::MeshIdMismatch)
        ));

        write_private(&state.join("mesh.snapshot"), b"corrupt");
        assert!(MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).is_err());
    }

    #[test]
    fn mesh_cache_persist_refuses_oversized_snapshot() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = wall_now();
        let authority = authority();
        let mesh_id = mesh_of(&authority);
        let pinned = Identity::from_seed([76u8; 32]);
        let mut cache = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("load");
        let mut member = member_for(&authority, &pinned, base, 60);
        cache
            .observe_member(member.clone(), base)
            .expect("persist original member");
        member.manifest.manifest.models = oversized_models();
        cache.members.insert(pinned.node_id(), member);

        let error = cache.persist().expect_err("oversized persist must fail");
        assert!(
            matches!(error, MeshError::Persistence(ref message) if message.contains("exceeds")),
            "{error:?}"
        );

        let remote = unique_identity(77);
        let error = cache
            .observe_revocation(
                revocation_for(
                    &authority,
                    MeshRevocationSubject::Member(remote.node_id()),
                    base,
                ),
                base,
            )
            .expect_err("oversized revocation must fail");
        assert!(matches!(error, MeshError::Persistence(_)), "{error:?}");
        assert_eq!(cache.member_count(), 1);
        assert_eq!(cache.revocation_count(), 0);

        drop(cache);
        let reloaded = MeshDirectoryCache::load(Arc::clone(&store), mesh_id, base).expect("reload");
        assert_eq!(reloaded.member_count(), 1);
        assert_eq!(
            reloaded
                .member(pinned.node_id())
                .expect("member")
                .manifest
                .manifest
                .models
                .len(),
            1
        );
        assert_eq!(reloaded.revocation_count(), 0);
    }
}
