//! Framed private-mesh protocol messages and frame-budget packing.
//!
//! Every mesh frame uses the same `[u32 BE frame_len][u16 BE version][postcard]`
//! envelope as the directory protocol, with its own version-1 message types:
//!
//! - [`MeshAuth`] admits a mesh inference connection (delegation proof);
//! - [`MeshDirectoryMessage`] carries a mesh directory sync request (delegation
//!   plus the requester's offered view), a snapshot response, or a sanitized
//!   error.
//!
//! Structural validation (caps, signature/proof lengths, mesh-id consistency)
//! happens before encoding/after decoding. Time and cryptographic signature
//! verification happens in the server/client handlers and mesh cache.

use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_net::{
    MAX_MESH_MEMBERS, MAX_MESH_REVOCATIONS, MeshDelegation, MeshDirectoryCache, MeshDirectoryView,
    MeshError, MeshId, RemoteError, WireError,
};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};

use crate::directory::{decode_versioned, encode_versioned, read_raw_frame_with_max};

/// Mesh protocol version used by auth and directory frames.
pub const MESH_PROTOCOL_VERSION: u16 = 1;
/// Maximum mesh auth frame (`version + postcard(MeshAuth)`) in bytes.
pub const MAX_MESH_AUTH_FRAME_BYTES: usize = 8 * 1024;
/// Maximum mesh directory frame (`version + postcard(MeshDirectoryMessage)`) in bytes.
pub const MAX_MESH_DIRECTORY_FRAME_BYTES: usize = 256 * 1024;
/// Maximum members in one mesh directory view.
pub const MAX_MESH_MEMBERS_PER_SYNC: usize = MAX_MESH_MEMBERS;
/// Maximum revocations in one mesh directory view.
pub const MAX_MESH_REVOCATIONS_PER_SYNC: usize = MAX_MESH_REVOCATIONS;

/// Opaque cloneable handle to a shared mesh directory cache.
///
/// Returned by [`crate::IrohNode::mesh_cache_handle`] so an in-process
/// [`crate::IrohClient::bind_mesh_with_cache`] can share membership and
/// revocation observations with the node (the CLI uses this). No public
/// constructor is exposed; handles are created by a mesh node/server setup.
#[derive(Clone)]
pub struct MeshCacheHandle {
    inner: Arc<Mutex<MeshDirectoryCache>>,
}

impl fmt::Debug for MeshCacheHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MeshCacheHandle(..)")
    }
}

impl MeshCacheHandle {
    pub(crate) fn from_arc(inner: Arc<Mutex<MeshDirectoryCache>>) -> Self {
        Self { inner }
    }

    pub(crate) fn new(mesh_id: MeshId) -> Self {
        Self {
            inner: Arc::new(Mutex::new(MeshDirectoryCache::new(mesh_id))),
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, MeshDirectoryCache> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Mesh inference admission preamble frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshAuth {
    pub delegation: MeshDelegation,
}

impl MeshAuth {
    /// Validates structural bounds and lengths (no crypto/time checks).
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] for invalid delegation structure.
    pub fn validate(&self) -> Result<(), WireError> {
        validate_delegation_structure(&self.delegation)
    }
}

/// Mesh directory sync request: caller delegation plus offered local view.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshSyncRequest {
    pub delegation: MeshDelegation,
    pub offers: MeshDirectoryView,
}

/// Messages of the mesh directory protocol (version 1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshDirectoryMessage {
    /// Requester's delegation and offered cached view.
    SyncRequest(MeshSyncRequest),
    /// Responder's mesh-scoped snapshot (own valid member required).
    SyncResponse(MeshDirectoryView),
    /// Sanitized remote error.
    Error(RemoteError),
}

fn invalid_mesh_frame(context: &str, error: &MeshError) -> WireError {
    WireError::InvalidFrame(format!("{context}: {error}"))
}

fn validate_delegation_structure(delegation: &MeshDelegation) -> Result<(), WireError> {
    delegation
        .validate_structure()
        .map_err(|err| invalid_mesh_frame("invalid mesh delegation", &err))
}

fn validate_mesh_view(view: &MeshDirectoryView) -> Result<(), WireError> {
    view.validate_structure()
        .map_err(|err| invalid_mesh_frame("invalid mesh directory view", &err))
}

impl MeshDirectoryMessage {
    /// Validates structure, caps, signature/proof lengths, mesh-id consistency,
    /// and error-message rules (no crypto/time checks).
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] for invalid content.
    pub fn validate(&self) -> Result<(), WireError> {
        match self {
            Self::SyncRequest(request) => {
                validate_delegation_structure(&request.delegation)?;
                validate_mesh_view(&request.offers)?;
                if request.delegation.invite.invite.mesh_id != request.offers.mesh_id {
                    return Err(WireError::InvalidFrame(
                        "mesh sync request delegation mesh does not match offers mesh".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::SyncResponse(view) => validate_mesh_view(view),
            Self::Error(error) => error.validate(),
        }
    }
}

/// Encodes and validates one complete mesh auth frame.
///
/// # Errors
///
/// Returns [`WireError`] for invalid structure or frame-size overflow.
pub fn encode_mesh_auth_frame(auth: &MeshAuth) -> Result<Vec<u8>, WireError> {
    auth.validate()?;
    encode_versioned(auth, MESH_PROTOCOL_VERSION, MAX_MESH_AUTH_FRAME_BYTES)
}

/// Decodes and validates one complete mesh auth frame.
///
/// # Errors
///
/// Returns [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid content.
pub fn decode_mesh_auth_frame(bytes: &[u8]) -> Result<MeshAuth, WireError> {
    let auth: MeshAuth = decode_versioned(bytes, MESH_PROTOCOL_VERSION, MAX_MESH_AUTH_FRAME_BYTES)?;
    auth.validate()?;
    Ok(auth)
}

/// Encodes and validates one complete mesh directory frame.
///
/// # Errors
///
/// Returns [`WireError`] for invalid content or frame-size overflow.
pub fn encode_mesh_directory_frame(message: &MeshDirectoryMessage) -> Result<Vec<u8>, WireError> {
    message.validate()?;
    encode_versioned(
        message,
        MESH_PROTOCOL_VERSION,
        MAX_MESH_DIRECTORY_FRAME_BYTES,
    )
}

/// Decodes and validates one complete mesh directory frame.
///
/// # Errors
///
/// Returns [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid content.
pub fn decode_mesh_directory_frame(bytes: &[u8]) -> Result<MeshDirectoryMessage, WireError> {
    let message: MeshDirectoryMessage =
        decode_versioned(bytes, MESH_PROTOCOL_VERSION, MAX_MESH_DIRECTORY_FRAME_BYTES)?;
    message.validate()?;
    Ok(message)
}

/// Writes one complete mesh auth frame to `writer`.
///
/// # Errors
///
/// Returns frame validation/encoding errors or [`WireError::Io`].
pub async fn write_mesh_auth_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    auth: &MeshAuth,
) -> Result<(), WireError> {
    let bytes = encode_mesh_auth_frame(auth)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

/// Reads one complete mesh auth frame from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the first frame byte. The declared
/// length is checked against [`MAX_MESH_AUTH_FRAME_BYTES`] before allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths, unsupported
/// versions, decode failures, or invalid content.
pub async fn read_mesh_auth_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<MeshAuth>, WireError> {
    match read_raw_frame_with_max(reader, MAX_MESH_AUTH_FRAME_BYTES).await? {
        Some(raw) => decode_mesh_auth_frame(&raw).map(Some),
        None => Ok(None),
    }
}

/// Writes one complete mesh directory frame to `writer`.
///
/// # Errors
///
/// Returns frame validation/encoding errors or [`WireError::Io`].
pub async fn write_mesh_directory_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    message: &MeshDirectoryMessage,
) -> Result<(), WireError> {
    let bytes = encode_mesh_directory_frame(message)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

/// Reads one complete mesh directory frame from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the first frame byte. The declared
/// length is checked against [`MAX_MESH_DIRECTORY_FRAME_BYTES`] before
/// allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths, unsupported
/// versions, decode failures, or invalid content.
pub async fn read_mesh_directory_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<MeshDirectoryMessage>, WireError> {
    match read_raw_frame_with_max(reader, MAX_MESH_DIRECTORY_FRAME_BYTES).await? {
        Some(raw) => decode_mesh_directory_frame(&raw).map(Some),
        None => Ok(None),
    }
}

/// Packs a mesh view so each wrapper accepted by `fits` stays in budget.
///
/// The mesh id is preserved. When `required_member` is set, the first member
/// with that node id is inserted first and must fit (errors propagate); later
/// duplicates remain optional. Remaining revocations are considered before
/// remaining members, and optional records that would make `fits` fail are
/// skipped.
///
/// # Errors
///
/// Returns the error from `fits` when the empty view or a required member
/// cannot fit.
pub fn pack_mesh_view<F>(
    view: MeshDirectoryView,
    required_member: Option<NodeId>,
    mut fits: F,
) -> Result<MeshDirectoryView, WireError>
where
    F: FnMut(&MeshDirectoryView) -> Result<(), WireError>,
{
    let MeshDirectoryView {
        mesh_id,
        members,
        revocations,
    } = view;
    let mut packed = MeshDirectoryView {
        mesh_id,
        members: Vec::new(),
        revocations: Vec::new(),
    };
    fits(&packed)?;

    let mut required = None;
    let mut other_members = Vec::new();
    for member in members {
        if required_member == Some(member.node_id()) && required.is_none() {
            required = Some(member);
        } else {
            other_members.push(member);
        }
    }
    // Cheap pre-check before invoking the exact encoder closure: count encoded
    // record bytes once so an over-budget cache never triggers repeated
    // full-candidate clone/validate/encode work for every remaining record.
    // The 128-byte margin covers the version/length prefix, message tag, mesh
    // id, and vector length varints.
    const ENVELOPE_MARGIN_BYTES: usize = 128;
    fn encoded_len<T: Serialize>(record: &T) -> Result<usize, WireError> {
        codec::encode(record)
            .map(|bytes| bytes.len())
            .map_err(|err| WireError::Encode(err.to_string()))
    }
    fn could_fit(estimated: usize, record_bytes: usize) -> bool {
        estimated
            .saturating_add(record_bytes)
            .saturating_add(ENVELOPE_MARGIN_BYTES)
            <= MAX_MESH_DIRECTORY_FRAME_BYTES
    }

    let mut estimated = 0usize;
    if let Some(member) = required {
        let size = encoded_len(&member)?;
        packed.members.push(member);
        fits(&packed)?;
        estimated = estimated.saturating_add(size);
    }
    for revocation in revocations {
        if packed.revocations.len() >= MAX_MESH_REVOCATIONS_PER_SYNC {
            continue;
        }
        let size = encoded_len(&revocation)?;
        if !could_fit(estimated, size) {
            continue;
        }
        packed.revocations.push(revocation);
        if fits(&packed).is_err() {
            packed.revocations.pop();
        } else {
            estimated = estimated.saturating_add(size);
        }
    }
    for member in other_members {
        if packed.members.len() >= MAX_MESH_MEMBERS_PER_SYNC {
            continue;
        }
        let size = encoded_len(&member)?;
        if !could_fit(estimated, size) {
            continue;
        }
        packed.members.push(member);
        if fits(&packed).is_err() {
            packed.members.pop();
        } else {
            estimated = estimated.saturating_add(size);
        }
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile};
    use tensornet_crypto::Identity;
    use tensornet_net::{
        DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1, MESH_SCHEMA_V1, MeshId, MeshInvite,
        MeshMember, MeshRevocation, MeshRevocationSubject, NodeManifest, RevocationReason,
        SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest,
    };

    const NOW: u64 = 1_800_000_000_000;
    const DAY_MS: u64 = 24 * 60 * 60 * 1_000;

    fn authority_seed(seed: u8) -> Identity {
        Identity::from_seed([seed; 32])
    }

    fn signed_invite(authority: &Identity, invitee: NodeId, nonce_seed: u8) -> SignedMeshInvite {
        let mut nonce = [0u8; 16];
        nonce[0] = nonce_seed;
        SignedMeshInvite::sign(
            authority,
            MeshInvite {
                schema: MESH_SCHEMA_V1,
                mesh_id: MeshId::from_authority(authority),
                invitee,
                issued_unix_ms: NOW,
                expires_unix_ms: NOW + DAY_MS,
                nonce,
            },
        )
        .expect("sign invite")
    }

    fn signed_manifest(identity: &Identity, now: u64) -> SignedNodeManifest {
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
                issued_unix_ms: now,
                expires_unix_ms: now + DEFAULT_MANIFEST_TTL_MS,
            },
        )
        .expect("sign manifest")
    }

    fn signed_member(authority: &Identity, seed: u8, nonce_seed: u8) -> MeshMember {
        let identity = Identity::from_seed([seed; 32]);
        MeshMember {
            invite: signed_invite(authority, identity.node_id(), nonce_seed),
            manifest: signed_manifest(&identity, NOW),
        }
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
                mesh_id: MeshId::from_authority(authority),
                subject,
                issued_unix_ms: issued,
                reason: RevocationReason::Compromised,
            },
        )
        .expect("sign mesh revocation")
    }

    fn signed_delegation(
        authority: &Identity,
        invitee_seed: u8,
        delegate_seed: u8,
    ) -> MeshDelegation {
        let invitee = Identity::from_seed([invitee_seed; 32]);
        let delegate = Identity::from_seed([delegate_seed; 32]).node_id();
        let invite = signed_invite(authority, invitee.node_id(), invitee_seed);
        MeshDelegation::sign(&invitee, invite, delegate).expect("sign delegation")
    }

    fn view(authority: &Identity) -> MeshDirectoryView {
        MeshDirectoryView {
            mesh_id: MeshId::from_authority(authority),
            members: vec![signed_member(authority, 31, 1)],
            revocations: vec![signed_revocation(
                authority,
                MeshRevocationSubject::Member(Identity::from_seed([32u8; 32]).node_id()),
                NOW,
            )],
        }
    }

    fn directory_fits(candidate: &MeshDirectoryMessage) -> Result<(), WireError> {
        encode_mesh_directory_frame(candidate).map(|_| ())
    }

    #[test]
    fn mesh_auth_frame_roundtrips_and_isolates_version() {
        let authority = authority_seed(10);
        let auth = MeshAuth {
            delegation: signed_delegation(&authority, 31, 32),
        };
        let encoded = encode_mesh_auth_frame(&auth).expect("encode");
        let decoded = decode_mesh_auth_frame(&encoded).expect("decode");
        assert_eq!(decoded, auth);
        decoded.validate().expect("validate");

        let mut wrong_version = encoded.clone();
        wrong_version[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert!(matches!(
            decode_mesh_auth_frame(&wrong_version),
            Err(WireError::UnsupportedVersion {
                got: 2,
                expected: 1
            })
        ));

        // A directory message frame is not a valid auth frame (wrong version
        // or body), and vice versa.
        let directory = MeshDirectoryMessage::SyncResponse(view(&authority));
        let encoded_directory = encode_mesh_directory_frame(&directory).expect("encode dir");
        assert!(decode_mesh_auth_frame(&encoded_directory).is_err());
        assert!(decode_mesh_directory_frame(&encoded).is_err());
    }

    #[test]
    fn mesh_auth_rejects_hostile_lengths_and_bad_lengths() {
        let authority = authority_seed(10);
        let mut auth = MeshAuth {
            delegation: signed_delegation(&authority, 31, 32),
        };
        let encoded = encode_mesh_auth_frame(&auth).expect("encode");

        // Declared length beyond the 8 KiB auth cap.
        let mut huge = encoded.clone();
        huge[..4].copy_from_slice(&((MAX_MESH_AUTH_FRAME_BYTES as u32) + 1).to_be_bytes());
        assert!(matches!(
            decode_mesh_auth_frame(&huge),
            Err(WireError::FrameTooLarge { .. })
        ));
        // Truncated / trailing bytes.
        let mut truncated = encoded.clone();
        truncated.pop();
        assert!(matches!(
            decode_mesh_auth_frame(&truncated),
            Err(WireError::LengthMismatch { .. })
        ));
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            decode_mesh_auth_frame(&trailing),
            Err(WireError::LengthMismatch { .. })
        ));
        // Zero-length and short version header.
        assert!(matches!(
            decode_mesh_auth_frame(&[0, 0, 0, 0]),
            Err(WireError::EmptyFrame)
        ));
        assert!(matches!(
            decode_mesh_auth_frame(&[0, 0, 0, 1, 0]),
            Err(WireError::TruncatedHeader)
        ));

        auth.delegation.proof.pop();
        assert!(matches!(
            encode_mesh_auth_frame(&auth),
            Err(WireError::InvalidFrame(_))
        ));
        let mut short_invite_sig = MeshAuth {
            delegation: signed_delegation(&authority, 31, 32),
        };
        short_invite_sig.delegation.invite.signature.pop();
        assert!(matches!(
            encode_mesh_auth_frame(&short_invite_sig),
            Err(WireError::InvalidFrame(_))
        ));
        // Structural validation does not care about a tampered-but-64-byte
        // proof or invite signature; handlers verify cryptography/time.
        let mut structurally_valid = MeshAuth {
            delegation: signed_delegation(&authority, 31, 32),
        };
        structurally_valid.delegation.proof[0] ^= 0xff;
        let bytes = encode_mesh_auth_frame(&structurally_valid).expect("structural ok");
        decode_mesh_auth_frame(&bytes).expect("structural decode ok");
    }

    #[test]
    fn mesh_directory_messages_roundtrip_and_validate_structure() {
        let authority = authority_seed(11);
        let delegation = signed_delegation(&authority, 41, 42);
        let request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: view(&authority),
        });
        let encoded = encode_mesh_directory_frame(&request).expect("encode request");
        let decoded = decode_mesh_directory_frame(&encoded).expect("decode request");
        assert_eq!(decoded, request);

        let response = MeshDirectoryMessage::SyncResponse(view(&authority));
        let encoded = encode_mesh_directory_frame(&response).expect("encode response");
        assert_eq!(
            decode_mesh_directory_frame(&encoded).expect("decode response"),
            response
        );
        let error = MeshDirectoryMessage::Error(RemoteError::new(
            None,
            tensornet_net::RemoteErrorCode::HandlerFailed,
            "mesh admission denied",
        ));
        let encoded = encode_mesh_directory_frame(&error).expect("encode error");
        assert_eq!(
            decode_mesh_directory_frame(&encoded).expect("decode error"),
            error
        );

        // Delegation invite mesh must match offers mesh.
        let other = authority_seed(12);
        let wrong_tie = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation,
            offers: MeshDirectoryView {
                mesh_id: MeshId::from_authority(&other),
                members: Vec::new(),
                revocations: Vec::new(),
            },
        });
        assert!(matches!(
            encode_mesh_directory_frame(&wrong_tie),
            Err(WireError::InvalidFrame(_))
        ));
    }

    #[test]
    fn mesh_directory_rejects_caps_wrong_mesh_and_bad_records() {
        let authority = authority_seed(13);
        let other = authority_seed(14);
        let mesh_id = MeshId::from_authority(&authority);

        let mut over_members = view(&authority);
        over_members.members = (0..=u8::try_from(MAX_MESH_MEMBERS).expect("fits"))
            .map(|index| signed_member(&authority, index, index.wrapping_add(1).max(1)))
            .collect();
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(over_members)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut over_revocations = view(&authority);
        over_revocations.revocations = (0..=u8::try_from(MAX_MESH_REVOCATIONS).expect("fits"))
            .map(|index| {
                let mut seed = [0u8; 32];
                seed[0] = index;
                signed_revocation(
                    &authority,
                    MeshRevocationSubject::Member(Identity::from_seed(seed).node_id()),
                    NOW,
                )
            })
            .collect();
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(over_revocations)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut wrong_mesh_member = view(&authority);
        wrong_mesh_member.members = vec![signed_member(&other, 51, 5)];
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(wrong_mesh_member)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut wrong_mesh_revocation = view(&authority);
        wrong_mesh_revocation.revocations = vec![signed_revocation(
            &other,
            MeshRevocationSubject::Invite([7u8; 16]),
            NOW,
        )];
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(wrong_mesh_revocation)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut invitee_mismatch = view(&authority);
        invitee_mismatch.members[0].manifest =
            signed_manifest(&Identity::from_seed([99u8; 32]), NOW);
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(invitee_mismatch)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut short_manifest_sig = view(&authority);
        short_manifest_sig.members[0].manifest.signature.pop();
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(short_manifest_sig)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut short_invite_sig = view(&authority);
        short_invite_sig.members[0].invite.signature.pop();
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(short_invite_sig)),
            Err(WireError::InvalidFrame(_))
        ));

        let mut short_revocation_sig = view(&authority);
        short_revocation_sig.revocations[0].signature.pop();
        assert!(matches!(
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(short_revocation_sig)),
            Err(WireError::InvalidFrame(_))
        ));

        // An otherwise valid request with a foreign mesh id is structurally
        // valid; mesh admission handles it.
        let foreign = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: signed_delegation(&other, 60, 61),
            offers: MeshDirectoryView {
                mesh_id: MeshId::from_authority(&other),
                members: Vec::new(),
                revocations: Vec::new(),
            },
        });
        encode_mesh_directory_frame(&foreign).expect("foreign mesh request is structurally valid");
        let _ = mesh_id;
    }

    #[test]
    fn mesh_directory_rejects_hostile_lengths_and_versions() {
        let authority = authority_seed(15);
        let message = MeshDirectoryMessage::SyncResponse(view(&authority));
        let encoded = encode_mesh_directory_frame(&message).expect("encode");
        let mut huge = encoded.clone();
        huge[..4].copy_from_slice(&((MAX_MESH_DIRECTORY_FRAME_BYTES as u32) + 1).to_be_bytes());
        assert!(matches!(
            decode_mesh_directory_frame(&huge),
            Err(WireError::FrameTooLarge { .. })
        ));
        let mut wrong_version = encoded.clone();
        wrong_version[4..6].copy_from_slice(&3u16.to_be_bytes());
        assert!(matches!(
            decode_mesh_directory_frame(&wrong_version),
            Err(WireError::UnsupportedVersion {
                got: 3,
                expected: 1
            })
        ));
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            decode_mesh_directory_frame(&trailing),
            Err(WireError::LengthMismatch { .. })
        ));
        let mut truncated = encoded;
        truncated.pop();
        assert!(matches!(
            decode_mesh_directory_frame(&truncated),
            Err(WireError::LengthMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn async_mesh_frames_roundtrip_and_handle_eof_and_hostile_lengths() {
        let authority = authority_seed(16);
        let auth = MeshAuth {
            delegation: signed_delegation(&authority, 70, 71),
        };
        let directory = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: auth.delegation.clone(),
            offers: view(&authority),
        });
        let (mut writer, mut reader) = tokio::io::duplex(64 * 1024);
        let expected_directory = directory.clone();
        let auth_for_writer = auth.clone();
        let task = tokio::spawn(async move {
            write_mesh_auth_frame(&mut writer, &auth_for_writer)
                .await
                .expect("write auth");
            write_mesh_directory_frame(&mut writer, &directory)
                .await
                .expect("write directory");
        });
        assert_eq!(
            read_mesh_auth_frame(&mut reader)
                .await
                .expect("read auth")
                .expect("auth frame"),
            auth
        );
        assert_eq!(
            read_mesh_directory_frame(&mut reader)
                .await
                .expect("read directory")
                .expect("directory frame"),
            expected_directory
        );
        assert!(
            read_mesh_auth_frame(&mut reader)
                .await
                .expect("clean eof")
                .is_none()
        );
        task.await.expect("writer task");

        // Hostile declared lengths are rejected before allocation/read.
        let mut hostile_auth = tokio::io::duplex(64);
        hostile_auth
            .0
            .write_all(&[0, 0, 0x20, 0x01, 0, 1])
            .await
            .expect("write prefix");
        assert!(matches!(
            read_mesh_auth_frame(&mut hostile_auth.1).await,
            Err(WireError::FrameTooLarge { .. })
        ));
        let mut hostile_directory = tokio::io::duplex(64);
        // 256 KiB + 1 declared (0x00040001).
        hostile_directory
            .0
            .write_all(&[0, 4, 0, 1, 0, 1])
            .await
            .expect("write prefix");
        assert!(matches!(
            read_mesh_directory_frame(&mut hostile_directory.1).await,
            Err(WireError::FrameTooLarge { .. })
        ));

        // Partial prefix/body is UnexpectedEof.
        let mut partial = tokio::io::duplex(64);
        partial
            .0
            .write_all(&[0, 0, 0, 10, 0])
            .await
            .expect("partial");
        drop(partial.0);
        assert!(matches!(
            read_mesh_auth_frame(&mut partial.1).await,
            Err(WireError::UnexpectedEof)
        ));
    }

    #[test]
    fn pack_mesh_view_prioritizes_required_and_respects_budget() {
        let authority = authority_seed(17);
        let mesh_id = MeshId::from_authority(&authority);
        let first = signed_member(&authority, 80, 80);
        let second = signed_member(&authority, 81, 81);
        let third = signed_member(&authority, 82, 82);
        let required_id = second.node_id();
        let mut full = view(&authority);
        full.members = vec![first.clone(), second.clone(), third.clone()];
        let packed = pack_mesh_view(full.clone(), Some(required_id), |candidate| {
            directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
        })
        .expect("pack");
        assert_eq!(packed.mesh_id, mesh_id);
        assert_eq!(packed.members[0], second, "required member packed first");
        assert_eq!(packed.members.len(), 3);
        assert_eq!(packed.revocations.len(), 1);
        // Output must actually encode.
        directory_fits(&MeshDirectoryMessage::SyncResponse(packed))
            .expect("packed response encodes");

        // Empty packed view must fit; if not, packing errors.
        assert!(matches!(
            pack_mesh_view(
                MeshDirectoryView {
                    mesh_id,
                    members: Vec::new(),
                    revocations: Vec::new(),
                },
                None,
                |_| Err(WireError::InvalidFrame("nope".to_owned()))
            ),
            Err(WireError::InvalidFrame(_))
        ));

        // Frame budget: allow only one optional record after required.
        let mut calls = 0usize;
        let budgeted = pack_mesh_view(full.clone(), Some(required_id), |candidate| {
            calls += 1;
            if candidate.members.len() + candidate.revocations.len() <= 2 {
                directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
            } else {
                Err(WireError::FrameTooLarge { len: 1, max: 0 })
            }
        })
        .expect("budget pack");
        assert_eq!(budgeted.members.len(), 1, "required member + revocations");
        assert_eq!(budgeted.revocations.len(), 1);
        assert!(calls >= 2);

        // Cap trimming: 65 members and 65 revocations trim to 64/64 in the
        // encoder-fits closure; required member first.
        let mut over = MeshDirectoryView {
            mesh_id,
            members: (0..=u8::try_from(MAX_MESH_MEMBERS).expect("fits"))
                .map(|index| signed_member(&authority, index, index.wrapping_add(1).max(1)))
                .collect(),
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
        let required = over.members[33].node_id();
        over.revocations.clear();
        let trimmed_members = pack_mesh_view(over, Some(required), |candidate| {
            directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
        })
        .expect("trim members");
        assert_eq!(trimmed_members.members.len(), MAX_MESH_MEMBERS);
        assert_eq!(trimmed_members.members[0].node_id(), required);

        let mut over_revocations = MeshDirectoryView {
            mesh_id,
            members: vec![first.clone()],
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
        let trimmed_revocations = pack_mesh_view(
            over_revocations.clone(),
            Some(first.node_id()),
            |candidate| directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone())),
        )
        .expect("trim revocations");
        assert_eq!(trimmed_revocations.revocations.len(), MAX_MESH_REVOCATIONS);
        assert_eq!(
            trimmed_revocations.members.len(),
            1,
            "required member still fits after revocations trim"
        );
        // With no required member, optional over-cap revocations trim to 64
        // and the first member fits as optional.
        over_revocations.members = vec![first];
        let no_required = pack_mesh_view(over_revocations, None, |candidate| {
            directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
        })
        .expect("no required");
        assert_eq!(no_required.revocations.len(), MAX_MESH_REVOCATIONS);
        assert_eq!(no_required.members.len(), 1);

        // Duplicate semantics: first matching node id is required, later
        // duplicate stays optional.
        let duplicate = MeshMember {
            invite: signed_invite(&authority, second.node_id(), 99),
            manifest: second.manifest.clone(),
        };
        let with_dup = MeshDirectoryView {
            mesh_id,
            members: vec![duplicate.clone(), second.clone()],
            revocations: Vec::new(),
        };
        let dup_packed = pack_mesh_view(with_dup, Some(required_id), |candidate| {
            directory_fits(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
        })
        .expect("duplicate pack");
        assert_eq!(dup_packed.members.len(), 2);
        assert_eq!(dup_packed.members[0], duplicate);
        assert_eq!(dup_packed.members[1], second);
    }
}
