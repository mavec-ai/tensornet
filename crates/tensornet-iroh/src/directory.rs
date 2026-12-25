//! Framed directory protocol (v1 and v2) used for signed node-manifest and
//! revocation exchange.
//!
//! One frame on a byte stream is:
//!
//! ```text
//! [u32 frame_len, big-endian][u16 version, big-endian][postcard(message)]
//! ```
//!
//! `frame_len` counts the version header plus postcard body and must be in
//! `2..=MAX_DIRECTORY_FRAME_BYTES`. Version 1 is the legacy own-manifest
//! request/response protocol; version 2 exchanges bounded [`DirectoryView`]
//! snapshots (manifests + revocations). The declared length is checked before
//! allocating/reading the body, and the version header is validated before
//! decoding the postcard body. The inference wire contract in
//! `tensornet-net::wire` is intentionally separate so directory/gossip can
//! evolve without changing inference framing.

use std::io::ErrorKind;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_net::{
    DirectoryView, MAX_DIRECTORY_MANIFESTS, MAX_DIRECTORY_REVOCATIONS, RemoteError,
    SignedNodeManifest, WireError,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Legacy directory protocol version.
pub const DIRECTORY_VERSION: u16 = 1;
/// Directory protocol version for bounded gossip/revocation sync.
pub const DIRECTORY_V2_VERSION: u16 = 2;
/// Maximum `frame_len` (version header + postcard body) in bytes.
pub const MAX_DIRECTORY_FRAME_BYTES: usize = 256 * 1024;
/// Maximum number of signed manifests in one v1 response or v2 view.
pub const MAX_MANIFESTS_PER_RESPONSE: usize = MAX_DIRECTORY_MANIFESTS;
/// Maximum number of signed revocations in one v2 view.
pub const MAX_REVOCATIONS_PER_SYNC: usize = MAX_DIRECTORY_REVOCATIONS;

const LENGTH_PREFIX_BYTES: usize = 4;
const VERSION_BYTES: usize = 2;

/// Messages of the legacy TensorNet directory protocol (v1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DirectoryMessage {
    /// Request the responder's known signed node manifests.
    ManifestRequest,
    /// Signed manifests the responder can serve.
    ManifestResponse(Vec<SignedNodeManifest>),
    /// Sanitized remote error.
    Error(RemoteError),
}

fn validate_manifests(manifests: &[SignedNodeManifest], context: &str) -> Result<(), WireError> {
    if manifests.len() > MAX_MANIFESTS_PER_RESPONSE {
        return Err(WireError::InvalidFrame(format!(
            "{context} contains {} manifests (max {MAX_MANIFESTS_PER_RESPONSE})",
            manifests.len()
        )));
    }
    for manifest in manifests {
        manifest.manifest.validate().map_err(|err| {
            WireError::InvalidFrame(format!("invalid manifest in {context}: {err}"))
        })?;
        if manifest.signature.len() != 64 {
            return Err(WireError::InvalidFrame(format!(
                "manifest signature must be 64 bytes, got {}",
                manifest.signature.len()
            )));
        }
    }
    Ok(())
}

fn validate_directory_view(view: &DirectoryView) -> Result<(), WireError> {
    validate_manifests(&view.manifests, "directory view")?;
    if view.revocations.len() > MAX_REVOCATIONS_PER_SYNC {
        return Err(WireError::InvalidFrame(format!(
            "directory view contains {} revocations (max {MAX_REVOCATIONS_PER_SYNC})",
            view.revocations.len()
        )));
    }
    for revocation in &view.revocations {
        revocation.revocation.validate().map_err(|err| {
            WireError::InvalidFrame(format!("invalid revocation in directory view: {err}"))
        })?;
        if revocation.signature.len() != 64 {
            return Err(WireError::InvalidFrame(format!(
                "revocation signature must be 64 bytes, got {}",
                revocation.signature.len()
            )));
        }
    }
    Ok(())
}

impl DirectoryMessage {
    /// Validates structure, count, signature lengths, and error-message rules.
    ///
    /// Signature and validity-time verification against the current clock are
    /// performed by the directory client/server handlers (they need "now").
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] for invalid content.
    pub fn validate(&self) -> Result<(), WireError> {
        match self {
            Self::ManifestRequest => Ok(()),
            Self::ManifestResponse(manifests) => validate_manifests(manifests, "manifest response"),
            Self::Error(error) => error.validate(),
        }
    }
}

/// Messages of the TensorNet directory protocol v2 (bounded manifest +
/// revocation snapshot sync).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DirectoryMessageV2 {
    /// Requester's cached view (offered records) asking for the responder's.
    SyncRequest(DirectoryView),
    /// Responder's cached view (own manifest or own revocation required).
    SyncResponse(DirectoryView),
    /// Sanitized remote error.
    Error(RemoteError),
}

impl DirectoryMessageV2 {
    /// Validates structure, counts, signature lengths, and error rules.
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] for invalid content.
    pub fn validate(&self) -> Result<(), WireError> {
        match self {
            Self::SyncRequest(view) | Self::SyncResponse(view) => validate_directory_view(view),
            Self::Error(error) => error.validate(),
        }
    }
}

pub(crate) fn encode_versioned<T: Serialize>(
    message: &T,
    version: u16,
    max: usize,
) -> Result<Vec<u8>, WireError> {
    let body = codec::encode(message).map_err(|err| WireError::Encode(err.to_string()))?;
    let declared = VERSION_BYTES
        .checked_add(body.len())
        .ok_or(WireError::FrameTooLarge {
            len: usize::MAX,
            max,
        })?;
    if declared > max {
        return Err(WireError::FrameTooLarge { len: declared, max });
    }
    let mut out = Vec::with_capacity(LENGTH_PREFIX_BYTES + declared);
    out.extend_from_slice(&(declared as u32).to_be_bytes());
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

pub(crate) fn decode_versioned<T: DeserializeOwned>(
    bytes: &[u8],
    expected_version: u16,
    max: usize,
) -> Result<T, WireError> {
    if bytes.len() < LENGTH_PREFIX_BYTES {
        return Err(WireError::UnexpectedEof);
    }
    let mut prefix = [0u8; LENGTH_PREFIX_BYTES];
    prefix.copy_from_slice(&bytes[..LENGTH_PREFIX_BYTES]);
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > max {
        return Err(WireError::FrameTooLarge { len: declared, max });
    }
    let actual = bytes.len() - LENGTH_PREFIX_BYTES;
    if actual != declared {
        return Err(WireError::LengthMismatch { declared, actual });
    }
    if declared < VERSION_BYTES {
        return Err(WireError::TruncatedHeader);
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    if version != expected_version {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: expected_version,
        });
    }
    codec::decode(&bytes[LENGTH_PREFIX_BYTES + VERSION_BYTES..])
        .map_err(|err| WireError::Decode(err.to_string()))
}

/// Encodes and validates one complete directory v1 frame.
///
/// # Errors
///
/// Returns [`WireError`] for invalid content, unsupported version, encoding
/// failure, or frame-size overflow.
pub fn encode_directory_frame(message: &DirectoryMessage) -> Result<Vec<u8>, WireError> {
    message.validate()?;
    encode_versioned(message, DIRECTORY_VERSION, MAX_DIRECTORY_FRAME_BYTES)
}

/// Decodes and validates one complete directory v1 frame.
///
/// # Errors
///
/// Returns [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid content.
pub fn decode_directory_frame(bytes: &[u8]) -> Result<DirectoryMessage, WireError> {
    let message: DirectoryMessage =
        decode_versioned(bytes, DIRECTORY_VERSION, MAX_DIRECTORY_FRAME_BYTES)?;
    message.validate()?;
    Ok(message)
}

/// Encodes and validates one complete directory v2 frame.
///
/// # Errors
///
/// Returns [`WireError`] for invalid content or frame-size overflow.
pub fn encode_directory_v2_frame(message: &DirectoryMessageV2) -> Result<Vec<u8>, WireError> {
    message.validate()?;
    encode_versioned(message, DIRECTORY_V2_VERSION, MAX_DIRECTORY_FRAME_BYTES)
}

/// Decodes and validates one complete directory v2 frame.
///
/// # Errors
///
/// Returns [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid content.
pub fn decode_directory_v2_frame(bytes: &[u8]) -> Result<DirectoryMessageV2, WireError> {
    let message: DirectoryMessageV2 =
        decode_versioned(bytes, DIRECTORY_V2_VERSION, MAX_DIRECTORY_FRAME_BYTES)?;
    message.validate()?;
    Ok(message)
}

/// Writes one complete directory v1 frame to `writer`.
///
/// # Errors
///
/// Returns frame validation/encoding errors or [`WireError::Io`].
pub async fn write_directory_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    message: &DirectoryMessage,
) -> Result<(), WireError> {
    let bytes = encode_directory_frame(message)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

/// Writes one complete directory v2 frame to `writer`.
///
/// # Errors
///
/// Returns frame validation/encoding errors or [`WireError::Io`].
pub async fn write_directory_v2_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    message: &DirectoryMessageV2,
) -> Result<(), WireError> {
    let bytes = encode_directory_v2_frame(message)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

async fn read_exact_wire<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut [u8],
) -> Result<(), WireError> {
    match reader.read_exact(buf).await {
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::UnexpectedEof => Err(WireError::UnexpectedEof),
        Err(err) => Err(WireError::Io(err)),
    }
}

pub(crate) async fn read_raw_frame_with_max<R: AsyncRead + Unpin>(
    reader: &mut R,
    max_frame_bytes: usize,
) -> Result<Option<Vec<u8>>, WireError> {
    let mut prefix = [0u8; LENGTH_PREFIX_BYTES];
    let first = loop {
        match reader.read(&mut prefix[..1]).await {
            Ok(read) => break read,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(WireError::Io(err)),
        }
    };
    if first == 0 {
        return Ok(None);
    }
    read_exact_wire(reader, &mut prefix[1..]).await?;
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > max_frame_bytes {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: max_frame_bytes,
        });
    }
    if declared < VERSION_BYTES {
        return Err(WireError::TruncatedHeader);
    }
    let mut raw = vec![0u8; LENGTH_PREFIX_BYTES + declared];
    raw[..LENGTH_PREFIX_BYTES].copy_from_slice(&prefix);
    read_exact_wire(reader, &mut raw[LENGTH_PREFIX_BYTES..]).await?;
    Ok(Some(raw))
}

/// Reads one complete directory v1 frame from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the first frame byte. The declared
/// length is checked against [`MAX_DIRECTORY_FRAME_BYTES`] before allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths, unsupported
/// versions, decode failures, or invalid content.
pub async fn read_directory_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<DirectoryMessage>, WireError> {
    match read_raw_frame_with_max(reader, MAX_DIRECTORY_FRAME_BYTES).await? {
        Some(raw) => decode_directory_frame(&raw).map(Some),
        None => Ok(None),
    }
}

/// Reads one complete directory v2 frame from `reader`.
///
/// Returns `Ok(None)` on clean EOF before the first frame byte. The declared
/// length is checked against [`MAX_DIRECTORY_FRAME_BYTES`] before allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths, unsupported
/// versions, decode failures, or invalid content.
pub async fn read_directory_v2_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<DirectoryMessageV2>, WireError> {
    match read_raw_frame_with_max(reader, MAX_DIRECTORY_FRAME_BYTES).await? {
        Some(raw) => decode_directory_v2_frame(&raw).map(Some),
        None => Ok(None),
    }
}

/// Packs a bounded [`DirectoryView`] so that each wrapped message accepted by
/// `fits` stays within the frame budget.
///
/// When `required` is set, that node's manifest and/or revocation (whichever
/// are present in `view`) are inserted first and must fit; a fitting error for
/// a required record is returned. Remaining revocations are considered before
/// remaining manifests, and any optional record that would not fit is skipped.
///
/// # Errors
///
/// Returns the error from `fits` when the empty view or a required record
/// cannot fit.
pub fn pack_directory_view<F>(
    view: DirectoryView,
    required: Option<NodeId>,
    mut fits: F,
) -> Result<DirectoryView, WireError>
where
    F: FnMut(&DirectoryView) -> Result<(), WireError>,
{
    let mut packed = DirectoryView::default();
    fits(&packed)?;

    let mut required_manifest = None;
    let mut other_manifests = Vec::new();
    for manifest in view.manifests {
        if required == Some(manifest.manifest.node_id) && required_manifest.is_none() {
            required_manifest = Some(manifest);
        } else {
            other_manifests.push(manifest);
        }
    }
    let mut required_revocation = None;
    let mut other_revocations = Vec::new();
    for revocation in view.revocations {
        if required == Some(revocation.revocation.node_id) && required_revocation.is_none() {
            required_revocation = Some(revocation);
        } else {
            other_revocations.push(revocation);
        }
    }

    if let Some(manifest) = required_manifest {
        packed.manifests.push(manifest);
        fits(&packed)?;
    }
    if let Some(revocation) = required_revocation {
        packed.revocations.push(revocation);
        fits(&packed)?;
    }
    for revocation in other_revocations {
        packed.revocations.push(revocation);
        if fits(&packed).is_err() {
            packed.revocations.pop();
        }
    }
    for manifest in other_manifests {
        packed.manifests.push(manifest);
        if fits(&packed).is_err() {
            packed.manifests.pop();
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
        DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1, NodeManifest, REVOCATION_SCHEMA_V1,
        RemoteErrorCode, Revocation, RevocationReason, SignedRevocation, unix_ms_now,
    };

    fn signed_revocation(seed: u8, now: u64) -> SignedRevocation {
        let identity = Identity::from_seed([seed; 32]);
        SignedRevocation::sign(
            &identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms: now,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign revocation")
    }

    fn signed_manifest(seed: u8, now: u64) -> SignedNodeManifest {
        let identity = Identity::from_seed([seed; 32]);
        let body = NodeManifest {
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
        };
        SignedNodeManifest::sign(&identity, body).expect("sign manifest")
    }

    #[test]
    fn directory_messages_roundtrip_deterministically() {
        let now = unix_ms_now().expect("clock");
        let messages = [
            DirectoryMessage::ManifestRequest,
            DirectoryMessage::ManifestResponse(vec![signed_manifest(11, now)]),
            DirectoryMessage::Error(RemoteError::new(None, RemoteErrorCode::Internal, "oops")),
        ];
        for message in messages {
            let first = encode_directory_frame(&message).expect("encode");
            let second = encode_directory_frame(&message).expect("encode");
            assert_eq!(first, second);
            let declared = u32::from_be_bytes(first[..4].try_into().expect("prefix")) as usize;
            assert_eq!(declared, first.len() - 4);
            assert_eq!(u16::from_be_bytes([first[4], first[5]]), DIRECTORY_VERSION);
            assert_eq!(decode_directory_frame(&first).expect("decode"), message);
        }
    }

    #[test]
    fn rejects_malformed_and_hostile_frames() {
        let valid = encode_directory_frame(&DirectoryMessage::ManifestRequest).expect("encode");
        assert!(matches!(
            decode_directory_frame(&[]),
            Err(WireError::UnexpectedEof)
        ));
        assert!(matches!(
            decode_directory_frame(&[0, 0, 0]),
            Err(WireError::UnexpectedEof)
        ));
        assert!(matches!(
            decode_directory_frame(&[0, 0, 0, 0]),
            Err(WireError::EmptyFrame)
        ));
        assert!(matches!(
            decode_directory_frame(&[0xff, 0xff, 0xff, 0xff]),
            Err(WireError::FrameTooLarge { .. })
        ));
        let mut bad_version = valid.clone();
        bad_version[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert!(matches!(
            decode_directory_frame(&bad_version),
            Err(WireError::UnsupportedVersion {
                got: 2,
                expected: 1
            })
        ));
        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(matches!(
            decode_directory_frame(&trailing),
            Err(WireError::LengthMismatch { .. })
        ));
        let truncated = &valid[..valid.len() - 1];
        assert!(matches!(
            decode_directory_frame(truncated),
            Err(WireError::LengthMismatch { .. })
        ));
        assert!(matches!(
            decode_directory_frame(&[0, 0, 0, 1, 0]),
            Err(WireError::TruncatedHeader)
        ));
    }

    #[test]
    fn rejects_invalid_manifest_and_error_payloads() {
        let now = unix_ms_now().expect("clock");
        let mut manifest = signed_manifest(11, now);
        manifest.signature.pop();
        assert!(matches!(
            encode_directory_frame(&DirectoryMessage::ManifestResponse(vec![manifest])),
            Err(WireError::InvalidFrame(_))
        ));

        let too_many: Vec<SignedNodeManifest> = (0..=MAX_MANIFESTS_PER_RESPONSE)
            .map(|_| signed_manifest(12, now))
            .collect();
        assert!(matches!(
            encode_directory_frame(&DirectoryMessage::ManifestResponse(too_many.clone())),
            Err(WireError::InvalidFrame(_))
        ));
        // Craft raw frame bypassing encode validation; decode must reject too.
        let body = codec::encode(&DirectoryMessage::ManifestResponse(too_many)).expect("body");
        let declared = VERSION_BYTES + body.len();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(declared as u32).to_be_bytes());
        raw.extend_from_slice(&DIRECTORY_VERSION.to_be_bytes());
        raw.extend_from_slice(&body);
        assert!(matches!(
            decode_directory_frame(&raw),
            Err(WireError::InvalidFrame(_))
        ));

        let bad_error = RemoteError {
            request_id: None,
            code: RemoteErrorCode::Internal,
            message: "bad\nline".to_owned(),
        };
        assert!(matches!(
            encode_directory_frame(&DirectoryMessage::Error(bad_error)),
            Err(WireError::InvalidFrame(_))
        ));
    }

    #[tokio::test]
    async fn async_frames_roundtrip_and_handle_eof_and_hostile_lengths() {
        let (mut writer, mut reader) = tokio::io::duplex(64 * 1024);
        let now = unix_ms_now().expect("clock");
        let sent = vec![
            DirectoryMessage::ManifestRequest,
            DirectoryMessage::ManifestResponse(vec![
                signed_manifest(13, now),
                signed_manifest(14, now),
            ]),
            DirectoryMessage::Error(RemoteError::new(None, RemoteErrorCode::Overloaded, "busy")),
        ];
        let expected = sent.clone();
        let task = tokio::spawn(async move {
            for message in &sent {
                write_directory_frame(&mut writer, message)
                    .await
                    .expect("write");
            }
        });
        for message in &expected {
            let read = read_directory_frame(&mut reader)
                .await
                .expect("read")
                .expect("frame");
            assert_eq!(&read, message);
        }
        assert!(
            read_directory_frame(&mut reader)
                .await
                .expect("eof")
                .is_none()
        );
        task.await.expect("task");

        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer
            .write_all(&[0xff, 0xff, 0xff, 0xff])
            .await
            .expect("write");
        drop(writer);
        assert!(matches!(
            read_directory_frame(&mut reader).await,
            Err(WireError::FrameTooLarge { .. })
        ));

        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer.write_all(&[0, 0, 0, 0]).await.expect("write");
        drop(writer);
        assert!(matches!(
            read_directory_frame(&mut reader).await,
            Err(WireError::EmptyFrame)
        ));

        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer.write_all(&[0, 0]).await.expect("write partial");
        drop(writer);
        assert!(matches!(
            read_directory_frame(&mut reader).await,
            Err(WireError::UnexpectedEof)
        ));

        let (writer, mut reader) = tokio::io::duplex(16);
        drop(writer);
        assert!(
            read_directory_frame(&mut reader)
                .await
                .expect("eof")
                .is_none()
        );
    }

    #[test]
    fn directory_v2_messages_roundtrip_and_versions_are_isolated() {
        let now = unix_ms_now().expect("clock");
        let view = DirectoryView {
            manifests: vec![signed_manifest(11, now), signed_manifest(12, now)],
            revocations: vec![signed_revocation(13, now)],
        };
        let messages = [
            DirectoryMessageV2::SyncRequest(view.clone()),
            DirectoryMessageV2::SyncResponse(view.clone()),
            DirectoryMessageV2::Error(RemoteError::new(None, RemoteErrorCode::Internal, "oops")),
        ];
        for message in messages {
            let first = encode_directory_v2_frame(&message).expect("encode");
            let second = encode_directory_v2_frame(&message).expect("encode");
            assert_eq!(first, second);
            assert_eq!(
                u16::from_be_bytes([first[4], first[5]]),
                DIRECTORY_V2_VERSION
            );
            assert_eq!(decode_directory_v2_frame(&first).expect("decode"), message);
            // v1 decoder must reject a v2 frame and vice versa.
            assert!(matches!(
                decode_directory_frame(&first),
                Err(WireError::UnsupportedVersion {
                    got: DIRECTORY_V2_VERSION,
                    expected: DIRECTORY_VERSION
                })
            ));
        }
        let legacy = encode_directory_frame(&DirectoryMessage::ManifestRequest).expect("encode");
        assert!(matches!(
            decode_directory_v2_frame(&legacy),
            Err(WireError::UnsupportedVersion {
                got: DIRECTORY_VERSION,
                expected: DIRECTORY_V2_VERSION
            })
        ));
    }

    #[test]
    fn directory_v2_rejects_invalid_revocations_and_over_limit_views() {
        let now = unix_ms_now().expect("clock");

        let mut short_sig = signed_revocation(21, now);
        short_sig.signature.pop();
        assert!(matches!(
            encode_directory_v2_frame(&DirectoryMessageV2::SyncRequest(DirectoryView {
                manifests: vec![],
                revocations: vec![short_sig],
            })),
            Err(WireError::InvalidFrame(_))
        ));

        let identity = Identity::from_seed([22u8; 32]);
        let bad_schema = SignedRevocation {
            revocation: Revocation {
                schema: 2,
                node_id: identity.node_id(),
                issued_unix_ms: now,
                reason: RevocationReason::Retired,
            },
            signature: vec![0u8; 64],
        };
        assert!(matches!(
            encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(DirectoryView {
                manifests: vec![],
                revocations: vec![bad_schema],
            })),
            Err(WireError::InvalidFrame(_))
        ));

        let too_many_manifests: Vec<SignedNodeManifest> = (0..=MAX_MANIFESTS_PER_RESPONSE)
            .map(|index| signed_manifest(u8::try_from(index % 200).expect("seed"), now))
            .collect();
        assert!(matches!(
            encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(DirectoryView {
                manifests: too_many_manifests,
                revocations: vec![],
            })),
            Err(WireError::InvalidFrame(_))
        ));
        let too_many_revocations: Vec<SignedRevocation> = (0..=MAX_REVOCATIONS_PER_SYNC)
            .map(|index| signed_revocation(u8::try_from(index % 200).expect("seed"), now))
            .collect();
        assert!(matches!(
            encode_directory_v2_frame(&DirectoryMessageV2::SyncRequest(DirectoryView {
                manifests: vec![],
                revocations: too_many_revocations.clone(),
            })),
            Err(WireError::InvalidFrame(_))
        ));

        // Raw crafted frame bypassing encode validation must be rejected on decode.
        let body = codec::encode(&DirectoryMessageV2::SyncRequest(DirectoryView {
            manifests: vec![],
            revocations: too_many_revocations,
        }))
        .expect("body");
        let declared = VERSION_BYTES + body.len();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(declared as u32).to_be_bytes());
        raw.extend_from_slice(&DIRECTORY_V2_VERSION.to_be_bytes());
        raw.extend_from_slice(&body);
        assert!(matches!(
            decode_directory_v2_frame(&raw),
            Err(WireError::InvalidFrame(_))
        ));
    }

    #[tokio::test]
    async fn directory_v2_async_frames_handle_eof_and_hostile_lengths() {
        let now = unix_ms_now().expect("clock");
        let view = DirectoryView {
            manifests: vec![signed_manifest(31, now)],
            revocations: vec![signed_revocation(32, now)],
        };
        let (mut writer, mut reader) = tokio::io::duplex(8 * 1024);
        let sent = DirectoryMessageV2::SyncResponse(view);
        let expected = sent.clone();
        let task = tokio::spawn(async move {
            write_directory_v2_frame(&mut writer, &sent)
                .await
                .expect("write");
        });
        assert_eq!(
            read_directory_v2_frame(&mut reader)
                .await
                .expect("read")
                .expect("frame"),
            expected
        );
        assert!(
            read_directory_v2_frame(&mut reader)
                .await
                .expect("eof")
                .is_none()
        );
        task.await.expect("task");

        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer
            .write_all(&[0xff, 0xff, 0xff, 0xff])
            .await
            .expect("write");
        drop(writer);
        assert!(matches!(
            read_directory_v2_frame(&mut reader).await,
            Err(WireError::FrameTooLarge { .. })
        ));
    }

    #[test]
    fn pack_directory_view_prioritizes_required_and_respects_budget() {
        let now = unix_ms_now().expect("clock");
        let own = Identity::from_seed([41u8; 32]);
        let own_id = own.node_id();
        let own_manifest = SignedNodeManifest::sign(
            &own,
            NodeManifest {
                schema: MANIFEST_SCHEMA_V1,
                node_id: own_id,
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
        .expect("sign own");
        let view = DirectoryView {
            manifests: vec![signed_manifest(42, now), own_manifest.clone()],
            revocations: vec![signed_revocation(43, now), signed_revocation(44, now)],
        };

        // Everything fits when using the real frame encoder.
        let all = pack_directory_view(view.clone(), Some(own_id), |candidate| {
            encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(candidate.clone()))
                .map(|_| ())
        })
        .expect("pack all");
        assert_eq!(
            all,
            DirectoryView {
                manifests: vec![own_manifest.clone(), signed_manifest(42, now)],
                revocations: vec![signed_revocation(43, now), signed_revocation(44, now)],
            }
        );

        // Tight budget: required manifest + at most one revocation fits.
        let packed = pack_directory_view(view.clone(), Some(own_id), |candidate| {
            if candidate.manifests.len() > 1 || candidate.revocations.len() > 1 {
                Err(WireError::FrameTooLarge {
                    len: usize::MAX,
                    max: 0,
                })
            } else {
                Ok(())
            }
        })
        .expect("pack tight");
        assert_eq!(
            packed.manifests,
            vec![own_manifest.clone()],
            "required own manifest kept, optional manifest skipped"
        );
        assert_eq!(
            packed.revocations,
            vec![signed_revocation(43, now)],
            "revocations prioritized, optional revocation skipped"
        );

        // Optional-only packing prioritizes revocations over manifests.
        let packed_optional = pack_directory_view(view, None, |candidate| {
            if candidate.manifests.len() + candidate.revocations.len() > 1 {
                Err(WireError::FrameTooLarge {
                    len: usize::MAX,
                    max: 0,
                })
            } else {
                Ok(())
            }
        })
        .expect("pack optional");
        assert!(packed_optional.manifests.is_empty());
        assert_eq!(
            packed_optional.revocations,
            vec![signed_revocation(43, now)]
        );

        // Required own revocation is kept first while the 64-revocation
        // message cap and frame budget trim remote records.
        let mut revocations: Vec<SignedRevocation> = (0..64u8)
            .map(|index| signed_revocation(100 + index, now))
            .collect();
        let own_revocation = signed_revocation(200, now);
        let required_revocation_node = own_revocation.revocation.node_id;
        revocations.push(own_revocation.clone());
        let packed_revocations = pack_directory_view(
            DirectoryView {
                manifests: vec![],
                revocations,
            },
            Some(required_revocation_node),
            |candidate| {
                encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(candidate.clone()))
                    .map(|_| ())
            },
        )
        .expect("pack revocations");
        assert_eq!(
            packed_revocations.revocations.len(),
            MAX_REVOCATIONS_PER_SYNC,
            "at most 64 revocations per message"
        );
        assert_eq!(packed_revocations.revocations[0], own_revocation);
        encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(packed_revocations))
            .expect("packed view encodes");

        // Oversized required record is an error.
        assert!(
            pack_directory_view(
                DirectoryView {
                    manifests: vec![own_manifest],
                    revocations: vec![],
                },
                Some(own_id),
                |candidate| {
                    if candidate.manifests.is_empty() {
                        Ok(())
                    } else {
                        Err(WireError::FrameTooLarge { len: 1, max: 0 })
                    }
                }
            )
            .is_err()
        );
    }
}
