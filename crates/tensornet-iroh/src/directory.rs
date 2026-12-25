//! Framed directory protocol (v1) used for signed node-manifest exchange.
//!
//! One frame on a byte stream is:
//!
//! ```text
//! [u32 frame_len, big-endian][u16 version = 1, big-endian][postcard(DirectoryMessage)]
//! ```
//!
//! `frame_len` counts the version header plus postcard body and must be in
//! `2..=MAX_DIRECTORY_FRAME_BYTES`. The declared length is checked before
//! allocating/reading the body, and the version header is validated before
//! decoding the postcard body. The inference wire contract in
//! `tensornet-net::wire` is intentionally separate so directory/gossip can
//! evolve without changing inference framing.

use std::io::ErrorKind;

use serde::{Deserialize, Serialize};
use tensornet_core::codec;
use tensornet_net::{RemoteError, SignedNodeManifest, WireError};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Current directory protocol version.
pub const DIRECTORY_VERSION: u16 = 1;
/// Maximum `frame_len` (version header + postcard body) in bytes.
pub const MAX_DIRECTORY_FRAME_BYTES: usize = 256 * 1024;
/// Maximum number of signed manifests in one response.
pub const MAX_MANIFESTS_PER_RESPONSE: usize = 64;

const LENGTH_PREFIX_BYTES: usize = 4;
const VERSION_BYTES: usize = 2;

/// Messages of the TensorNet directory protocol.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DirectoryMessage {
    /// Request the responder's known signed node manifests.
    ManifestRequest,
    /// Signed manifests the responder can serve.
    ManifestResponse(Vec<SignedNodeManifest>),
    /// Sanitized remote error.
    Error(RemoteError),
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
            Self::ManifestResponse(manifests) => {
                if manifests.len() > MAX_MANIFESTS_PER_RESPONSE {
                    return Err(WireError::InvalidFrame(format!(
                        "manifest response contains {} manifests (max {MAX_MANIFESTS_PER_RESPONSE})",
                        manifests.len()
                    )));
                }
                for manifest in manifests {
                    manifest.manifest.validate().map_err(|err| {
                        WireError::InvalidFrame(format!("invalid manifest in response: {err}"))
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
            Self::Error(error) => error.validate(),
        }
    }
}

/// Encodes and validates one complete directory frame.
///
/// # Errors
///
/// Returns [`WireError`] for invalid content, unsupported version, encoding
/// failure, or frame-size overflow.
pub fn encode_directory_frame(message: &DirectoryMessage) -> Result<Vec<u8>, WireError> {
    message.validate()?;
    let body = codec::encode(message).map_err(|err| WireError::Encode(err.to_string()))?;
    let declared = VERSION_BYTES
        .checked_add(body.len())
        .ok_or(WireError::FrameTooLarge {
            len: usize::MAX,
            max: MAX_DIRECTORY_FRAME_BYTES,
        })?;
    if declared > MAX_DIRECTORY_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_DIRECTORY_FRAME_BYTES,
        });
    }
    let mut out = Vec::with_capacity(LENGTH_PREFIX_BYTES + declared);
    out.extend_from_slice(&(declared as u32).to_be_bytes());
    out.extend_from_slice(&DIRECTORY_VERSION.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decodes and validates one complete directory frame.
///
/// # Errors
///
/// Returns [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid content.
pub fn decode_directory_frame(bytes: &[u8]) -> Result<DirectoryMessage, WireError> {
    if bytes.len() < LENGTH_PREFIX_BYTES {
        return Err(WireError::UnexpectedEof);
    }
    let mut prefix = [0u8; LENGTH_PREFIX_BYTES];
    prefix.copy_from_slice(&bytes[..LENGTH_PREFIX_BYTES]);
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > MAX_DIRECTORY_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_DIRECTORY_FRAME_BYTES,
        });
    }
    let actual = bytes.len() - LENGTH_PREFIX_BYTES;
    if actual != declared {
        return Err(WireError::LengthMismatch { declared, actual });
    }
    if declared < VERSION_BYTES {
        return Err(WireError::TruncatedHeader);
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    if version != DIRECTORY_VERSION {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: DIRECTORY_VERSION,
        });
    }
    let message: DirectoryMessage = codec::decode(&bytes[LENGTH_PREFIX_BYTES + VERSION_BYTES..])
        .map_err(|err| WireError::Decode(err.to_string()))?;
    message.validate()?;
    Ok(message)
}

/// Writes one complete directory frame to `writer`.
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

/// Reads one complete directory frame from `reader`.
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
    if declared > MAX_DIRECTORY_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_DIRECTORY_FRAME_BYTES,
        });
    }
    if declared < VERSION_BYTES {
        return Err(WireError::TruncatedHeader);
    }
    let mut raw = vec![0u8; LENGTH_PREFIX_BYTES + declared];
    raw[..LENGTH_PREFIX_BYTES].copy_from_slice(&prefix);
    read_exact_wire(reader, &mut raw[LENGTH_PREFIX_BYTES..]).await?;
    decode_directory_frame(&raw).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile};
    use tensornet_crypto::Identity;
    use tensornet_net::{
        DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1, NodeManifest, RemoteErrorCode, unix_ms_now,
    };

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
}
