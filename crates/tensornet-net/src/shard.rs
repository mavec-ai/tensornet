//! Versioned shard RPC messages, validation and frame codec.
//!
//! Frames use `[u32 BE len][u16 BE version=1][postcard(message)]` with `len`
//! counting version plus body and bounded by [`MAX_SHARD_FRAME_BYTES`].

use std::io::ErrorKind;

use serde::{Deserialize, Serialize};
use tensornet_core::{RECEIPT_SCHEMA_V1, RequestId, codec, validate_model_id};
use tensornet_crypto::SignedReceipt;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::{MAX_CONTEXT_TOKENS, MAX_OUTPUT_BYTES, MAX_REQUEST_TOKENS, RemoteError, WireError};

pub use tensornet_core::{
    MAX_SHARD_FORWARD_TOKENS, MAX_SHARD_ROLLBACK_TOKENS, ShardForwardInput, ShardForwardOutput,
};

/// Shard RPC protocol version.
pub const SHARD_PROTOCOL_VERSION: u16 = 1;
/// Maximum shard frame length (version + postcard body).
pub const MAX_SHARD_FRAME_BYTES: usize = 5 * 1024 * 1024;
/// Maximum `output_text` bytes in a finalize request.
pub const MAX_SHARD_OUTPUT_BYTES: usize = MAX_OUTPUT_BYTES;

/// Open one shard session for a contiguous layer range.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardOpen {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Model id (validated model identifier).
    pub model: String,
    /// Inclusive first layer.
    pub layer_lo: u32,
    /// Exclusive last layer.
    pub layer_hi: u32,
    /// Context-token reservation hint.
    pub context_tokens: u32,
}

/// Forward one input batch through the stage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardForward {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Prompt messages, token ids or hidden states.
    pub input: ShardForwardInput,
}

/// Roll back the most recent speculative KV entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRollback {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Number of KV entries to discard.
    pub tokens: u32,
}

/// Finalize a stage session and request its signed receipt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardFinalize {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
    /// Accepted output token count for this request.
    pub accepted_tokens: u32,
    /// Final output text (final stage only; `None` for other stages).
    pub output_text: Option<String>,
}

/// Close one stage session (idempotent).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardClose {
    /// Request id bound to the session.
    pub request_id: RequestId,
    /// Stage index within the ring.
    pub chunk: u32,
}

/// One shard RPC request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardRequest {
    /// Open a session.
    Open(ShardOpen),
    /// Forward a batch.
    Forward(ShardForward),
    /// Roll back KV entries.
    Rollback(ShardRollback),
    /// Finalize and obtain a signed stage receipt.
    Finalize(ShardFinalize),
    /// Close a session.
    Close(ShardClose),
}

impl ShardRequest {
    /// Request id carried by this request.
    #[must_use]
    pub fn request_id(&self) -> &RequestId {
        match self {
            Self::Open(request) => &request.request_id,
            Self::Forward(request) => &request.request_id,
            Self::Rollback(request) => &request.request_id,
            Self::Finalize(request) => &request.request_id,
            Self::Close(request) => &request.request_id,
        }
    }

    /// Validates wire-visible request invariants.
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] when a field violates protocol
    /// bounds.
    pub fn validate(&self) -> Result<(), WireError> {
        match self {
            Self::Open(open) => {
                validate_request_id(&open.request_id)?;
                validate_model_id(&open.model)
                    .map_err(|err| WireError::InvalidFrame(format!("shard open model: {err}")))?;
                if open.layer_lo >= open.layer_hi {
                    return Err(WireError::InvalidFrame(format!(
                        "shard open layer range must be non-empty, got {}..{}",
                        open.layer_lo, open.layer_hi
                    )));
                }
                if open.context_tokens == 0 || open.context_tokens > MAX_CONTEXT_TOKENS {
                    return Err(WireError::InvalidFrame(format!(
                        "shard open context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {}",
                        open.context_tokens
                    )));
                }
                Ok(())
            }
            Self::Forward(forward) => {
                validate_request_id(&forward.request_id)?;
                forward
                    .input
                    .validate_wire()
                    .map_err(|err| WireError::InvalidFrame(format!("shard forward input: {err}")))
            }
            Self::Rollback(rollback) => {
                validate_request_id(&rollback.request_id)?;
                if rollback.tokens == 0 || rollback.tokens > MAX_SHARD_ROLLBACK_TOKENS {
                    return Err(WireError::InvalidFrame(format!(
                        "shard rollback tokens must be 1..={MAX_SHARD_ROLLBACK_TOKENS}, got {}",
                        rollback.tokens
                    )));
                }
                Ok(())
            }
            Self::Finalize(finalize) => {
                validate_request_id(&finalize.request_id)?;
                if finalize.accepted_tokens == 0 || finalize.accepted_tokens > MAX_REQUEST_TOKENS {
                    return Err(WireError::InvalidFrame(format!(
                        "shard finalize accepted_tokens must be 1..={MAX_REQUEST_TOKENS}, got {}",
                        finalize.accepted_tokens
                    )));
                }
                if let Some(text) = &finalize.output_text
                    && text.len() > MAX_SHARD_OUTPUT_BYTES
                {
                    return Err(WireError::InvalidFrame(format!(
                        "shard finalize output_text exceeds {MAX_SHARD_OUTPUT_BYTES} bytes"
                    )));
                }
                Ok(())
            }
            Self::Close(close) => validate_request_id(&close.request_id),
        }
    }
}

/// One shard RPC response payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardResponse {
    /// Session opened.
    Opened,
    /// Forward output.
    Forward(ShardForwardOutput),
    /// KV rollback applied.
    RolledBack,
    /// Final signed stage receipt.
    Finalized(SignedReceipt),
    /// Session closed (or already absent).
    Closed,
}

/// Shard RPC reply: success response or sanitized remote error.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardReply {
    /// Successful response.
    Ok(ShardResponse),
    /// Remote application/transport error.
    Error(RemoteError),
}

impl ShardReply {
    /// Validates wire-visible reply invariants.
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] when a response field violates
    /// protocol bounds.
    pub fn validate(&self) -> Result<(), WireError> {
        match self {
            Self::Ok(response) => match response {
                ShardResponse::Opened | ShardResponse::RolledBack | ShardResponse::Closed => Ok(()),
                ShardResponse::Forward(output) => {
                    output
                        .validate_wire()
                        .map_err(|err| WireError::InvalidFrame(format!("shard reply: {err}")))?;
                    if let Some(prompt_tokens) = output.prompt_tokens
                        && (prompt_tokens == 0 || prompt_tokens > MAX_REQUEST_TOKENS)
                    {
                        return Err(WireError::InvalidFrame(format!(
                            "shard reply prompt_tokens must be 1..={MAX_REQUEST_TOKENS}, got {prompt_tokens}"
                        )));
                    }
                    Ok(())
                }
                ShardResponse::Finalized(receipt) => {
                    let body = &receipt.body;
                    validate_request_id(&body.request_id)?;
                    if body.schema != RECEIPT_SCHEMA_V1 {
                        return Err(WireError::InvalidFrame(format!(
                            "shard receipt schema must be {RECEIPT_SCHEMA_V1}, got {}",
                            body.schema
                        )));
                    }
                    if body.layer_lo >= body.layer_hi {
                        return Err(WireError::InvalidFrame(format!(
                            "shard receipt layer range must be non-empty, got {}..{}",
                            body.layer_lo, body.layer_hi
                        )));
                    }
                    if body.accepted_tokens == 0 || body.accepted_tokens > MAX_REQUEST_TOKENS {
                        return Err(WireError::InvalidFrame(format!(
                            "shard receipt accepted_tokens must be 1..={MAX_REQUEST_TOKENS}, got {}",
                            body.accepted_tokens
                        )));
                    }
                    Ok(())
                }
            },
            Self::Error(error) => error.validate(),
        }
    }
}

fn validate_request_id(request_id: &RequestId) -> Result<(), WireError> {
    request_id
        .validate()
        .map_err(|err| WireError::InvalidFrame(format!("shard request_id: {err}")))
}

fn encode_shard_frame<T: Serialize>(
    message: &T,
    validate: impl FnOnce() -> Result<(), WireError>,
) -> Result<Vec<u8>, WireError> {
    validate()?;
    let body = codec::encode(message).map_err(|err| WireError::Encode(err.to_string()))?;
    let declared = 2usize
        .checked_add(body.len())
        .ok_or(WireError::FrameTooLarge {
            len: usize::MAX,
            max: MAX_SHARD_FRAME_BYTES,
        })?;
    if declared > MAX_SHARD_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_SHARD_FRAME_BYTES,
        });
    }
    let len = u32::try_from(declared).map_err(|_| WireError::FrameTooLarge {
        len: declared,
        max: MAX_SHARD_FRAME_BYTES,
    })?;
    let mut out = Vec::with_capacity(4 + declared);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&SHARD_PROTOCOL_VERSION.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

pub(crate) fn encode_shard_request_frame(request: &ShardRequest) -> Result<Vec<u8>, WireError> {
    encode_shard_frame(request, || request.validate())
}

fn decode_shard_body<T: for<'de> Deserialize<'de>>(body: &[u8]) -> Result<T, WireError> {
    codec::decode(body).map_err(|err| WireError::Decode(err.to_string()))
}

pub(crate) fn decode_shard_request_frame(bytes: &[u8]) -> Result<ShardRequest, WireError> {
    let body = decode_shard_frame_body(bytes)?;
    let request: ShardRequest = decode_shard_body(body)?;
    request.validate()?;
    Ok(request)
}

pub(crate) fn encode_shard_reply_frame(reply: &ShardReply) -> Result<Vec<u8>, WireError> {
    encode_shard_frame(reply, || reply.validate())
}

pub(crate) fn decode_shard_reply_frame(bytes: &[u8]) -> Result<ShardReply, WireError> {
    let body = decode_shard_frame_body(bytes)?;
    let reply: ShardReply = decode_shard_body(body)?;
    reply.validate()?;
    Ok(reply)
}

fn decode_shard_frame_body(bytes: &[u8]) -> Result<&[u8], WireError> {
    if bytes.len() < 4 {
        return Err(WireError::UnexpectedEof);
    }
    let prefix: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > MAX_SHARD_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_SHARD_FRAME_BYTES,
        });
    }
    if declared < 2 {
        return Err(WireError::TruncatedHeader);
    }
    let actual = bytes.len() - 4;
    if actual != declared {
        return Err(WireError::LengthMismatch { declared, actual });
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    if version != SHARD_PROTOCOL_VERSION {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: SHARD_PROTOCOL_VERSION,
        });
    }
    Ok(&bytes[6..])
}

async fn read_exact_shard<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut [u8],
) -> Result<(), WireError> {
    match reader.read_exact(buf).await {
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::UnexpectedEof => Err(WireError::UnexpectedEof),
        Err(err) => Err(WireError::Io(err)),
    }
}

async fn read_shard_frame_body<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<Vec<u8>>, WireError> {
    let mut prefix = [0u8; 4];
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
    read_exact_shard(reader, &mut prefix[1..]).await?;
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > MAX_SHARD_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_SHARD_FRAME_BYTES,
        });
    }
    if declared < 2 {
        return Err(WireError::TruncatedHeader);
    }
    let mut body = vec![0u8; declared];
    read_exact_shard(reader, &mut body).await?;
    let version = u16::from_be_bytes([body[0], body[1]]);
    if version != SHARD_PROTOCOL_VERSION {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: SHARD_PROTOCOL_VERSION,
        });
    }
    Ok(Some(body[2..].to_vec()))
}

/// Writes one shard request frame after validating and encoding it.
///
/// # Errors
///
/// Returns validation/encoding errors or [`WireError::Io`].
pub async fn write_shard_request<W: AsyncWrite + Unpin>(
    writer: &mut W,
    request: &ShardRequest,
) -> Result<(), WireError> {
    let bytes = encode_shard_request_frame(request)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

/// Reads one shard request frame; clean EOF before the first byte returns
/// `Ok(None)`. Declared length is capped before allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths/versions,
/// truncation, decode failures or invalid fields.
pub async fn read_shard_request<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<ShardRequest>, WireError> {
    let Some(body) = read_shard_frame_body(reader).await? else {
        return Ok(None);
    };
    let request: ShardRequest = decode_shard_body(&body)?;
    request.validate()?;
    Ok(Some(request))
}

/// Writes one shard reply frame after validating and encoding it.
///
/// # Errors
///
/// Returns validation/encoding errors or [`WireError::Io`].
pub async fn write_shard_reply<W: AsyncWrite + Unpin>(
    writer: &mut W,
    reply: &ShardReply,
) -> Result<(), WireError> {
    let bytes = encode_shard_reply_frame(reply)?;
    writer.write_all(&bytes).await?;
    Ok(())
}

/// Reads one shard reply frame; clean EOF before the first byte returns
/// `Ok(None)`. Declared length is capped before allocation.
///
/// # Errors
///
/// Returns [`WireError`] for I/O failures, hostile lengths/versions,
/// truncation, decode failures or invalid fields.
pub async fn read_shard_reply<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<ShardReply>, WireError> {
    let Some(body) = read_shard_frame_body(reader).await? else {
        return Ok(None);
    };
    let reply: ShardReply = decode_shard_body(&body)?;
    reply.validate()?;
    Ok(Some(reply))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::{
        DEFAULT_MANIFEST_TTL_MS, LocalNetwork, MANIFEST_SCHEMA_V1, MAX_CONTEXT_TOKENS,
        MAX_OUTPUT_BYTES, MAX_REQUEST_TOKENS, NetError, NodeManifest, NodeService,
        REVOCATION_SCHEMA_V1, RemoteError, RemoteErrorCode, Revocation, RevocationReason,
        SignedNodeManifest, SignedRevocation, unix_ms_now,
    };
    use async_trait::async_trait;
    use tensornet_core::{
        ActivationEncoding, ActivationTensor, ChatMessage, DeviceKind, DeviceProfile,
        MAX_ACTIVATION_BYTES, ModelProfile, RECEIPT_SCHEMA_V1, ReceiptBody, RequestId,
    };
    use tensornet_crypto::{Identity, SignedReceipt, sign_receipt};
    use tokio::io::{AsyncWriteExt, duplex};

    fn req_id() -> RequestId {
        RequestId::parse("req-shard").expect("id")
    }

    fn tensor(rows: u32) -> ActivationTensor {
        ActivationTensor::from_f32(
            rows,
            8,
            ActivationEncoding::F32Le,
            &vec![0.0; (rows * 8) as usize],
        )
        .expect("tensor")
    }

    fn signed_receipt(request_id: RequestId, chunk: u32) -> SignedReceipt {
        let identity = Identity::from_seed([1u8; 32]);
        sign_receipt(
            &identity,
            ReceiptBody {
                schema: RECEIPT_SCHEMA_V1,
                request_id,
                chunk,
                layer_lo: 0,
                layer_hi: 4,
                model_digest: [3u8; 32],
                engine_digest: [4u8; 32],
                input_digest: [5u8; 32],
                output_digest: [6u8; 32],
                accepted_tokens: 2,
                nonce: [7u8; 16],
                issued_unix_ms: 100,
            },
        )
        .expect("sign")
    }

    fn sample_requests() -> Vec<ShardRequest> {
        vec![
            ShardRequest::Open(ShardOpen {
                request_id: req_id(),
                chunk: 0,
                model: "shard-ref-tiny".to_owned(),
                layer_lo: 0,
                layer_hi: 4,
                context_tokens: 64,
            }),
            ShardRequest::Forward(ShardForward {
                request_id: req_id(),
                chunk: 0,
                input: ShardForwardInput::Prompt {
                    messages: vec![ChatMessage::new("user", "hello")],
                },
            }),
            ShardRequest::Forward(ShardForward {
                request_id: req_id(),
                chunk: 0,
                input: ShardForwardInput::Tokens { ids: vec![1, 2, 3] },
            }),
            ShardRequest::Forward(ShardForward {
                request_id: req_id(),
                chunk: 1,
                input: ShardForwardInput::Hidden(tensor(2)),
            }),
            ShardRequest::Rollback(ShardRollback {
                request_id: req_id(),
                chunk: 0,
                tokens: 5,
            }),
            ShardRequest::Finalize(ShardFinalize {
                request_id: req_id(),
                chunk: 0,
                accepted_tokens: 2,
                output_text: None,
            }),
            ShardRequest::Finalize(ShardFinalize {
                request_id: req_id(),
                chunk: 1,
                accepted_tokens: 2,
                output_text: Some("hello world".to_owned()),
            }),
            ShardRequest::Close(ShardClose {
                request_id: req_id(),
                chunk: 1,
            }),
        ]
    }

    fn sample_replies() -> Vec<ShardReply> {
        vec![
            ShardReply::Ok(ShardResponse::Opened),
            ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: Some(tensor(2)),
                logits: None,
                prompt_tokens: Some(2),
            })),
            ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: None,
                logits: Some(tensor(2)),
                prompt_tokens: None,
            })),
            ShardReply::Ok(ShardResponse::RolledBack),
            ShardReply::Ok(ShardResponse::Finalized(signed_receipt(req_id(), 0))),
            ShardReply::Ok(ShardResponse::Closed),
            ShardReply::Error(RemoteError::new(
                Some(req_id()),
                RemoteErrorCode::HandlerFailed,
                "shard failed",
            )),
            ShardReply::Error(RemoteError::new(
                None,
                RemoteErrorCode::Overloaded,
                "too many in-flight requests",
            )),
        ]
    }

    async fn roundtrip_request(request: &ShardRequest) {
        let (mut writer, mut reader) = duplex(MAX_SHARD_FRAME_BYTES + 1024);
        write_shard_request(&mut writer, request)
            .await
            .expect("write request");
        drop(writer);
        let decoded = read_shard_request(&mut reader)
            .await
            .expect("read request")
            .expect("frame present");
        assert_eq!(&decoded, request);
    }

    async fn roundtrip_reply(reply: &ShardReply) {
        let (mut writer, mut reader) = duplex(MAX_SHARD_FRAME_BYTES + 1024);
        write_shard_reply(&mut writer, reply)
            .await
            .expect("write reply");
        drop(writer);
        let decoded = read_shard_reply(&mut reader)
            .await
            .expect("read reply")
            .expect("frame present");
        assert_eq!(&decoded, reply);
    }

    #[tokio::test]
    async fn frame_roundtrips_all_variants_and_max_sizes() {
        for request in sample_requests() {
            assert_eq!(request.request_id(), &req_id());
            roundtrip_request(&request).await;
        }
        for reply in sample_replies() {
            roundtrip_reply(&reply).await;
        }
        // Maximum F32 activation tensor (4 MiB) fits the 5 MiB shard frame.
        let max_tensor = ActivationTensor::from_bytes(
            256,
            4096,
            ActivationEncoding::F32Le,
            vec![0u8; MAX_ACTIVATION_BYTES],
        )
        .expect("max tensor");
        roundtrip_reply(&ShardReply::Ok(ShardResponse::Forward(
            ShardForwardOutput {
                hidden: None,
                logits: Some(max_tensor.clone()),
                prompt_tokens: None,
            },
        )))
        .await;
        roundtrip_request(&ShardRequest::Forward(ShardForward {
            request_id: req_id(),
            chunk: 1,
            input: ShardForwardInput::Hidden(max_tensor),
        }))
        .await;
        // Maximum output text (2 MiB) fits.
        let max_text = "x".repeat(MAX_OUTPUT_BYTES);
        roundtrip_request(&ShardRequest::Finalize(ShardFinalize {
            request_id: req_id(),
            chunk: 1,
            accepted_tokens: MAX_REQUEST_TOKENS,
            output_text: Some(max_text.clone()),
        }))
        .await;
        assert_eq!(max_text.len(), MAX_SHARD_OUTPUT_BYTES);
        assert_eq!(MAX_SHARD_FRAME_BYTES, 5 * 1024 * 1024);
        assert_eq!(MAX_SHARD_FORWARD_TOKENS, 128);
        assert_eq!(MAX_SHARD_ROLLBACK_TOKENS, 128);
        assert_eq!(SHARD_PROTOCOL_VERSION, 1);
    }

    async fn read_request_bytes(bytes: &[u8]) -> Result<Option<ShardRequest>, WireError> {
        let (mut writer, mut reader) = duplex(bytes.len().max(8) + 8);
        writer.write_all(bytes).await.expect("write bytes");
        drop(writer);
        read_shard_request(&mut reader).await
    }

    async fn read_reply_bytes(bytes: &[u8]) -> Result<Option<ShardReply>, WireError> {
        let (mut writer, mut reader) = duplex(bytes.len().max(8) + 8);
        writer.write_all(bytes).await.expect("write bytes");
        drop(writer);
        read_shard_reply(&mut reader).await
    }

    fn wrap_unchecked<T: serde::Serialize>(message: &T) -> Vec<u8> {
        let body = tensornet_core::codec::encode(message).expect("encode unchecked");
        let declared = (2 + body.len()) as u32;
        let mut frame = declared.to_be_bytes().to_vec();
        frame.extend_from_slice(&SHARD_PROTOCOL_VERSION.to_be_bytes());
        frame.extend_from_slice(&body);
        frame
    }

    fn encode_unchecked_request(request: &ShardRequest) -> Vec<u8> {
        wrap_unchecked(request)
    }

    fn encode_unchecked_reply(reply: &ShardReply) -> Vec<u8> {
        wrap_unchecked(reply)
    }

    #[tokio::test]
    async fn hostile_lengths_versions_eof_and_trailing_rejected() {
        assert!(read_request_bytes(&[]).await.expect("clean eof").is_none());
        assert!(read_reply_bytes(&[]).await.expect("clean eof").is_none());
        assert!(matches!(
            decode_shard_request_frame(&[0, 0, 0, 1]),
            Err(WireError::TruncatedHeader)
        ));
        // Wrong frame type: a valid reply payload read as a request and vice versa.
        let reply_frame = encode_shard_reply_frame(&sample_replies()[0]).expect("reply frame");
        assert!(matches!(
            read_request_bytes(&reply_frame).await,
            Err(WireError::Decode(_) | WireError::InvalidFrame(_))
        ));
        let request_frame =
            encode_shard_request_frame(&sample_requests()[0]).expect("request frame");
        assert!(matches!(
            read_reply_bytes(&request_frame).await,
            Err(WireError::Decode(_) | WireError::InvalidFrame(_))
        ));
        // Well-framed payload with invalid fields still fails validation on read.
        let invalid_request = ShardRequest::Rollback(ShardRollback {
            request_id: req_id(),
            chunk: 0,
            tokens: 0,
        });
        let invalid_request_frame = encode_unchecked_request(&invalid_request);
        assert!(matches!(
            read_request_bytes(&invalid_request_frame).await,
            Err(WireError::InvalidFrame(_))
        ));
        let invalid_reply = ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
            hidden: None,
            logits: None,
            prompt_tokens: None,
        }));
        let invalid_reply_frame = encode_unchecked_reply(&invalid_reply);
        assert!(matches!(
            read_reply_bytes(&invalid_reply_frame).await,
            Err(WireError::InvalidFrame(_))
        ));
        for bytes in [vec![0, 0, 0, 0], vec![0, 0, 0, 1], vec![0, 0]] {
            assert!(read_request_bytes(&bytes).await.is_err(), "{bytes:?}");
        }
        // Oversized declared length is rejected from the 4-byte header alone.
        let oversized = ((MAX_SHARD_FRAME_BYTES + 1) as u32).to_be_bytes();
        assert!(matches!(
            read_request_bytes(&oversized).await,
            Err(WireError::FrameTooLarge {
                len,
                max
            }) if len == MAX_SHARD_FRAME_BYTES + 1 && max == MAX_SHARD_FRAME_BYTES
        ));
        assert!(matches!(
            read_reply_bytes(&[0, 0, 0, 0]).await,
            Err(WireError::EmptyFrame)
        ));
        // Bad version (declared 2 = version only).
        assert!(matches!(
            read_request_bytes(&[0, 0, 0, 2, 0, 2]).await,
            Err(WireError::UnsupportedVersion {
                got: 2,
                expected: 1
            })
        ));
        // Truncated body.
        assert!(matches!(
            read_request_bytes(&[0, 0, 0, 10, 0, 1, 0xaa, 0xbb]).await,
            Err(WireError::UnexpectedEof)
        ));
        // Trailing byte inside declared body is rejected by codec::decode.
        let body = tensornet_core::codec::encode(&sample_requests()[0]).expect("encode body");
        let declared = (2 + body.len() + 1) as u32;
        let mut trailing = declared.to_be_bytes().to_vec();
        trailing.extend_from_slice(&1u16.to_be_bytes());
        trailing.extend_from_slice(&body);
        trailing.push(0);
        assert!(matches!(
            read_request_bytes(&trailing).await,
            Err(WireError::Decode(_))
        ));
    }

    #[test]
    fn message_validation_rejects_invalid_fields() {
        let valid_open = ShardOpen {
            request_id: req_id(),
            chunk: 0,
            model: "shard-ref-tiny".to_owned(),
            layer_lo: 0,
            layer_hi: 4,
            context_tokens: 64,
        };
        assert!(ShardRequest::Open(valid_open.clone()).validate().is_ok());
        let mut bad = valid_open.clone();
        bad.layer_hi = 0;
        assert!(ShardRequest::Open(bad).validate().is_err());
        let mut bad = valid_open.clone();
        bad.model = "bad id!".to_owned();
        assert!(ShardRequest::Open(bad).validate().is_err());
        let mut bad = valid_open.clone();
        bad.context_tokens = 0;
        assert!(ShardRequest::Open(bad).validate().is_err());
        let mut bad = valid_open;
        bad.context_tokens = MAX_CONTEXT_TOKENS + 1;
        assert!(ShardRequest::Open(bad).validate().is_err());

        for ids in [vec![], vec![1u32; MAX_SHARD_FORWARD_TOKENS as usize + 1]] {
            assert!(
                ShardRequest::Forward(ShardForward {
                    request_id: req_id(),
                    chunk: 0,
                    input: ShardForwardInput::Tokens { ids },
                })
                .validate()
                .is_err()
            );
        }
        assert!(
            ShardRequest::Forward(ShardForward {
                request_id: req_id(),
                chunk: 0,
                input: ShardForwardInput::Tokens {
                    ids: vec![1; MAX_SHARD_FORWARD_TOKENS as usize]
                },
            })
            .validate()
            .is_ok()
        );
        assert!(
            ShardRequest::Forward(ShardForward {
                request_id: req_id(),
                chunk: 0,
                input: ShardForwardInput::Prompt { messages: vec![] },
            })
            .validate()
            .is_err()
        );
        for tokens in [0, MAX_SHARD_ROLLBACK_TOKENS + 1] {
            assert!(
                ShardRequest::Rollback(ShardRollback {
                    request_id: req_id(),
                    chunk: 0,
                    tokens,
                })
                .validate()
                .is_err()
            );
        }
        assert!(
            ShardRequest::Rollback(ShardRollback {
                request_id: req_id(),
                chunk: 0,
                tokens: MAX_SHARD_ROLLBACK_TOKENS,
            })
            .validate()
            .is_ok()
        );
        for accepted_tokens in [0, MAX_REQUEST_TOKENS + 1] {
            assert!(
                ShardRequest::Finalize(ShardFinalize {
                    request_id: req_id(),
                    chunk: 0,
                    accepted_tokens,
                    output_text: None,
                })
                .validate()
                .is_err()
            );
        }
        assert!(
            ShardRequest::Finalize(ShardFinalize {
                request_id: req_id(),
                chunk: 0,
                accepted_tokens: 1,
                output_text: Some("x".repeat(MAX_SHARD_OUTPUT_BYTES + 1)),
            })
            .validate()
            .is_err()
        );
        assert!(
            ShardRequest::Close(ShardClose {
                request_id: req_id(),
                chunk: 0,
            })
            .validate()
            .is_ok()
        );

        // Reply validation.
        assert!(
            ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: None,
                logits: None,
                prompt_tokens: None,
            }))
            .validate()
            .is_err()
        );
        assert!(
            ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: Some(tensor(1)),
                logits: Some(tensor(1)),
                prompt_tokens: None,
            }))
            .validate()
            .is_err()
        );
        for prompt_tokens in [Some(0), Some(MAX_REQUEST_TOKENS + 1)] {
            assert!(
                ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                    hidden: Some(tensor(1)),
                    logits: None,
                    prompt_tokens,
                }))
                .validate()
                .is_err()
            );
        }
        assert!(
            ShardReply::Ok(ShardResponse::Forward(ShardForwardOutput {
                hidden: Some(tensor(1)),
                logits: None,
                prompt_tokens: Some(MAX_REQUEST_TOKENS),
            }))
            .validate()
            .is_ok()
        );

        let base = signed_receipt(req_id(), 0);
        assert!(
            ShardReply::Ok(ShardResponse::Finalized(base.clone()))
                .validate()
                .is_ok()
        );
        let mut bad = base.clone();
        bad.body.schema = 99;
        assert!(
            ShardReply::Ok(ShardResponse::Finalized(bad))
                .validate()
                .is_err()
        );
        let mut bad = base.clone();
        bad.body.layer_lo = 4;
        bad.body.layer_hi = 4;
        assert!(
            ShardReply::Ok(ShardResponse::Finalized(bad))
                .validate()
                .is_err()
        );
        let mut bad = base.clone();
        bad.body.accepted_tokens = 0;
        assert!(
            ShardReply::Ok(ShardResponse::Finalized(bad))
                .validate()
                .is_err()
        );
        let mut bad = base.clone();
        bad.body.accepted_tokens = MAX_REQUEST_TOKENS + 1;
        assert!(
            ShardReply::Ok(ShardResponse::Finalized(bad))
                .validate()
                .is_err()
        );
        // Error variants validate via RemoteError.
        assert!(
            ShardReply::Error(RemoteError::new(None, RemoteErrorCode::Internal, "ok"))
                .validate()
                .is_ok()
        );
        assert!(
            ShardReply::Error(RemoteError {
                request_id: None,
                code: RemoteErrorCode::Internal,
                message: "bad\ncontrol".to_owned(),
            })
            .validate()
            .is_err()
        );
        assert!(
            ShardReply::Error(RemoteError {
                request_id: None,
                code: RemoteErrorCode::Internal,
                message: "   ".to_owned(),
            })
            .validate()
            .is_err()
        );
        assert!(
            ShardReply::Error(RemoteError {
                request_id: None,
                code: RemoteErrorCode::Internal,
                message: "x".repeat(crate::MAX_REMOTE_ERROR_BYTES + 1),
            })
            .validate()
            .is_err()
        );
    }

    fn shard_model() -> ModelProfile {
        ModelProfile {
            id: "shard-ref-tiny".to_owned(),
            digest: [3u8; 32],
            layers: 4,
            weights_mb: 16,
            kv_kb_per_token: 1,
        }
    }

    fn manifest(identity: &Identity) -> SignedNodeManifest {
        let now = unix_ms_now().expect("clock");
        SignedNodeManifest::sign(
            identity,
            NodeManifest {
                schema: MANIFEST_SCHEMA_V1,
                node_id: identity.node_id(),
                device: DeviceProfile {
                    kind: DeviceKind::Cpu,
                    memory_mb: 1_024,
                    reserve_mb: 256,
                },
                models: vec![shard_model()],
                engine_digest: [9u8; 32],
                issued_unix_ms: now,
                expires_unix_ms: now + DEFAULT_MANIFEST_TTL_MS,
            },
        )
        .expect("sign manifest")
    }

    struct ShardEcho {
        identity: Identity,
    }

    #[async_trait]
    impl NodeService for ShardEcho {
        async fn infer(
            &self,
            _request: crate::InferRequest,
        ) -> Result<crate::InferResponse, NetError> {
            Err(NetError::Handler("unused".to_owned()))
        }

        async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
            match request {
                ShardRequest::Open(_) => Ok(ShardResponse::Opened),
                ShardRequest::Forward(_) => Ok(ShardResponse::Forward(ShardForwardOutput {
                    hidden: Some(tensor(2)),
                    logits: None,
                    prompt_tokens: Some(2),
                })),
                ShardRequest::Rollback(_) => Ok(ShardResponse::RolledBack),
                ShardRequest::Finalize(finalize) => {
                    let receipt = sign_receipt(
                        &self.identity,
                        ReceiptBody {
                            schema: RECEIPT_SCHEMA_V1,
                            request_id: finalize.request_id,
                            chunk: finalize.chunk,
                            layer_lo: 0,
                            layer_hi: 4,
                            model_digest: [3u8; 32],
                            engine_digest: [9u8; 32],
                            input_digest: [1u8; 32],
                            output_digest: [2u8; 32],
                            accepted_tokens: finalize.accepted_tokens,
                            nonce: [0u8; 16],
                            issued_unix_ms: 1,
                        },
                    )
                    .map_err(|err| NetError::Handler(err.to_string()))?;
                    Ok(ShardResponse::Finalized(receipt))
                }
                ShardRequest::Close(_) => Ok(ShardResponse::Closed),
            }
        }
    }

    struct DefaultShardService;

    #[async_trait]
    impl NodeService for DefaultShardService {
        async fn infer(
            &self,
            _request: crate::InferRequest,
        ) -> Result<crate::InferResponse, NetError> {
            Err(NetError::Handler("unused".to_owned()))
        }
    }

    struct OwnershipProbe {
        shard_called: Arc<AtomicBool>,
        shard_from_called: Arc<AtomicBool>,
    }

    #[async_trait]
    impl NodeService for OwnershipProbe {
        async fn infer(
            &self,
            _request: crate::InferRequest,
        ) -> Result<crate::InferResponse, NetError> {
            Err(NetError::Handler("unused".to_owned()))
        }

        async fn shard(&self, _request: ShardRequest) -> Result<ShardResponse, NetError> {
            self.shard_called.store(true, Ordering::SeqCst);
            Ok(ShardResponse::Closed)
        }

        async fn shard_from(
            &self,
            _caller: tensornet_core::NodeId,
            _request: ShardRequest,
        ) -> Result<ShardResponse, NetError> {
            self.shard_from_called.store(true, Ordering::SeqCst);
            Ok(ShardResponse::Opened)
        }
    }

    struct StubTransport;

    #[async_trait]
    impl crate::NodeTransport for StubTransport {
        async fn infer(
            &self,
            _node: tensornet_core::NodeId,
            _request: crate::InferRequest,
        ) -> Result<crate::InferResponse, NetError> {
            Err(NetError::Handler("unused".to_owned()))
        }
    }

    struct MappingService;

    #[async_trait]
    impl NodeService for MappingService {
        async fn infer(
            &self,
            _request: crate::InferRequest,
        ) -> Result<crate::InferResponse, NetError> {
            Err(NetError::Handler("unused".to_owned()))
        }

        async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
            match request.request_id().as_str() {
                "req-handler" => Err(NetError::Handler("boom\nsecret".to_owned())),
                "req-transport" => Err(NetError::Transport("oops".to_owned())),
                "req-invalid" => Ok(ShardResponse::Forward(ShardForwardOutput {
                    hidden: None,
                    logits: None,
                    prompt_tokens: None,
                })),
                _ => Ok(ShardResponse::Closed),
            }
        }
    }

    fn open(request_id: RequestId) -> ShardRequest {
        ShardRequest::Open(ShardOpen {
            request_id,
            chunk: 0,
            model: "shard-ref-tiny".to_owned(),
            layer_lo: 0,
            layer_hi: 4,
            context_tokens: 8,
        })
    }

    async fn register_with(
        network: &LocalNetwork,
        seed: u8,
        service: Arc<dyn NodeService>,
    ) -> (Identity, tensornet_core::NodeId) {
        let identity = Identity::from_seed([seed; 32]);
        let node_id = identity.node_id();
        network
            .register(manifest(&identity), service)
            .await
            .expect("register");
        (identity, node_id)
    }

    #[tokio::test]
    async fn local_network_shard_roundtrip_and_error_mapping() {
        let network = LocalNetwork::new();
        let echo_identity = Identity::from_seed([11u8; 32]);
        let (identity, node_id) = register_with(
            &network,
            11,
            Arc::new(ShardEcho {
                identity: echo_identity,
            }),
        )
        .await;
        let opened = network.shard(node_id, open(req_id())).await.expect("open");
        assert_eq!(opened, ShardResponse::Opened);
        let forwarded = network
            .shard(
                node_id,
                ShardRequest::Forward(ShardForward {
                    request_id: req_id(),
                    chunk: 0,
                    input: ShardForwardInput::Tokens { ids: vec![1, 2] },
                }),
            )
            .await
            .expect("forward");
        assert!(matches!(forwarded, ShardResponse::Forward(_)));
        let rolled = network
            .shard(
                node_id,
                ShardRequest::Rollback(ShardRollback {
                    request_id: req_id(),
                    chunk: 0,
                    tokens: 1,
                }),
            )
            .await
            .expect("rollback");
        assert_eq!(rolled, ShardResponse::RolledBack);
        let finalized = network
            .shard(
                node_id,
                ShardRequest::Finalize(ShardFinalize {
                    request_id: req_id(),
                    chunk: 0,
                    accepted_tokens: 2,
                    output_text: Some("hi".to_owned()),
                }),
            )
            .await
            .expect("finalize");
        match finalized {
            ShardResponse::Finalized(receipt) => {
                assert_eq!(receipt.signer, node_id);
                assert_eq!(receipt.body.request_id, req_id());
                assert_eq!(receipt.body.accepted_tokens, 2);
            }
            other => panic!("unexpected {other:?}"),
        }
        let closed = network
            .shard(
                node_id,
                ShardRequest::Close(ShardClose {
                    request_id: req_id(),
                    chunk: 0,
                }),
            )
            .await
            .expect("close");
        assert_eq!(closed, ShardResponse::Closed);
        assert_eq!(identity.node_id(), node_id);

        // LocalNetwork invokes NodeService::shard (trusted local, no caller),
        // never shard_from.
        let probe = Arc::new(OwnershipProbe {
            shard_called: Arc::new(AtomicBool::new(false)),
            shard_from_called: Arc::new(AtomicBool::new(false)),
        });
        let network = LocalNetwork::new();
        let (_, probe_node) = register_with(&network, 15, probe.clone()).await;
        assert_eq!(
            network
                .shard(probe_node, open(req_id()))
                .await
                .expect("probe"),
            ShardResponse::Closed
        );
        assert!(probe.shard_called.load(Ordering::SeqCst));
        assert!(!probe.shard_from_called.load(Ordering::SeqCst));

        // Default service trait methods.
        let (_, default_node) = register_with(&network, 12, Arc::new(DefaultShardService)).await;
        match network.shard(default_node, open(req_id())).await {
            Err(NetError::Remote(remote)) => {
                assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
                assert_eq!(remote.message, "shard RPC is not supported");
                assert_eq!(remote.request_id, Some(req_id()));
            }
            other => panic!("expected remote error, got {other:?}"),
        }
        let echo = ShardEcho {
            identity: Identity::from_seed([16u8; 32]),
        };
        assert_eq!(
            NodeService::shard_from(
                &echo,
                tensornet_core::NodeId::new([7u8; 32]),
                open(req_id())
            )
            .await
            .expect("shard_from default delegates"),
            ShardResponse::Opened
        );
        match crate::NodeTransport::shard(
            &StubTransport,
            tensornet_core::NodeId::new([99u8; 32]),
            open(req_id()),
        )
        .await
        {
            Err(NetError::Transport(message)) => {
                assert_eq!(message, "shard RPC is not supported");
            }
            other => panic!("expected default transport error, got {other:?}"),
        }

        // Handler vs non-handler mapping and invalid service response.
        let network = LocalNetwork::new();
        let (_, mapping_node) = register_with(&network, 13, Arc::new(MappingService)).await;
        let handler_id = RequestId::parse("req-handler").expect("id");
        match network.shard(mapping_node, open(handler_id.clone())).await {
            Err(NetError::Remote(remote)) => {
                assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
                assert_eq!(remote.message, "boom secret");
                assert_eq!(remote.request_id, Some(handler_id));
            }
            other => panic!("expected handler remote error, got {other:?}"),
        }
        let transport_id = RequestId::parse("req-transport").expect("id");
        match network
            .shard(mapping_node, open(transport_id.clone()))
            .await
        {
            Err(NetError::Remote(remote)) => {
                assert_eq!(remote.code, RemoteErrorCode::Internal);
                assert!(remote.message.contains("oops"));
                assert_eq!(remote.request_id, Some(transport_id));
            }
            other => panic!("expected internal remote error, got {other:?}"),
        }
        let invalid_id = RequestId::parse("req-invalid").expect("id");
        assert!(matches!(
            network.shard(mapping_node, open(invalid_id)).await,
            Err(NetError::Wire(WireError::InvalidFrame(_)))
        ));

        // Unknown node and revoked node checks.
        let unknown = tensornet_core::NodeId::new([99u8; 32]);
        assert!(matches!(
            network.shard(unknown, open(req_id())).await,
            Err(NetError::UnknownNode(_))
        ));
        let network = LocalNetwork::new();
        let echo_identity = Identity::from_seed([14u8; 32]);
        let (identity, revoked_node) = register_with(
            &network,
            14,
            Arc::new(ShardEcho {
                identity: echo_identity,
            }),
        )
        .await;
        let now = unix_ms_now().expect("clock");
        let revocation = SignedRevocation::sign(
            &identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms: now,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign revocation");
        network.revoke(revocation).await.expect("revoke");
        match network.shard(revoked_node, open(req_id())).await {
            Err(NetError::Handler(message)) => assert!(message.contains("revoked")),
            other => panic!("expected revoked handler error, got {other:?}"),
        }
    }
}
