//! Framed, versioned wire contract v2 for TensorNet messages.
//!
//! One frame on a byte stream is:
//!
//! ```text
//! [u32 frame_len, big-endian][u16 version = 2, big-endian][postcard(WireBody)]
//! ```
//!
//! `frame_len` counts the version header plus the postcard body and must be in
//! `2..=MAX_FRAME_BYTES`. Readers check the length and version before decoding
//! or allocating the body. Transports are responsible for bounding the time of
//! every `read_frame`/`write_frame` call (for example with `tokio::time::timeout`).

use std::fmt;
use std::io::ErrorKind;

use serde::{Deserialize, Serialize};
use tensornet_core::{RequestId, codec, validate_messages, validate_model_id};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::{InferRequest, InferResponse};

/// Current framed wire protocol version.
pub const WIRE_PROTOCOL_VERSION: u16 = 2;
/// Maximum `frame_len` (version header + postcard body), excluding the 4-byte
/// length prefix.
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
/// Maximum encoded output text length in an inference response.
pub const MAX_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum encoded delta length in one stream chunk.
pub const MAX_CHUNK_BYTES: usize = 64 * 1024;
/// Maximum remote error message length in bytes.
pub const MAX_REMOTE_ERROR_BYTES: usize = 4096;
/// Maximum `max_tokens` accepted in one inference request.
pub const MAX_REQUEST_TOKENS: u32 = 1_048_576;
/// Maximum `context_tokens` accepted in one inference request.
pub const MAX_CONTEXT_TOKENS: u32 = 16_777_216;

const LENGTH_PREFIX_BYTES: usize = 4;
const VERSION_BYTES: usize = 2;

/// Errors from wire frame validation, encoding, decoding, and stream I/O.
#[derive(Debug, Error)]
pub enum WireError {
    #[error("wire I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("empty wire frame")]
    EmptyFrame,
    #[error("wire frame length {len} exceeds maximum {max}")]
    FrameTooLarge { len: usize, max: usize },
    #[error("wire frame length mismatch: header declares {declared} bytes, got {actual}")]
    LengthMismatch { declared: usize, actual: usize },
    #[error("truncated wire frame header")]
    TruncatedHeader,
    #[error("unexpected end of wire frame")]
    UnexpectedEof,
    #[error("unsupported wire protocol version {got} (expected {expected})")]
    UnsupportedVersion { got: u16, expected: u16 },
    #[error("wire encode failed: {0}")]
    Encode(String),
    #[error("wire decode failed: {0}")]
    Decode(String),
    #[error("invalid wire frame: {0}")]
    InvalidFrame(String),
}

/// Machine-readable error category carried in a remote error frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RemoteErrorCode {
    InvalidRequest,
    ModelNotOffered,
    GenerationFailed,
    Overloaded,
    HandlerFailed,
    Internal,
}

impl RemoteErrorCode {
    /// Stable snake_case label for logs and fallback messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::ModelNotOffered => "model_not_offered",
            Self::GenerationFailed => "generation_failed",
            Self::Overloaded => "overloaded",
            Self::HandlerFailed => "handler_failed",
            Self::Internal => "internal_error",
        }
    }
}

impl fmt::Display for RemoteErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error payload sent by a remote node in a `WireBody::Error` frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteError {
    pub request_id: Option<RequestId>,
    pub code: RemoteErrorCode,
    pub message: String,
}

impl fmt::Display for RemoteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

impl RemoteError {
    /// Builds a safe remote error: control characters become spaces, the
    /// message is trimmed, empty messages fall back to the code label, and the
    /// result is truncated on a UTF-8 char boundary to `MAX_REMOTE_ERROR_BYTES`.
    #[must_use]
    pub fn new(
        request_id: Option<RequestId>,
        code: RemoteErrorCode,
        message: impl Into<String>,
    ) -> Self {
        let raw = message.into();
        let sanitized: String = raw
            .chars()
            .map(|ch| if ch.is_control() { ' ' } else { ch })
            .collect();
        let trimmed = sanitized.trim();
        let base = if trimmed.is_empty() {
            code.as_str()
        } else {
            trimmed
        };
        let message = truncate_utf8(base, MAX_REMOTE_ERROR_BYTES)
            .trim_end()
            .to_owned();
        Self {
            request_id,
            code,
            message,
        }
    }

    /// Validates id and message bounds (used for frames that bypassed
    /// [`RemoteError::new`]).
    ///
    /// # Errors
    ///
    /// Returns [`WireError::InvalidFrame`] for an invalid request id, empty or
    /// blank message, oversized message, or control characters.
    pub fn validate(&self) -> Result<(), WireError> {
        if let Some(request_id) = &self.request_id {
            request_id.validate().map_err(|err| {
                WireError::InvalidFrame(format!("remote error request_id: {err}"))
            })?;
        }
        if self.message.trim().is_empty() {
            return Err(WireError::InvalidFrame(
                "remote error message must not be blank".to_owned(),
            ));
        }
        if self.message.len() > MAX_REMOTE_ERROR_BYTES {
            return Err(WireError::InvalidFrame(format!(
                "remote error message exceeds {MAX_REMOTE_ERROR_BYTES} bytes"
            )));
        }
        if self.message.chars().any(char::is_control) {
            return Err(WireError::InvalidFrame(
                "remote error message must not contain control characters".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Incremental text delta emitted before the terminal response of a streamed
/// request. The final frame is always `WireBody::Response` or `WireBody::Error`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamChunk {
    pub request_id: RequestId,
    pub delta: String,
}

/// Versioned frame payload.
///
/// `Response` is boxed because it carries the signed receipt and is much larger
/// than the other variants; boxing keeps frame handling cheap to move.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WireBody {
    Request(InferRequest),
    Response(Box<InferResponse>),
    Error(RemoteError),
    StreamChunk(StreamChunk),
}

/// One versioned wire frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireFrame {
    pub version: u16,
    pub body: WireBody,
}

fn validate_request(request: &InferRequest) -> Result<(), WireError> {
    request
        .request_id
        .validate()
        .map_err(|err| WireError::InvalidFrame(format!("request request_id: {err}")))?;
    validate_model_id(&request.model)
        .map_err(|err| WireError::InvalidFrame(format!("request model: {err}")))?;
    validate_messages(&request.messages)
        .map_err(|err| WireError::InvalidFrame(format!("request messages: {err}")))?;
    if request.max_tokens == 0 || request.max_tokens > MAX_REQUEST_TOKENS {
        return Err(WireError::InvalidFrame(format!(
            "request max_tokens must be 1..={MAX_REQUEST_TOKENS}, got {}",
            request.max_tokens
        )));
    }
    if request.context_tokens == 0 || request.context_tokens > MAX_CONTEXT_TOKENS {
        return Err(WireError::InvalidFrame(format!(
            "request context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {}",
            request.context_tokens
        )));
    }
    Ok(())
}

fn validate_response(response: &InferResponse) -> Result<(), WireError> {
    response
        .request_id
        .validate()
        .map_err(|err| WireError::InvalidFrame(format!("response request_id: {err}")))?;
    response
        .receipt
        .body
        .request_id
        .validate()
        .map_err(|err| WireError::InvalidFrame(format!("receipt request_id: {err}")))?;
    if response.output.len() > MAX_OUTPUT_BYTES {
        return Err(WireError::InvalidFrame(format!(
            "response output exceeds {MAX_OUTPUT_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_chunk(chunk: &StreamChunk) -> Result<(), WireError> {
    chunk
        .request_id
        .validate()
        .map_err(|err| WireError::InvalidFrame(format!("stream chunk request_id: {err}")))?;
    if chunk.delta.len() > MAX_CHUNK_BYTES {
        return Err(WireError::InvalidFrame(format!(
            "stream chunk delta exceeds {MAX_CHUNK_BYTES} bytes"
        )));
    }
    Ok(())
}

impl WireFrame {
    /// Creates a frame at the current wire protocol version.
    #[must_use]
    pub fn new(body: WireBody) -> Self {
        Self {
            version: WIRE_PROTOCOL_VERSION,
            body,
        }
    }

    /// Validates version and body fields.
    ///
    /// # Errors
    ///
    /// Returns [`WireError::UnsupportedVersion`] or [`WireError::InvalidFrame`].
    pub fn validate(&self) -> Result<(), WireError> {
        if self.version != WIRE_PROTOCOL_VERSION {
            return Err(WireError::UnsupportedVersion {
                got: self.version,
                expected: WIRE_PROTOCOL_VERSION,
            });
        }
        match &self.body {
            WireBody::Request(request) => validate_request(request),
            WireBody::Response(response) => validate_response(response),
            WireBody::Error(error) => error.validate(),
            WireBody::StreamChunk(chunk) => validate_chunk(chunk),
        }
    }
}

/// Encodes and validates one complete frame (length prefix + version + body).
///
/// # Errors
///
/// Returns [`WireError::InvalidFrame`] for invalid fields,
/// [`WireError::UnsupportedVersion`], [`WireError::Encode`], or
/// [`WireError::FrameTooLarge`].
pub fn encode_frame(frame: &WireFrame) -> Result<Vec<u8>, WireError> {
    frame.validate()?;
    let body = codec::encode(&frame.body).map_err(|err| WireError::Encode(err.to_string()))?;
    let declared = VERSION_BYTES
        .checked_add(body.len())
        .ok_or(WireError::FrameTooLarge {
            len: usize::MAX,
            max: MAX_FRAME_BYTES,
        })?;
    if declared > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_FRAME_BYTES,
        });
    }
    let mut out = Vec::with_capacity(LENGTH_PREFIX_BYTES + declared);
    out.extend_from_slice(&(declared as u32).to_be_bytes());
    out.extend_from_slice(&frame.version.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decodes and validates one complete frame (length prefix + version + body).
///
/// # Errors
///
/// Returns a [`WireError`] for truncated/oversized/mismatched frames,
/// unsupported versions, decode failures, or invalid fields.
pub fn decode_frame(bytes: &[u8]) -> Result<WireFrame, WireError> {
    if bytes.len() < LENGTH_PREFIX_BYTES {
        return Err(WireError::UnexpectedEof);
    }
    let mut prefix = [0u8; LENGTH_PREFIX_BYTES];
    prefix.copy_from_slice(&bytes[..LENGTH_PREFIX_BYTES]);
    let declared = u32::from_be_bytes(prefix) as usize;
    if declared == 0 {
        return Err(WireError::EmptyFrame);
    }
    if declared > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_FRAME_BYTES,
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
    if version != WIRE_PROTOCOL_VERSION {
        return Err(WireError::UnsupportedVersion {
            got: version,
            expected: WIRE_PROTOCOL_VERSION,
        });
    }
    let body: WireBody = codec::decode(&bytes[LENGTH_PREFIX_BYTES + VERSION_BYTES..])
        .map_err(|err| WireError::Decode(err.to_string()))?;
    let frame = WireFrame { version, body };
    frame.validate()?;
    Ok(frame)
}

/// Writes one complete frame to `writer`.
///
/// # Errors
///
/// Returns frame validation/encoding errors or [`WireError::Io`].
pub async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    frame: &WireFrame,
) -> Result<(), WireError> {
    let bytes = encode_frame(frame)?;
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

/// Reads one complete frame from `reader`.
///
/// Returns `Ok(None)` when the stream ends cleanly before the first byte of a
/// frame. Partial prefixes/bodies return [`WireError::UnexpectedEof`]. The
/// declared length is checked against [`MAX_FRAME_BYTES`] before allocating.
///
/// # Errors
///
/// Returns a [`WireError`] for I/O failures, hostile lengths, unsupported
/// versions, decode failures, or invalid fields.
pub async fn read_frame<R: AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Option<WireFrame>, WireError> {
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
    if declared > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge {
            len: declared,
            max: MAX_FRAME_BYTES,
        });
    }
    if declared < VERSION_BYTES {
        return Err(WireError::TruncatedHeader);
    }
    let mut raw = vec![0u8; LENGTH_PREFIX_BYTES + declared];
    raw[..LENGTH_PREFIX_BYTES].copy_from_slice(&prefix);
    read_exact_wire(reader, &mut raw[LENGTH_PREFIX_BYTES..]).await?;
    decode_frame(&raw).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{ChatMessage, NodeId, RECEIPT_SCHEMA_V1, ReceiptBody};
    use tensornet_crypto::SignedReceipt;

    fn request() -> InferRequest {
        InferRequest {
            request_id: RequestId::parse("req-wire").expect("id"),
            model: "mock-tiny".to_owned(),
            messages: vec![ChatMessage::new("user", "hi")],
            max_tokens: 8,
            context_tokens: 4,
        }
    }

    fn response() -> InferResponse {
        let request_id = RequestId::parse("req-wire").expect("id");
        InferResponse {
            request_id: request_id.clone(),
            output: "hello".to_owned(),
            prompt_tokens: 4,
            completion_tokens: 1,
            receipt: SignedReceipt {
                body: ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id,
                    chunk: 0,
                    layer_lo: 0,
                    layer_hi: 4,
                    model_digest: [1u8; 32],
                    engine_digest: [2u8; 32],
                    input_digest: [3u8; 32],
                    output_digest: [4u8; 32],
                    accepted_tokens: 1,
                    nonce: [5u8; 16],
                    issued_unix_ms: 10,
                },
                signer: NodeId::new([6u8; 32]),
                signature: vec![7u8; 64],
            },
        }
    }

    fn chunk() -> StreamChunk {
        StreamChunk {
            request_id: RequestId::parse("req-wire").expect("id"),
            delta: " hel".to_owned(),
        }
    }

    fn error() -> RemoteError {
        RemoteError::new(
            Some(RequestId::parse("req-wire").expect("id")),
            RemoteErrorCode::HandlerFailed,
            "synthetic failure",
        )
    }

    fn raw_frame(body: &WireBody) -> Vec<u8> {
        let bytes = codec::encode(body).expect("encode raw body");
        let declared = VERSION_BYTES + bytes.len();
        let mut raw = Vec::with_capacity(LENGTH_PREFIX_BYTES + declared);
        raw.extend_from_slice(&(declared as u32).to_be_bytes());
        raw.extend_from_slice(&WIRE_PROTOCOL_VERSION.to_be_bytes());
        raw.extend_from_slice(&bytes);
        raw
    }

    #[test]
    fn request_roundtrips_deterministically() {
        let frame = WireFrame::new(WireBody::Request(request()));
        let first = encode_frame(&frame).expect("encode");
        let second = encode_frame(&frame).expect("encode");
        assert_eq!(first, second);
        let declared = u32::from_be_bytes(first[..4].try_into().expect("prefix")) as usize;
        assert_eq!(declared, first.len() - 4);
        assert_eq!(
            u16::from_be_bytes([first[4], first[5]]),
            WIRE_PROTOCOL_VERSION
        );
        let decoded = decode_frame(&first).expect("decode");
        assert_eq!(decoded, frame);
        assert_eq!(decoded.body, WireBody::Request(request()));
    }

    #[test]
    fn all_body_kinds_roundtrip() {
        for body in [
            WireBody::Request(request()),
            WireBody::Response(Box::new(response())),
            WireBody::Error(error()),
            WireBody::StreamChunk(chunk()),
        ] {
            let frame = WireFrame::new(body);
            let bytes = encode_frame(&frame).expect("encode");
            assert_eq!(decode_frame(&bytes).expect("decode"), frame);
        }
    }

    #[test]
    fn rejects_version_length_and_truncation_errors() {
        let frame = WireFrame::new(WireBody::Request(request()));
        let valid = encode_frame(&frame).expect("encode");

        let mut bad_version = valid.clone();
        bad_version[4..6].copy_from_slice(&1u16.to_be_bytes());
        assert!(matches!(
            decode_frame(&bad_version),
            Err(WireError::UnsupportedVersion {
                got: 1,
                expected: 2
            })
        ));
        let bad_version_frame = WireFrame {
            version: 1,
            body: WireBody::Request(request()),
        };
        assert!(matches!(
            encode_frame(&bad_version_frame),
            Err(WireError::UnsupportedVersion {
                got: 1,
                expected: 2
            })
        ));

        assert!(matches!(decode_frame(&[]), Err(WireError::UnexpectedEof)));
        assert!(matches!(
            decode_frame(&[0, 0, 0]),
            Err(WireError::UnexpectedEof)
        ));
        assert!(matches!(
            decode_frame(&[0, 0, 0, 0]),
            Err(WireError::EmptyFrame)
        ));
        assert!(matches!(
            decode_frame(&[0xff, 0xff, 0xff, 0xff]),
            Err(WireError::FrameTooLarge { .. })
        ));

        let mut trailing = valid.clone();
        trailing.push(0);
        let declared = valid.len() - 4;
        assert!(matches!(
            decode_frame(&trailing),
            Err(WireError::LengthMismatch {
                declared: d,
                actual: a
            }) if d == declared && a == declared + 1
        ));

        let truncated = &valid[..valid.len() - 1];
        assert!(matches!(
            decode_frame(truncated),
            Err(WireError::LengthMismatch { .. })
        ));

        assert!(matches!(
            decode_frame(&[0, 0, 0, 1, 0]),
            Err(WireError::TruncatedHeader)
        ));
        assert!(matches!(
            decode_frame(&[0, 0, 0, 2, 0, 2]),
            Err(WireError::Decode(_))
        ));
    }

    #[test]
    fn request_field_bounds_are_enforced_on_encode_and_decode() {
        let mut bad_requests: Vec<(&str, InferRequest)> = Vec::new();
        let mut base = request();
        base.model = "bad id".to_owned();
        bad_requests.push(("bad model id", base));
        let mut base = request();
        base.messages.clear();
        bad_requests.push(("no messages", base));
        let mut base = request();
        base.messages = (0..65)
            .map(|index| ChatMessage::new("user", format!("m{index}")))
            .collect();
        bad_requests.push(("too many messages", base));
        let mut base = request();
        base.messages = vec![ChatMessage::new(
            "user",
            "a".repeat(tensornet_core::MAX_MESSAGE_CONTENT_BYTES + 1),
        )];
        bad_requests.push(("oversized content", base));
        let mut base = request();
        base.max_tokens = 0;
        bad_requests.push(("zero max_tokens", base));
        let mut base = request();
        base.max_tokens = MAX_REQUEST_TOKENS + 1;
        bad_requests.push(("huge max_tokens", base));
        let mut base = request();
        base.context_tokens = 0;
        bad_requests.push(("zero context_tokens", base));
        let mut base = request();
        base.context_tokens = MAX_CONTEXT_TOKENS + 1;
        bad_requests.push(("huge context_tokens", base));

        for (name, bad) in bad_requests {
            let frame = WireFrame::new(WireBody::Request(bad.clone()));
            assert!(
                matches!(encode_frame(&frame), Err(WireError::InvalidFrame(_))),
                "{name}: encode must reject"
            );
            let raw = raw_frame(&WireBody::Request(bad));
            assert!(
                matches!(decode_frame(&raw), Err(WireError::InvalidFrame(_))),
                "{name}: decode must reject"
            );
        }
    }

    #[test]
    fn response_error_and_chunk_bounds_are_enforced() {
        let mut huge_output = response();
        huge_output.output = "x".repeat(MAX_OUTPUT_BYTES + 1);
        assert!(matches!(
            encode_frame(&WireFrame::new(WireBody::Response(Box::new(huge_output)))),
            Err(WireError::InvalidFrame(_))
        ));

        let mut huge_chunk = chunk();
        huge_chunk.delta = "x".repeat(MAX_CHUNK_BYTES + 1);
        assert!(matches!(
            encode_frame(&WireFrame::new(WireBody::StreamChunk(huge_chunk))),
            Err(WireError::InvalidFrame(_))
        ));

        let illustrative = "é".repeat(MAX_REMOTE_ERROR_BYTES);
        let truncated = RemoteError::new(None, RemoteErrorCode::Internal, illustrative);
        assert!(truncated.message.len() <= MAX_REMOTE_ERROR_BYTES);
        assert!(truncated.message.len() >= MAX_REMOTE_ERROR_BYTES - 1);
        truncated.validate().expect("sanitized error validates");

        let sanitized = RemoteError::new(None, RemoteErrorCode::Internal, "bad\nline\u{1b}[31m");
        assert_eq!(sanitized.message, "bad line [31m");
        let fallback = RemoteError::new(None, RemoteErrorCode::Internal, " \n\t ");
        assert_eq!(fallback.message, RemoteErrorCode::Internal.as_str());

        let direct = RemoteError {
            request_id: None,
            code: RemoteErrorCode::Internal,
            message: "bad\nline".to_owned(),
        };
        assert!(matches!(
            encode_frame(&WireFrame::new(WireBody::Error(direct.clone()))),
            Err(WireError::InvalidFrame(_))
        ));
        let raw = raw_frame(&WireBody::Error(direct));
        assert!(matches!(
            decode_frame(&raw),
            Err(WireError::InvalidFrame(_))
        ));

        for invalid in ["", "   ", &"x".repeat(MAX_REMOTE_ERROR_BYTES + 1)] {
            let error = RemoteError {
                request_id: None,
                code: RemoteErrorCode::Internal,
                message: invalid.to_owned(),
            };
            assert!(error.validate().is_err());
        }
    }

    #[test]
    fn decode_rejects_invalid_embedded_request_id() {
        // Hand-crafted Request frame with an empty request_id ("") to prove
        // the wire decode fails through RequestId's validating Deserialize
        // even though RequestId::validate would also reject it.
        let body: Vec<u8> = vec![
            0, // WireBody::Request tag
            0, // request_id length 0 (invalid)
            1, b'm', // model "m"
            1,    // messages length 1
            1, b'u', // role "u"
            2, b'h', b'i', // content "hi"
            8,    // max_tokens 8
            4,    // context_tokens 4
        ];
        let declared = VERSION_BYTES + body.len();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(declared as u32).to_be_bytes());
        raw.extend_from_slice(&WIRE_PROTOCOL_VERSION.to_be_bytes());
        raw.extend_from_slice(&body);
        assert!(matches!(decode_frame(&raw), Err(WireError::Decode(_))));
    }

    #[tokio::test]
    async fn async_stream_roundtrips_multiple_frames_and_clean_eof() {
        let (mut writer, mut reader) = tokio::io::duplex(4096);
        let frames = vec![
            WireFrame::new(WireBody::Request(request())),
            WireFrame::new(WireBody::Response(Box::new(response()))),
            WireFrame::new(WireBody::StreamChunk(chunk())),
            WireFrame::new(WireBody::Error(error())),
        ];
        let expected = frames.clone();
        let sender = tokio::spawn(async move {
            for frame in &frames {
                write_frame(&mut writer, frame).await.expect("write");
            }
            // dropping writer closes the stream cleanly
        });
        for expected_frame in &expected {
            let read = read_frame(&mut reader)
                .await
                .expect("read")
                .expect("frame present");
            assert_eq!(&read, expected_frame);
        }
        assert!(read_frame(&mut reader).await.expect("clean eof").is_none());
        sender.await.expect("sender task");
    }

    #[tokio::test]
    async fn async_stream_rejects_hostile_lengths_and_partial_frames() {
        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer
            .write_all(&[0xff, 0xff, 0xff, 0xff])
            .await
            .expect("write prefix");
        drop(writer);
        assert!(matches!(
            read_frame(&mut reader).await,
            Err(WireError::FrameTooLarge { .. })
        ));

        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer
            .write_all(&[0, 0, 0, 0])
            .await
            .expect("write empty prefix");
        drop(writer);
        assert!(matches!(
            read_frame(&mut reader).await,
            Err(WireError::EmptyFrame)
        ));

        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer.write_all(&[0, 0, 0, 10, 0, 2]).await.expect("write");
        drop(writer);
        assert!(matches!(
            read_frame(&mut reader).await,
            Err(WireError::UnexpectedEof)
        ));

        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer.write_all(&[0, 0]).await.expect("write partial");
        drop(writer);
        assert!(matches!(
            read_frame(&mut reader).await,
            Err(WireError::UnexpectedEof)
        ));

        let (writer, mut reader) = tokio::io::duplex(64);
        drop(writer);
        assert!(read_frame(&mut reader).await.expect("eof").is_none());
    }
}
