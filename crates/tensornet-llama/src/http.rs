//! Minimal HTTP/1.1 client over a Unix domain socket.
//!
//! Only used to talk to our own llama-server child process. Requests set
//! `Connection: close`. Non-streaming responses are read to EOF (bounded),
//! then parsed; streaming responses expose an incremental body reader that
//! decodes chunked, `Content-Length`, or close-delimited transfer framing and
//! yields UTF-8 lines with bounded memory.

use std::path::PathBuf;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

use crate::LlamaError;

/// Upper bound for any HTTP response body (16 MiB).
pub(crate) const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;
/// Upper bound for one chunk-size line (including optional extensions).
const MAX_CHUNK_SIZE_LINE_BYTES: usize = 1024;
const READ_BUFFER_BYTES: usize = 8 * 1024;

#[derive(Debug)]
pub(crate) struct HttpResponse {
    pub(crate) status: u16,
    pub(crate) body: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct ResponseHead {
    status: u16,
    chunked: bool,
    content_length: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct UnixHttpClient {
    socket_path: PathBuf,
}

fn validate_path(path: &str) -> Result<(), LlamaError> {
    if !path.starts_with('/') || path.contains('\r') || path.contains('\n') {
        return Err(LlamaError::Http(format!("invalid request path: {path:?}")));
    }
    Ok(())
}

fn build_request(method: &str, path: &str, body: Option<&str>) -> Result<String, LlamaError> {
    validate_path(path)?;
    Ok(match body {
        Some(body) => format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
        None => {
            format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        }
    })
}

impl UnixHttpClient {
    pub(crate) fn new(socket_path: PathBuf) -> Self {
        Self { socket_path }
    }

    pub(crate) async fn get(
        &self,
        path: &str,
        timeout: Duration,
    ) -> Result<HttpResponse, LlamaError> {
        self.request("GET", path, None, timeout).await
    }

    pub(crate) async fn post_json(
        &self,
        path: &str,
        body: &str,
        timeout: Duration,
    ) -> Result<HttpResponse, LlamaError> {
        self.request("POST", path, Some(body), timeout).await
    }

    /// Sends a JSON POST and parses only the response status line and headers
    /// within `timeout`, returning an incremental body reader.
    pub(crate) async fn open_json_stream(
        &self,
        path: &str,
        body: &str,
        timeout: Duration,
    ) -> Result<StreamingHttpResponse, LlamaError> {
        let request = build_request("POST", path, Some(body))?;
        let socket = self.socket_path.clone();
        let method = "POST";
        let work = async move {
            let mut stream = tokio::net::UnixStream::connect(&socket)
                .await
                .map_err(|err| LlamaError::Http(format!("connect {}: {err}", socket.display())))?;
            stream
                .write_all(request.as_bytes())
                .await
                .map_err(|err| LlamaError::Http(format!("write failed: {err}")))?;
            stream
                .flush()
                .await
                .map_err(|err| LlamaError::Http(format!("flush failed: {err}")))?;

            let mut head = Vec::with_capacity(READ_BUFFER_BYTES);
            let mut buf = [0u8; READ_BUFFER_BYTES];
            loop {
                if let Some(end) = find_subslice(&head, b"\r\n\r\n") {
                    if end > MAX_HEADER_BYTES {
                        return Err(LlamaError::Http(format!(
                            "response headers exceed {MAX_HEADER_BYTES} bytes"
                        )));
                    }
                    let parsed = parse_response_head(&head[..end])?;
                    let leftover = head[end + 4..].to_vec();
                    let reader: Box<dyn AsyncRead + Unpin + Send> = Box::new(stream);
                    let body = StreamingBody::new(reader, parsed, leftover)?;
                    return Ok(StreamingHttpResponse {
                        status: parsed.status,
                        body,
                    });
                }
                if head.len() > MAX_HEADER_BYTES + 4 {
                    return Err(LlamaError::Http(format!(
                        "response headers exceed {MAX_HEADER_BYTES} bytes"
                    )));
                }
                let read = stream
                    .read(&mut buf)
                    .await
                    .map_err(|err| LlamaError::Http(format!("read failed: {err}")))?;
                if read == 0 {
                    return Err(LlamaError::Http(
                        "malformed HTTP response: missing header terminator".to_owned(),
                    ));
                }
                head.extend_from_slice(&buf[..read]);
            }
        };
        tokio::time::timeout(timeout, work).await.map_err(|_| {
            LlamaError::Timeout(format!("HTTP {method} {path} stream open timed out"))
        })?
    }

    async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<HttpResponse, LlamaError> {
        let request = build_request(method, path, body)?;
        let socket = self.socket_path.clone();
        let work = async move {
            let mut stream = tokio::net::UnixStream::connect(&socket)
                .await
                .map_err(|err| LlamaError::Http(format!("connect {}: {err}", socket.display())))?;
            stream
                .write_all(request.as_bytes())
                .await
                .map_err(|err| LlamaError::Http(format!("write failed: {err}")))?;
            stream
                .flush()
                .await
                .map_err(|err| LlamaError::Http(format!("flush failed: {err}")))?;
            let mut raw = Vec::new();
            let mut limited = (&mut stream).take((MAX_RESPONSE_BYTES + 1) as u64);
            limited
                .read_to_end(&mut raw)
                .await
                .map_err(|err| LlamaError::Http(format!("read failed: {err}")))?;
            if raw.len() > MAX_RESPONSE_BYTES {
                return Err(LlamaError::Http(format!(
                    "response exceeds {MAX_RESPONSE_BYTES} bytes"
                )));
            }
            parse_response(&raw)
        };
        tokio::time::timeout(timeout, work)
            .await
            .map_err(|_| LlamaError::Timeout(format!("HTTP {method} {path} timed out")))?
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_response_head(header_text: &[u8]) -> Result<ResponseHead, LlamaError> {
    let header_text = std::str::from_utf8(header_text)
        .map_err(|_| LlamaError::Http("response headers are not UTF-8".to_owned()))?;
    let mut lines = header_text.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| LlamaError::Http("missing status line".to_owned()))?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err(LlamaError::Http(format!(
            "unsupported HTTP version in status line: {status_line:?}"
        )));
    }
    let status: u16 = parts
        .next()
        .ok_or_else(|| LlamaError::Http("missing status code".to_owned()))?
        .parse()
        .map_err(|_| LlamaError::Http(format!("invalid status line: {status_line:?}")))?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            return Err(LlamaError::Http(format!("malformed header line: {line:?}")));
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                content_length =
                    Some(value.parse().map_err(|_| {
                        LlamaError::Http(format!("invalid content-length: {value:?}"))
                    })?);
            }
            "transfer-encoding" => {
                chunked = value
                    .to_ascii_lowercase()
                    .split(',')
                    .any(|part| part.trim() == "chunked");
            }
            _ => {}
        }
    }
    Ok(ResponseHead {
        status,
        chunked,
        content_length,
    })
}

pub(crate) fn parse_response(raw: &[u8]) -> Result<HttpResponse, LlamaError> {
    let header_end = find_subslice(raw, b"\r\n\r\n").ok_or_else(|| {
        LlamaError::Http("malformed HTTP response: missing header terminator".to_owned())
    })?;
    if header_end > MAX_HEADER_BYTES {
        return Err(LlamaError::Http(format!(
            "response headers exceed {MAX_HEADER_BYTES} bytes"
        )));
    }
    let head = parse_response_head(&raw[..header_end])?;
    let body_bytes = &raw[header_end + 4..];
    let body = if head.chunked {
        decode_chunked(body_bytes)?
    } else if let Some(len) = head.content_length {
        if body_bytes.len() < len {
            return Err(LlamaError::Http(format!(
                "content-length {len} exceeds body of {} bytes",
                body_bytes.len()
            )));
        }
        body_bytes[..len].to_vec()
    } else {
        body_bytes.to_vec()
    };
    Ok(HttpResponse {
        status: head.status,
        body,
    })
}

fn parse_chunk_size_line(line: &[u8]) -> Result<usize, LlamaError> {
    let size_line = std::str::from_utf8(line)
        .map_err(|_| LlamaError::Http("chunk size line is not ASCII".to_owned()))?;
    let size_hex = size_line.split(';').next().unwrap_or("").trim();
    if size_hex.is_empty() {
        return Err(LlamaError::Http("empty chunk size".to_owned()));
    }
    usize::from_str_radix(size_hex, 16)
        .map_err(|_| LlamaError::Http(format!("invalid chunk size: {size_hex:?}")))
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, LlamaError> {
    let mut out = Vec::new();
    loop {
        let line_end = find_subslice(data, b"\r\n")
            .ok_or_else(|| LlamaError::Http("truncated chunk size line".to_owned()))?;
        let size = parse_chunk_size_line(&data[..line_end])?;
        data = &data[line_end + 2..];
        if size == 0 {
            // Optional trailers terminated by an empty line.
            if find_subslice(data, b"\r\n").is_none() {
                return Err(LlamaError::Http("missing chunked terminator".to_owned()));
            }
            break;
        }
        let needed = size
            .checked_add(2)
            .ok_or_else(|| LlamaError::Http("chunk size overflow".to_owned()))?;
        if data.len() < needed {
            return Err(LlamaError::Http("truncated chunk data".to_owned()));
        }
        out.extend_from_slice(&data[..size]);
        if &data[size..needed] != b"\r\n" {
            return Err(LlamaError::Http("missing CRLF after chunk data".to_owned()));
        }
        data = &data[needed..];
        if out.len() > MAX_RESPONSE_BYTES {
            return Err(LlamaError::Http(format!(
                "decoded response exceeds {MAX_RESPONSE_BYTES} bytes"
            )));
        }
    }
    Ok(out)
}

/// A byte buffer with a consumed prefix; compaction keeps memory bounded.
struct PendingBuffer {
    data: Vec<u8>,
    pos: usize,
}

impl PendingBuffer {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
        }
    }

    fn available(&self) -> &[u8] {
        &self.data[self.pos..]
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn compact(&mut self) {
        if self.pos > 0 {
            self.data.drain(..self.pos);
            self.pos = 0;
        }
    }

    fn consume(&mut self, count: usize) {
        self.pos += count;
        if self.pos >= self.data.len() {
            self.data.clear();
            self.pos = 0;
        } else if self.pos >= 64 * 1024 {
            self.compact();
        }
    }

    fn extend(&mut self, bytes: &[u8]) {
        if self.pos > 0 && self.pos == self.data.len() {
            self.data.clear();
            self.pos = 0;
        }
        self.data.extend_from_slice(bytes);
    }

    /// Extracts one line terminated by `\n` (stripping a preceding `\r`).
    /// Returns `Ok(None)` when no complete line is buffered yet.
    fn take_line(&mut self, max: usize) -> Result<Option<Vec<u8>>, LlamaError> {
        let available = self.available();
        let Some(index) = available.iter().position(|&byte| byte == b'\n') else {
            if available.len() > max {
                return Err(LlamaError::Http(format!("stream line exceeds {max} bytes")));
            }
            return Ok(None);
        };
        if index > max {
            return Err(LlamaError::Http(format!("stream line exceeds {max} bytes")));
        }
        let mut line = available[..index].to_vec();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        self.consume(index + 1);
        Ok(Some(line))
    }

    /// Extracts all buffered bytes (used for a final unterminated line).
    fn take_remaining(&mut self, max: usize) -> Result<Vec<u8>, LlamaError> {
        if self.available().len() > max {
            return Err(LlamaError::Http(format!("stream line exceeds {max} bytes")));
        }
        let mut bytes = self.available().to_vec();
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
        self.data.clear();
        self.pos = 0;
        Ok(bytes)
    }

    fn take_all(&mut self) -> Vec<u8> {
        if self.pos == 0 {
            std::mem::take(&mut self.data)
        } else {
            let bytes = self.available().to_vec();
            self.data.clear();
            self.pos = 0;
            bytes
        }
    }
}

#[derive(Clone, Copy)]
enum ChunkState {
    Size,
    Trailers,
    Done,
}

#[derive(Clone, Copy)]
enum BodyMode {
    Chunked(ChunkState),
    ContentLength { remaining: usize },
    CloseDelimited,
}

pub(crate) struct StreamingHttpResponse {
    pub(crate) status: u16,
    pub(crate) body: StreamingBody,
}

/// Incremental decoder for one HTTP response body.
pub(crate) struct StreamingBody {
    reader: Box<dyn AsyncRead + Unpin + Send>,
    raw: PendingBuffer,
    decoded: PendingBuffer,
    eof: bool,
    total_decoded: usize,
    mode: BodyMode,
}

impl StreamingBody {
    fn new(
        reader: Box<dyn AsyncRead + Unpin + Send>,
        head: ResponseHead,
        leftover: Vec<u8>,
    ) -> Result<Self, LlamaError> {
        let mode = if head.chunked {
            BodyMode::Chunked(ChunkState::Size)
        } else if let Some(len) = head.content_length {
            if len > MAX_RESPONSE_BYTES {
                return Err(LlamaError::Http(format!(
                    "response exceeds {MAX_RESPONSE_BYTES} bytes"
                )));
            }
            BodyMode::ContentLength { remaining: len }
        } else {
            BodyMode::CloseDelimited
        };
        Ok(Self {
            reader,
            raw: PendingBuffer {
                data: leftover,
                pos: 0,
            },
            decoded: PendingBuffer::new(),
            eof: false,
            total_decoded: 0,
            mode,
        })
    }

    async fn fill_raw(&mut self) -> Result<usize, LlamaError> {
        if self.eof {
            return Ok(0);
        }
        self.raw.compact();
        let mut buf = [0u8; READ_BUFFER_BYTES];
        let read = self
            .reader
            .read(&mut buf)
            .await
            .map_err(|err| LlamaError::Http(format!("stream read failed: {err}")))?;
        if read == 0 {
            self.eof = true;
        } else {
            self.raw.extend(&buf[..read]);
        }
        Ok(read)
    }

    async fn read_raw_line(&mut self, max: usize) -> Result<Option<Vec<u8>>, LlamaError> {
        loop {
            if let Some(line) = self.raw.take_line(max)? {
                return Ok(Some(line));
            }
            if self.eof {
                if self.raw.is_empty() {
                    return Ok(None);
                }
                return self.raw.take_remaining(max).map(Some);
            }
            self.fill_raw().await?;
        }
    }

    async fn read_raw_exact<const N: usize>(
        &mut self,
        out: &mut [u8; N],
    ) -> Result<(), LlamaError> {
        let mut filled = 0;
        while filled < N {
            if self.raw.is_empty() {
                if self.eof {
                    return Err(LlamaError::Http(
                        "unexpected end of HTTP stream body".to_owned(),
                    ));
                }
                self.fill_raw().await?;
                continue;
            }
            let take = (N - filled).min(self.raw.available().len());
            out[filled..filled + take].copy_from_slice(&self.raw.available()[..take]);
            self.raw.consume(take);
            filled += take;
        }
        Ok(())
    }

    async fn append_raw_exact(
        &mut self,
        count: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), LlamaError> {
        let mut remaining = count;
        while remaining > 0 {
            if self.raw.is_empty() {
                if self.eof {
                    return Err(LlamaError::Http(
                        "unexpected end of HTTP stream body".to_owned(),
                    ));
                }
                self.fill_raw().await?;
                continue;
            }
            let take = remaining.min(self.raw.available().len());
            out.extend_from_slice(&self.raw.available()[..take]);
            self.raw.consume(take);
            remaining -= take;
        }
        Ok(())
    }

    /// Produces more decoded bytes into `self.decoded`. Returns `true` when
    /// bytes were appended, `false` at a clean end of body.
    async fn produce(&mut self) -> Result<bool, LlamaError> {
        loop {
            match self.mode {
                BodyMode::Chunked(ChunkState::Done) => return Ok(false),
                BodyMode::Chunked(ChunkState::Trailers) => loop {
                    let line = self
                        .read_raw_line(MAX_CHUNK_SIZE_LINE_BYTES)
                        .await?
                        .ok_or_else(|| LlamaError::Http("missing chunked terminator".to_owned()))?;
                    if line.is_empty() {
                        self.mode = BodyMode::Chunked(ChunkState::Done);
                        break;
                    }
                },
                BodyMode::Chunked(ChunkState::Size) => {
                    let line = self
                        .read_raw_line(MAX_CHUNK_SIZE_LINE_BYTES)
                        .await?
                        .ok_or_else(|| LlamaError::Http("truncated chunk size line".to_owned()))?;
                    let size = parse_chunk_size_line(&line)?;
                    if size == 0 {
                        self.mode = BodyMode::Chunked(ChunkState::Trailers);
                        continue;
                    }
                    let total = self.total_decoded.checked_add(size).ok_or_else(|| {
                        LlamaError::Http("decoded response size overflow".to_owned())
                    })?;
                    if total > MAX_RESPONSE_BYTES {
                        return Err(LlamaError::Http(format!(
                            "decoded response exceeds {MAX_RESPONSE_BYTES} bytes"
                        )));
                    }
                    let mut data = Vec::with_capacity(size.min(64 * 1024));
                    self.append_raw_exact(size, &mut data).await?;
                    let mut crlf = [0u8; 2];
                    self.read_raw_exact(&mut crlf).await?;
                    if &crlf != b"\r\n" {
                        return Err(LlamaError::Http("missing CRLF after chunk data".to_owned()));
                    }
                    self.total_decoded = total;
                    self.decoded.extend(&data);
                    if !data.is_empty() {
                        return Ok(true);
                    }
                }
                BodyMode::ContentLength { remaining } => {
                    if remaining == 0 {
                        return Ok(false);
                    }
                    if self.raw.is_empty() {
                        let read = self.fill_raw().await?;
                        if read == 0 {
                            return Err(LlamaError::Http(format!(
                                "truncated content-length body ({remaining} bytes missing)"
                            )));
                        }
                    }
                    let take = remaining.min(self.raw.available().len());
                    let bytes = self.raw.available()[..take].to_vec();
                    self.raw.consume(take);
                    self.mode = BodyMode::ContentLength {
                        remaining: remaining - take,
                    };
                    self.total_decoded += take;
                    self.decoded.extend(&bytes);
                    return Ok(true);
                }
                BodyMode::CloseDelimited => {
                    if self.raw.is_empty() {
                        let read = self.fill_raw().await?;
                        if read == 0 {
                            return Ok(false);
                        }
                    }
                    let bytes = self.raw.available().to_vec();
                    let length = bytes.len();
                    self.raw.consume(length);
                    let total = self.total_decoded.checked_add(length).ok_or_else(|| {
                        LlamaError::Http("decoded response size overflow".to_owned())
                    })?;
                    if total > MAX_RESPONSE_BYTES {
                        return Err(LlamaError::Http(format!(
                            "decoded response exceeds {MAX_RESPONSE_BYTES} bytes"
                        )));
                    }
                    self.total_decoded = total;
                    self.decoded.extend(&bytes);
                    return Ok(true);
                }
            }
        }
    }

    /// Returns the next UTF-8 line (terminated by `\n` or `\r\n`, terminator
    /// stripped), or `Ok(None)` at clean end of body. A line longer than
    /// `max` bytes is an error. An unterminated final line at EOF is returned.
    pub(crate) async fn next_line(&mut self, max: usize) -> Result<Option<String>, LlamaError> {
        loop {
            if let Some(line) = self.decoded.take_line(max)? {
                return String::from_utf8(line)
                    .map(Some)
                    .map_err(|_| LlamaError::Http("stream line is not valid UTF-8".to_owned()));
            }
            if !self.produce().await? {
                if self.decoded.is_empty() {
                    return Ok(None);
                }
                let line = self.decoded.take_remaining(max)?;
                return String::from_utf8(line)
                    .map(Some)
                    .map_err(|_| LlamaError::Http("stream line is not valid UTF-8".to_owned()));
            }
        }
    }

    /// Consumes the remainder of the body (bounded by the response cap) into
    /// a byte vector. Used for error responses.
    pub(crate) async fn collect_remaining(mut self) -> Result<Vec<u8>, LlamaError> {
        let mut out = Vec::new();
        loop {
            out.extend_from_slice(&self.decoded.take_all());
            if !self.produce().await? {
                out.extend_from_slice(&self.decoded.take_all());
                return Ok(out);
            }
        }
    }
}

/// Builds a [`StreamingBody`] over a complete in-memory HTTP response for
/// engine-level streaming tests.
#[cfg(test)]
pub(crate) fn test_body_from_raw_response(raw: &[u8]) -> StreamingBody {
    let end = find_subslice(raw, b"\r\n\r\n").expect("test response header terminator");
    let head = parse_response_head(&raw[..end]).expect("test response head");
    let leftover = raw[end + 4..].to_vec();
    let reader: Box<dyn AsyncRead + Unpin + Send> =
        Box::new(std::io::Cursor::new(Vec::<u8>::new()));
    StreamingBody::new(reader, head, leftover).expect("test streaming body")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use tokio::io::ReadBuf;

    struct RepeatReader {
        remaining: usize,
        byte: u8,
    }

    impl AsyncRead for RepeatReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            let count = self.remaining.min(buf.remaining()).min(8192);
            if count == 0 {
                return Poll::Ready(Ok(()));
            }
            let bytes = vec![self.byte; count];
            buf.put_slice(&bytes);
            self.remaining -= count;
            Poll::Ready(Ok(()))
        }
    }

    struct StepReader {
        data: Vec<u8>,
        pos: usize,
        step: usize,
    }

    impl AsyncRead for StepReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<std::io::Result<()>> {
            let remaining = &self.data[self.pos..];
            if remaining.is_empty() || buf.remaining() == 0 {
                return Poll::Ready(Ok(()));
            }
            let count = remaining.len().min(self.step).min(buf.remaining());
            buf.put_slice(&remaining[..count]);
            self.pos += count;
            Poll::Ready(Ok(()))
        }
    }

    fn body_from_parts(head_raw: &[u8], body: Vec<u8>, step: usize) -> StreamingBody {
        let head_raw = head_raw.strip_suffix(b"\r\n").unwrap_or(head_raw);
        let parsed = parse_response_head(head_raw).expect("head");
        let reader = Box::new(StepReader {
            data: body,
            pos: 0,
            step,
        });
        StreamingBody::new(reader, parsed, Vec::new()).expect("body")
    }

    async fn collect_lines(mut body: StreamingBody, max: usize) -> Result<Vec<String>, LlamaError> {
        let mut lines = Vec::new();
        while let Some(line) = body.next_line(max).await? {
            lines.push(line);
        }
        Ok(lines)
    }

    #[test]
    fn parses_content_length_response() {
        let raw = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}";
        let response = parse_response(raw).expect("parse");
        assert_eq!(response.status, 200);
        assert_eq!(response.body, br#"{"status":"ok"}"#);
    }

    #[test]
    fn parses_chunked_response() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let response = parse_response(raw).expect("parse");
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"hello world");
    }

    #[test]
    fn rejects_malformed_responses() {
        assert!(parse_response(b"").is_err());
        assert!(parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nabc").is_err());
        assert!(
            parse_response(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello")
                .is_err()
        );
        assert!(parse_response(b"HTTP/1.1 nope\r\n\r\n").is_err());
        assert!(parse_response(b"HTTP/1.1 200 OK\r\nbroken-header\r\n\r\n").is_err());
        assert!(decode_chunked(b"zz\r\n").is_err());
        assert!(decode_chunked(b"2\r\nabcd\r\n0\r\n\r\n").is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_client_roundtrip() {
        use tokio::net::UnixListener;

        // Keep the socket path short: macOS SUN_LEN is 104 bytes and the
        // default TMPDIR (/var/folders/...) is too long for temp test dirs.
        let dir = std::path::PathBuf::from("/tmp")
            .join(format!("tn-http-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let socket = dir.join("test.sock");
        let listener = UnixListener::bind(&socket).expect("bind");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let read = stream.read(&mut buf).await.expect("read");
            let request = String::from_utf8_lossy(&buf[..read]).to_string();
            assert!(request.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"));
            assert!(request.to_ascii_lowercase().contains("content-length"));
            let body = "{\"ok\":true}";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
        });

        let client = UnixHttpClient::new(socket);
        let response = client
            .post_json("/v1/chat/completions", "{\"x\":1}", Duration::from_secs(5))
            .await
            .expect("response");
        assert_eq!(response.status, 200);
        assert_eq!(response.body, br#"{"ok":true}"#);
        server.await.expect("server task");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn chunked_body(chunks: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in chunks {
            out.extend_from_slice(format!("{:x};ext=1\r\n", chunk.len()).as_bytes());
            out.extend_from_slice(chunk);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(b"0\r\nX-Trailer: yes\r\n\r\n");
        out
    }

    #[tokio::test]
    async fn streaming_chunked_body_splits_lines_across_reads() {
        let head =
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n";
        let body = chunked_body(&[b"data: {\"a\": 1}\r\ndata: two\n\n", b"data: [DONE]\n\n"]);
        let expected = vec![
            "data: {\"a\": 1}".to_owned(),
            "data: two".to_owned(),
            String::new(),
            "data: [DONE]".to_owned(),
            String::new(),
        ];
        for step in [1usize, 2, 3, 7, 64] {
            let lines = collect_lines(body_from_parts(head, body.clone(), step), 1024)
                .await
                .expect("lines");
            assert_eq!(lines, expected, "step {step}");
        }
    }

    #[tokio::test]
    async fn streaming_chunked_handles_empty_and_trailers() {
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n";
        let body = b"0\r\n\r\n";
        let lines = collect_lines(body_from_parts(head, body.to_vec(), 1), 1024)
            .await
            .expect("empty chunked");
        assert!(lines.is_empty());
    }

    #[tokio::test]
    async fn streaming_content_length_and_close_delimited() {
        let head = b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n";
        let lines = collect_lines(body_from_parts(head, b"hello\nworld".to_vec(), 2), 1024)
            .await
            .expect("content-length");
        assert_eq!(lines, vec!["hello".to_owned(), "world".to_owned()]);

        let head = b"HTTP/1.1 200 OK\r\n";
        let lines = collect_lines(body_from_parts(head, b"alpha\r\nbeta\n".to_vec(), 3), 1024)
            .await
            .expect("close-delimited");
        assert_eq!(lines, vec!["alpha".to_owned(), "beta".to_owned()]);
    }

    #[tokio::test]
    async fn streaming_rejects_truncated_and_oversized_inputs() {
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n";
        for body in [
            b"5\r\nhel".to_vec(),
            b"5\r\nhello".to_vec(),
            b"5\r\nhelloXX0\r\n\r\n".to_vec(),
            b"zz\r\n".to_vec(),
            b"5\r\nhello\r\n".to_vec(),
        ] {
            assert!(
                collect_lines(body_from_parts(head, body.clone(), 2), 1024)
                    .await
                    .is_err(),
                "expected error for {:?}",
                String::from_utf8_lossy(&body)
            );
        }
        let head = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n";
        assert!(
            collect_lines(body_from_parts(head, b"abc".to_vec(), 2), 1024)
                .await
                .is_err()
        );

        let head = b"HTTP/1.1 200 OK\r\n";
        let long_line = vec![b'x'; 20];
        assert!(
            collect_lines(body_from_parts(head, long_line, 4), 8)
                .await
                .is_err()
        );

        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n";
        let mut huge_chunk = Vec::new();
        huge_chunk.extend_from_slice(format!("{:x}\r\n", MAX_RESPONSE_BYTES + 1).as_bytes());
        assert!(
            collect_lines(body_from_parts(head, huge_chunk, 16), 1024)
                .await
                .is_err()
        );

        let long_size_line = vec![b'0'; MAX_CHUNK_SIZE_LINE_BYTES + 10];
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n";
        assert!(
            collect_lines(body_from_parts(head, long_size_line, 16), 1024)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn streaming_handles_utf8_split_across_chunks_and_rejects_oversized_trailers() {
        let head = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n";
        let body = chunked_body(&[&[0xC3], &[0xA9, b'\n']]);
        let lines = collect_lines(body_from_parts(head, body, 2), 1024)
            .await
            .expect("UTF-8 split across chunks");
        assert_eq!(lines, vec!["é".to_owned()]);

        let mut oversized_trailer = b"0\r\n".to_vec();
        oversized_trailer.extend(std::iter::repeat_n(b'A', MAX_CHUNK_SIZE_LINE_BYTES + 16));
        oversized_trailer.extend_from_slice(b"\r\n\r\n");
        assert!(
            collect_lines(body_from_parts(head, oversized_trailer, 8), 1024)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn streaming_close_delimited_body_respects_response_cap() {
        let parsed = parse_response_head(b"HTTP/1.1 200 OK").expect("head");
        let reader = Box::new(RepeatReader {
            remaining: MAX_RESPONSE_BYTES + 16,
            byte: b'x',
        });
        let body = StreamingBody::new(reader, parsed, Vec::new()).expect("body");
        let error = body
            .collect_remaining()
            .await
            .expect_err("oversized close-delimited body");
        assert!(
            error.to_string().contains("decoded response exceeds"),
            "got {error}"
        );
    }

    #[tokio::test]
    async fn streaming_rejects_invalid_utf8_and_oversized_content_length() {
        let head = b"HTTP/1.1 200 OK\r\n";
        assert!(
            collect_lines(body_from_parts(head, vec![0xff, b'\n'], 1), 1024)
                .await
                .is_err()
        );
        let parsed =
            parse_response_head(b"HTTP/1.1 200 OK\r\nContent-Length: 999999999").expect("head");
        let reader: Box<dyn AsyncRead + Unpin + Send> = Box::new(StepReader {
            data: Vec::new(),
            pos: 0,
            step: 1,
        });
        assert!(StreamingBody::new(reader, parsed, Vec::new()).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn open_json_stream_handles_split_headers_and_chunks() {
        use tokio::net::UnixListener;

        let dir = std::path::PathBuf::from("/tmp")
            .join(format!("tn-http-stream-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let socket = dir.join("test.sock");
        let listener = UnixListener::bind(&socket).expect("bind");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let _ = stream.read(&mut buf).await.expect("read");
            let pieces: &[&[u8]] = &[
                b"HTTP/1.1 200 OK\r\nContent-Type: te",
                b"xt/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
                b"b\r\ndata: one",
                b"\n\n\r\n3\r\ntwo\r\n0\r\n\r\n",
            ];
            for piece in pieces {
                stream.write_all(piece).await.expect("write");
                tokio::task::yield_now().await;
            }
        });

        let client = UnixHttpClient::new(socket);
        let mut response = client
            .open_json_stream(
                "/v1/chat/completions",
                "{\"stream\":true}",
                Duration::from_secs(5),
            )
            .await
            .expect("open stream");
        assert_eq!(response.status, 200);
        let mut lines = Vec::new();
        while let Some(line) = response.body.next_line(1024).await.expect("line") {
            lines.push(line);
        }
        assert_eq!(
            lines,
            vec!["data: one".to_owned(), "".to_owned(), "two".to_owned()]
        );
        server.await.expect("server task");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn open_json_stream_collects_non_200_error_body() {
        use tokio::net::UnixListener;

        let dir = std::path::PathBuf::from("/tmp")
            .join(format!("tn-http-err-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let socket = dir.join("test.sock");
        let listener = UnixListener::bind(&socket).expect("bind");
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let _ = stream.read(&mut buf).await.expect("read");
            let body = "{\"error\":{\"message\":\"bad prompt\"}}";
            let response = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes()).await;
        });

        let client = UnixHttpClient::new(socket);
        let response = client
            .open_json_stream("/v1/chat/completions", "{}", Duration::from_secs(5))
            .await
            .expect("open stream");
        assert_eq!(response.status, 500);
        let body = response.body.collect_remaining().await.expect("body");
        assert_eq!(body, br#"{"error":{"message":"bad prompt"}}"#);
        server.await.expect("server task");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
