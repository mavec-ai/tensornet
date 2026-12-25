//! Minimal HTTP/1.1 client over a Unix domain socket.
//!
//! Only used to talk to our own llama-server child process. Requests set
//! `Connection: close`; the response is read to EOF (bounded), then parsed.

use std::path::PathBuf;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::LlamaError;

/// Upper bound for any HTTP response body (16 MiB).
pub(crate) const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub(crate) struct HttpResponse {
    pub(crate) status: u16,
    pub(crate) body: Vec<u8>,
}

#[derive(Clone, Debug)]
pub(crate) struct UnixHttpClient {
    socket_path: PathBuf,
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

    async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
        timeout: Duration,
    ) -> Result<HttpResponse, LlamaError> {
        if !path.starts_with('/') || path.contains('\r') || path.contains('\n') {
            return Err(LlamaError::Http(format!("invalid request path: {path:?}")));
        }
        let request = match body {
            Some(body) => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ),
            None => {
                format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            }
        };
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

pub(crate) fn parse_response(raw: &[u8]) -> Result<HttpResponse, LlamaError> {
    let header_end = find_subslice(raw, b"\r\n\r\n").ok_or_else(|| {
        LlamaError::Http("malformed HTTP response: missing header terminator".to_owned())
    })?;
    if header_end > MAX_HEADER_BYTES {
        return Err(LlamaError::Http(format!(
            "response headers exceed {MAX_HEADER_BYTES} bytes"
        )));
    }
    let header_text = std::str::from_utf8(&raw[..header_end])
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

    let body_bytes = &raw[header_end + 4..];
    let body = if chunked {
        decode_chunked(body_bytes)?
    } else if let Some(len) = content_length {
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
    Ok(HttpResponse { status, body })
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>, LlamaError> {
    let mut out = Vec::new();
    loop {
        let line_end = find_subslice(data, b"\r\n")
            .ok_or_else(|| LlamaError::Http("truncated chunk size line".to_owned()))?;
        let size_line = std::str::from_utf8(&data[..line_end])
            .map_err(|_| LlamaError::Http("chunk size line is not ASCII".to_owned()))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        if size_hex.is_empty() {
            return Err(LlamaError::Http("empty chunk size".to_owned()));
        }
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| LlamaError::Http(format!("invalid chunk size: {size_hex:?}")))?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
