#![forbid(unsafe_code)]
//! llama.cpp engine worker for TensorNet.
//!
//! - [`gguf`]: bounded GGUF v2/v3 metadata parser + content digest scanner
//! - [`manifest`]: content-addressed [`ModelManifest`] pinning size + BLAKE3
//! - [`engine`]: [`LlamaServerEngine`] implements the shared
//!   [`tensornet_engine::Engine`] trait by supervising a child `llama-server`
//!   over a private Unix domain socket
//!
//! M3 scope: process-isolated `llama-server`, scrubbed environment, private
//! runtime directory, Unix-socket-only IPC, request/startup timeouts, and
//! crash-only restart on the next request. OS-level syscall sandboxing
//! (Landlock/seccomp) is deferred to M6 hardening.

#[cfg(not(unix))]
compile_error!("tensornet-llama currently requires a Unix platform (Unix domain sockets)");

pub mod engine;
pub mod gguf;
pub mod http;
pub mod manifest;

pub use engine::{LlamaConfig, LlamaServerEngine};
pub use manifest::{ModelManifest, derive_model_id};

use thiserror::Error;

/// Errors from the llama.cpp engine layer.
#[derive(Debug, Error)]
pub enum LlamaError {
    #[error("I/O error: {0}")]
    Io(String),
    #[error("invalid engine configuration: {0}")]
    Config(String),
    #[error("GGUF error: {0}")]
    Gguf(String),
    #[error("model manifest error: {0}")]
    Manifest(String),
    #[error("model file does not match its pinned digest: {0}")]
    DigestMismatch(String),
    #[error("llama-server executable not found: {0}")]
    BinaryNotFound(String),
    #[error("llama-server failed to start ({status}); log tail:\n{log_tail}")]
    ServerStartup { status: String, log_tail: String },
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("protocol error: {0}")]
    Protocol(String),
}
