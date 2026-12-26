use tensornet_net::RemoteError;
use thiserror::Error;

/// Errors from the iroh transport layer.
#[derive(Debug, Error)]
pub enum IrohError {
    #[error("invalid iroh transport configuration: {0}")]
    Config(String),
    #[error("failed to bind iroh endpoint: {0}")]
    Bind(String),
    #[error("failed to connect to peer: {0}")]
    Connect(String),
    #[error("transport I/O error: {0}")]
    Io(String),
    #[error("timed out: {0}")]
    Timeout(String),
    #[error("protocol error: {0}")]
    Protocol(String),
    #[error("invalid peer or ticket: {0}")]
    InvalidPeer(String),
    #[error("manifest source error: {0}")]
    Manifest(String),
    #[error("invalid revocation: {0}")]
    Revocation(String),
    #[error("mesh error: {0}")]
    Mesh(String),
    #[error("state persistence error: {0}")]
    State(String),
    #[error("remote error: {0}")]
    Remote(RemoteError),
}
