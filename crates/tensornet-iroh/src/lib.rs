#![forbid(unsafe_code)]
//! iroh/QUIC peer-to-peer transport for TensorNet.
//!
//! TensorNet's Ed25519 node identity is also the iroh endpoint identity
//! (`EndpointId` bytes == `NodeId` bytes), so QUIC/TLS authenticates the exact
//! key that signs node manifests and inference receipts. Three ALPNs are used:
//!
//! - [`ALPN_INFERENCE`] carries `tensornet-net::wire` v2 frames (request,
//!   response, remote error) for one non-streaming inference RPC per
//!   connection;
//! - [`ALPN_INFERENCE_STREAM`] carries streaming inference wire v2 frames
//!   (request, `StreamChunk`s, terminal response/error) for one streaming RPC
//!   per connection;
//! - [`ALPN_DIRECTORY`] carries legacy [`directory::DirectoryMessage`] frames
//!   (own-manifest request/response) for compatibility with M4-B/M4-C peers;
//! - [`ALPN_DIRECTORY_V2`] carries [`directory::DirectoryMessageV2`] frames
//!   exchanging bounded manifest + revocation snapshots (M4-D-1).
//!
//! Clients are responsible for a fresh endpoint key where they are not acting
//! as a TensorNet node; servers must use the same secret seed as the identity
//! whose manifest they serve (validated at [`IrohNode::start`]).

mod client;
pub mod directory;
mod endpoint;
mod error;
mod limiter;
mod server;
mod ticket;

pub use client::IrohClient;

pub use endpoint::{
    DEFAULT_CLOSE_GRACE, DEFAULT_CONNECT_TIMEOUT, DEFAULT_DIRECTORY_TIMEOUT, DEFAULT_INFER_TIMEOUT,
    DEFAULT_IO_TIMEOUT, DEFAULT_MANIFEST_TIMEOUT, DEFAULT_MAX_IN_FLIGHT,
    DEFAULT_MAX_IN_FLIGHT_PER_PEER, DEFAULT_ONLINE_TIMEOUT, DEFAULT_STRAGGLER_GRACE,
    EndpointOptions, IrohClientConfig, IrohServerConfig,
};
pub use error::IrohError;
pub use iroh::{EndpointAddr, EndpointId, RelayMap, RelayMode, SecretKey};
pub use server::IrohNode;
pub use ticket::{
    MAX_PEER_TICKET_BYTES, MAX_REVOCATION_TOKEN_BYTES, PEER_TICKET_PREFIX, REVOCATION_TOKEN_PREFIX,
    decode_peer_ticket, decode_revocation_token, encode_peer_ticket, encode_revocation_token,
};

/// ALPN for non-streaming inference wire v2 frames.
pub const ALPN_INFERENCE: &[u8] = b"tensornet.infer.v2";
/// ALPN for streaming inference wire v2 frames (`Request`, zero or more
/// `StreamChunk`s, then one terminal `Response` or `Error`).
pub const ALPN_INFERENCE_STREAM: &[u8] = b"tensornet.infer.stream.v1";
/// ALPN for legacy directory (own signed manifest exchange) frames.
pub const ALPN_DIRECTORY: &[u8] = b"tensornet.directory.v1";
/// ALPN for directory v2 (bounded manifest + revocation snapshot sync) frames.
pub const ALPN_DIRECTORY_V2: &[u8] = b"tensornet.directory.v2";
