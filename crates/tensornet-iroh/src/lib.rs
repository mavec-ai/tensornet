#![forbid(unsafe_code)]
//! iroh/QUIC peer-to-peer transport for TensorNet.
//!
//! TensorNet's Ed25519 node identity is also the iroh endpoint identity
//! (`EndpointId` bytes == `NodeId` bytes), so QUIC/TLS authenticates the exact
//! key that signs node manifests and inference receipts.
//!
//! Public nodes advertise legacy single-RPC-per-connection ALPNs plus
//! multiplexed ALPNs carrying the same wire frames on many bidirectional
//! streams per connection:
//!
//! - legacy compatibility ALPNs [`ALPN_INFERENCE`], [`ALPN_INFERENCE_STREAM`],
//!   [`ALPN_DIRECTORY`], and [`ALPN_DIRECTORY_V2`] keep the M4-B..M4-E-1
//!   single-stream handlers (one RPC, then close after `close_grace`);
//! - multiplex ALPNs [`ALPN_INFERENCE_MUX`], [`ALPN_INFERENCE_STREAM_MUX`],
//!   [`ALPN_DIRECTORY_MUX`], and public-only [`ALPN_SHARD_MUX`] accept
//!   concurrent streams capped by [`IrohServerConfig::max_concurrent_streams`]
//!   with an idle close timer and stream-scoped cancellation/error handling;
//!   shard RPCs share the inference admission/rate/abort-budget/timeout
//!   controls and inference-class server metrics, are pooled per `(node,
//!   ALPN)`, and have no legacy fallback.
//!
//! Private-mesh nodes advertise only mesh ALPNs (never [`ALPN_SHARD_MUX`]): multiplex
//! [`ALPN_DIRECTORY_MESH_MUX`], [`ALPN_INFERENCE_MESH_MUX`],
//! [`ALPN_INFERENCE_STREAM_MESH_MUX`] plus legacy [`ALPN_DIRECTORY_MESH`],
//! [`ALPN_INFERENCE_MESH`], and [`ALPN_INFERENCE_STREAM_MESH`], with auth
//! delegation and mesh record messages in [`mesh`].
//!
//! [`IrohClient`] pools multiplexed connections per `(node, mux ALPN)` with
//! bounded capacity and idle replacement, multiplexes concurrent RPCs over
//! them, and falls back unpooled to legacy ALPNs only when the initial
//! multiplex ALPN connect is rejected.
//!
//! Clients are responsible for a fresh endpoint key where they are not acting
//! as a TensorNet node; servers must use the same secret seed as the identity
//! whose manifest they serve (validated at [`IrohNode::start`]).

mod abuse;
mod cache;
mod client;
pub mod directory;
mod endpoint;
mod error;
mod limiter;
pub mod mesh;
mod metrics;
mod pool;
mod server;
mod ticket;

pub use abuse::{
    AbuseConfig, DEFAULT_ABORT_BUDGET, DEFAULT_DIRECTORY_RATE, DEFAULT_INFERENCE_RATE,
    DEFAULT_MAX_CONNECTIONS, DEFAULT_MAX_CONNECTIONS_PER_IP, DEFAULT_MAX_CONNECTIONS_PER_KEY,
    DEFAULT_MAX_DIRECTORY_IN_FLIGHT, DEFAULT_MAX_DIRECTORY_PER_IP, DEFAULT_MAX_DIRECTORY_PER_PEER,
    DEFAULT_MAX_IN_FLIGHT_PER_IP, DEFAULT_MAX_MESH_AUTH_IN_FLIGHT, DEFAULT_MAX_MESH_AUTH_PER_IP,
    DEFAULT_MAX_MESH_AUTH_PER_PEER, DEFAULT_MAX_TRACKED_RATE_KEYS, DEFAULT_MESH_AUTH_RATE,
    RateLimitConfig, TokenBucketConfig,
};
pub use cache::DirectoryCacheHandle;
pub use client::{IrohClient, MeshClientConfig};

pub use endpoint::{
    DEFAULT_CLOSE_GRACE, DEFAULT_CONNECT_TIMEOUT, DEFAULT_CONNECTION_IDLE_TIMEOUT,
    DEFAULT_DIRECTORY_TIMEOUT, DEFAULT_INFER_TIMEOUT, DEFAULT_IO_TIMEOUT, DEFAULT_MANIFEST_TIMEOUT,
    DEFAULT_MAX_CONCURRENT_STREAMS, DEFAULT_MAX_IN_FLIGHT, DEFAULT_MAX_IN_FLIGHT_PER_PEER,
    DEFAULT_ONLINE_TIMEOUT, DEFAULT_STRAGGLER_GRACE, EndpointOptions, IrohClientConfig,
    IrohServerConfig,
};
pub use error::IrohError;
pub use iroh::{EndpointAddr, EndpointId, RelayMap, RelayMode, SecretKey};
pub use mesh::MeshCacheHandle;
pub use metrics::ServerMetricsSnapshot;
pub use pool::{
    ConnectionPoolConfig, ConnectionPoolStats, DEFAULT_POOL_IDLE_TIMEOUT,
    DEFAULT_POOL_MAX_CONNECTIONS,
};
pub use server::{IrohNode, MeshServerConfig};
pub use ticket::{
    MAX_MESH_INVITE_TOKEN_BYTES, MAX_MESH_REVOKE_TOKEN_BYTES, MAX_PEER_TICKET_BYTES,
    MAX_REVOCATION_TOKEN_BYTES, MESH_INVITE_TOKEN_PREFIX, MESH_REVOKE_TOKEN_PREFIX,
    PEER_TICKET_PREFIX, REVOCATION_TOKEN_PREFIX, decode_mesh_invite_token,
    decode_mesh_revocation_token, decode_peer_ticket, decode_revocation_token,
    encode_mesh_invite_token, encode_mesh_revocation_token, encode_peer_ticket,
    encode_revocation_token,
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
/// ALPN for private-mesh directory sync frames.
pub const ALPN_DIRECTORY_MESH: &[u8] = b"tensornet.directory.mesh.v1";
/// ALPN for private-mesh non-streaming inference (auth preamble + wire v2 frames).
pub const ALPN_INFERENCE_MESH: &[u8] = b"tensornet.infer.mesh.v1";
/// ALPN for private-mesh streaming inference (auth preamble + wire v2 frames).
pub const ALPN_INFERENCE_STREAM_MESH: &[u8] = b"tensornet.infer.stream.mesh.v1";
/// Multiplex ALPN for directory v2 (multiple bi streams per QUIC connection).
pub const ALPN_DIRECTORY_MUX: &[u8] = b"tensornet.directory.v2.mux";
/// Multiplex ALPN for non-streaming inference (multiple streams per connection).
pub const ALPN_INFERENCE_MUX: &[u8] = b"tensornet.infer.v2.mux";
/// Multiplex ALPN for streaming inference (multiple streams per connection).
pub const ALPN_INFERENCE_STREAM_MUX: &[u8] = b"tensornet.infer.stream.v1.mux";
/// Multiplex ALPN for public layer-shard RPCs (multiple streams per connection).
pub const ALPN_SHARD_MUX: &[u8] = b"tensornet.shard.v1.mux";
/// Multiplex ALPN for mesh directory sync (multiple streams per connection).
pub const ALPN_DIRECTORY_MESH_MUX: &[u8] = b"tensornet.directory.mesh.v1.mux";
/// Multiplex ALPN for mesh non-streaming inference (multiple streams per connection).
pub const ALPN_INFERENCE_MESH_MUX: &[u8] = b"tensornet.infer.mesh.v1.mux";
/// Multiplex ALPN for mesh streaming inference (multiple streams per connection).
pub const ALPN_INFERENCE_STREAM_MESH_MUX: &[u8] = b"tensornet.infer.stream.mesh.v1.mux";
