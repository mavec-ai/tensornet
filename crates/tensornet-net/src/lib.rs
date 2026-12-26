#![forbid(unsafe_code)]
//! Transport abstraction, signed node manifests, and in-process loopback network.
//!
//! `LocalNetwork` routes requests between nodes in one process and round-trips
//! every message through the canonical wire contract so compatibility is
//! exercised without opening sockets. The iroh/QUIC transport implements the
//! same [`Directory`] + [`NodeTransport`] traits in M4.

pub mod directory;
pub mod manifest;
pub mod mesh;
pub mod revocation;
pub mod shard;
pub mod wire;

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tensornet_core::{ChatMessage, NodeId, RequestId};
use tensornet_crypto::SignedReceipt;
use thiserror::Error;
use tokio::sync::{RwLock, mpsc};

pub use directory::{
    DIRECTORY_CACHE_SCHEMA_V1, DirectoryCache, DirectoryCacheError, DirectoryCacheState,
    DirectoryView, MAX_DIRECTORY_MANIFESTS, MAX_DIRECTORY_REVOCATIONS,
    MAX_DIRECTORY_SNAPSHOT_BYTES, ObserveOutcome,
};
pub use manifest::{
    DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1, MANIFEST_SIGNING_DOMAIN,
    MAX_MANIFEST_CLOCK_SKEW_MS, MAX_MANIFEST_TTL_MS, ManifestError, NodeManifest,
    SignedNodeManifest, unix_ms_now,
};
pub use mesh::{
    MAX_MESH_CLOCK_SKEW_MS, MAX_MESH_INVITE_TTL_MS, MAX_MESH_MEMBERS,
    MAX_MESH_REVOCATION_TOMBSTONES, MAX_MESH_REVOCATIONS, MAX_MESH_SNAPSHOT_BYTES,
    MESH_CACHE_SCHEMA_V1, MESH_DELEGATION_SIGNING_DOMAIN, MESH_INVITE_SIGNING_DOMAIN,
    MESH_REVOCATION_SIGNING_DOMAIN, MESH_SCHEMA_V1, MeshDelegation, MeshDirectoryCache,
    MeshDirectoryCacheState, MeshDirectoryView, MeshError, MeshId, MeshInvite, MeshMember,
    MeshMergeOutcome, MeshRevocation, MeshRevocationSubject, SignedMeshInvite,
    SignedMeshRevocation, canonicalize_mesh_revocations,
};
pub use revocation::{
    MAX_REVOCATION_CLOCK_SKEW_MS, REVOCATION_SCHEMA_V1, REVOCATION_SIGNING_DOMAIN, Revocation,
    RevocationError, RevocationReason, SignedRevocation,
};
pub use wire::{
    MAX_CHUNK_BYTES, MAX_CONTEXT_TOKENS, MAX_FRAME_BYTES, MAX_OUTPUT_BYTES, MAX_REMOTE_ERROR_BYTES,
    MAX_REQUEST_TOKENS, RemoteError, RemoteErrorCode, StreamChunk, WIRE_PROTOCOL_VERSION, WireBody,
    WireError, WireFrame, decode_frame, encode_frame, read_frame, write_frame,
};

/// Capacity of the bounded delta channel used by streaming inference.
pub const STREAM_CHANNEL_CAPACITY: usize = 64;

/// Sender side of the bounded delta channel used by streaming inference.
pub type DeltaSender = mpsc::Sender<String>;

/// Splits `text` into non-empty pieces of at most `max_bytes` bytes on UTF-8
/// character boundaries. Returns an empty vector for empty input or
/// `max_bytes == 0`. When `max_bytes` is smaller than one character's UTF-8
/// encoding, that single character is yielded as its own chunk; production
/// callers always use [`MAX_CHUNK_BYTES`].
#[must_use]
pub fn split_text_chunks(text: &str, max_bytes: usize) -> Vec<&str> {
    if text.is_empty() || max_bytes == 0 {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + max_bytes).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            end = text[start..]
                .chars()
                .next()
                .map(|character| start + character.len_utf8())
                .unwrap_or(text.len());
        }
        chunks.push(&text[start..end]);
        start = end;
    }
    chunks
}

async fn forward_text_deltas(deltas: &DeltaSender, text: &str) {
    for chunk in split_text_chunks(text, MAX_CHUNK_BYTES) {
        if deltas.send(chunk.to_owned()).await.is_err() {
            return;
        }
    }
}

/// Inference request sent over the network.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferRequest {
    pub request_id: RequestId,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub context_tokens: u32,
}

/// Inference response: generated text, token counts, and the signed receipt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferResponse {
    pub request_id: RequestId,
    pub output: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub receipt: SignedReceipt,
}

/// Transport and handler errors.
#[derive(Debug, Error)]
pub enum NetError {
    #[error("unknown node: {0}")]
    UnknownNode(NodeId),
    #[error("node is already registered: {0}")]
    AlreadyRegistered(NodeId),
    #[error("node handler failed: {0}")]
    Handler(String),
    #[error("transport failed: {0}")]
    Transport(String),
    #[error("encode failed: {0}")]
    Encode(String),
    #[error("decode failed: {0}")]
    Decode(String),
    #[error("invalid node manifest: {0}")]
    InvalidManifest(#[from] ManifestError),
    #[error("invalid revocation: {0}")]
    InvalidRevocation(#[from] RevocationError),
    #[error("invalid mesh record: {0}")]
    InvalidMesh(#[from] MeshError),
    #[error("wire error: {0}")]
    Wire(#[from] WireError),
    #[error("remote error: {0}")]
    Remote(RemoteError),
}

/// Read-only view of online nodes and their signed manifests.
#[async_trait]
pub trait Directory: Send + Sync {
    /// Lists all online signed node manifests.
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError>;

    /// Signed manifests plus revocations known to this directory.
    ///
    /// Directories that do not track revocations keep the default
    /// implementation (manifests only).
    async fn directory_view(&self) -> Result<DirectoryView, NetError> {
        Ok(DirectoryView {
            manifests: self.manifests().await?,
            revocations: Vec::new(),
        })
    }
}

/// Sends inference requests to specific nodes.
#[async_trait]
pub trait NodeTransport: Send + Sync {
    /// Sends `request` to `node` and waits for its response.
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError>;

    /// Sends `request` to `node`, forwarding non-empty text deltas to
    /// `deltas` as they arrive, and returns the final response.
    ///
    /// The default implementation calls [`Self::infer`] and forwards the full
    /// output in `<= MAX_CHUNK_BYTES` pieces; transports that can stream
    /// should override it.
    async fn infer_stream(
        &self,
        node: NodeId,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let response = self.infer(node, request).await?;
        forward_text_deltas(&deltas, &response.output).await;
        Ok(response)
    }

    /// Sends one layer-shard RPC to `node`.
    ///
    /// The default implementation reports that shard RPCs are unsupported.
    async fn shard(
        &self,
        _node: NodeId,
        _request: shard::ShardRequest,
    ) -> Result<shard::ShardResponse, NetError> {
        Err(NetError::Transport("shard RPC is not supported".to_owned()))
    }
}

/// Server side of a node: handles inference requests.
#[async_trait]
pub trait NodeService: Send + Sync {
    /// Serves one inference request.
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError>;

    /// Serves one streaming inference request, forwarding deltas to `deltas`
    /// as they are produced and returning the final response (whose signed
    /// receipt binds the complete output).
    ///
    /// The default implementation calls [`Self::infer`] and forwards the full
    /// output in `<= MAX_CHUNK_BYTES` pieces; services that can stream should
    /// override it.
    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let response = self.infer(request).await?;
        forward_text_deltas(&deltas, &response.output).await;
        Ok(response)
    }

    /// Serves one layer-shard RPC from a trusted local caller (no remote
    /// owner identity). Services that do not support sharding return the
    /// default handler error.
    async fn shard(&self, _request: shard::ShardRequest) -> Result<shard::ShardResponse, NetError> {
        Err(NetError::Handler("shard RPC is not supported".to_owned()))
    }

    /// Serves one layer-shard RPC from authenticated remote `caller`.
    /// Defaults to [`Self::shard`] for services that do not use ownership.
    async fn shard_from(
        &self,
        _caller: NodeId,
        request: shard::ShardRequest,
    ) -> Result<shard::ShardResponse, NetError> {
        self.shard(request).await
    }
}

/// Source of signed node manifests served to directory peers.
///
/// Implementations should return currently valid manifests including the
/// node's own manifest (signed by its identity) at current time.
#[async_trait]
pub trait ManifestSource: Send + Sync {
    /// Returns the signed manifests this node can serve.
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError>;
}

#[derive(Clone)]
struct RegisteredNode {
    manifest: SignedNodeManifest,
    service: Arc<dyn NodeService>,
}

/// In-process loopback network. Clone-free: wrap in `Arc` and share.
#[derive(Default)]
pub struct LocalNetwork {
    nodes: RwLock<BTreeMap<NodeId, RegisteredNode>>,
    revocations: RwLock<BTreeMap<NodeId, SignedRevocation>>,
}

impl LocalNetwork {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a node's signed manifest and handler.
    ///
    /// Verifies the manifest signature, structure, and validity at the current
    /// time before inserting it.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::InvalidManifest`] for a bad/expired manifest,
    /// [`NetError::AlreadyRegistered`] if the node id is already registered, or
    /// an encoding/clock error through the manifest variant.
    pub async fn register(
        &self,
        manifest: SignedNodeManifest,
        service: Arc<dyn NodeService>,
    ) -> Result<(), NetError> {
        manifest.verify_at(unix_ms_now()?)?;
        let node_id = manifest.manifest.node_id;
        let mut nodes = self.nodes.write().await;
        if nodes.contains_key(&node_id) {
            return Err(NetError::AlreadyRegistered(node_id));
        }
        nodes.insert(node_id, RegisteredNode { manifest, service });
        Ok(())
    }

    /// Removes a node; returns true when it existed.
    pub async fn deregister(&self, node: NodeId) -> bool {
        self.nodes.write().await.remove(&node).is_some()
    }

    /// Lists signed manifests ordered by node id.
    pub async fn list_manifests(&self) -> Vec<SignedNodeManifest> {
        self.nodes
            .read()
            .await
            .values()
            .map(|registered| registered.manifest.clone())
            .collect()
    }

    /// Records a signed self-revocation at the current time.
    ///
    /// Revoked nodes are excluded from [`Directory::manifests`],
    /// [`Directory::directory_view`], and `infer`/`infer_stream`. Multiple
    /// valid revocations for one node keep the canonical smallest
    /// `(issued_unix_ms, signature)` record.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::InvalidRevocation`] if the revocation is invalid,
    /// future-dated, or has a bad signature, or a manifest/clock error.
    pub async fn revoke(&self, revocation: SignedRevocation) -> Result<(), NetError> {
        let now = unix_ms_now()
            .map_err(|err| NetError::InvalidRevocation(RevocationError::Clock(err.to_string())))?;
        revocation.verify_at(now)?;
        let node_id = revocation.revocation.node_id;
        let mut revocations = self.revocations.write().await;
        match revocations.get(&node_id) {
            Some(existing) => {
                let existing_key = (
                    existing.revocation.issued_unix_ms,
                    existing.signature.as_slice(),
                );
                let incoming_key = (
                    revocation.revocation.issued_unix_ms,
                    revocation.signature.as_slice(),
                );
                if incoming_key < existing_key {
                    revocations.insert(node_id, revocation);
                }
            }
            None => {
                revocations.insert(node_id, revocation);
            }
        }
        Ok(())
    }

    /// Signed revocations known to the loopback directory, sorted by node id.
    pub async fn revocations(&self) -> Vec<SignedRevocation> {
        self.revocations.read().await.values().cloned().collect()
    }

    async fn reject_if_revoked(&self, node: NodeId) -> Result<(), NetError> {
        if self.revocations.read().await.contains_key(&node) {
            return Err(NetError::Handler("node identity is revoked".to_owned()));
        }
        Ok(())
    }

    /// Routes one shard RPC to `node` through the shard frame codec.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::UnknownNode`] for a missing node,
    /// [`NetError::Wire`] for invalid request/response frames or fields,
    /// [`NetError::Remote`] when the handler failed, and
    /// [`NetError::Handler`] when the node identity is revoked.
    pub async fn shard(
        &self,
        node: NodeId,
        request: shard::ShardRequest,
    ) -> Result<shard::ShardResponse, NetError> {
        let service = {
            let nodes = self.nodes.read().await;
            nodes
                .get(&node)
                .map(|registered| Arc::clone(&registered.service))
                .ok_or(NetError::UnknownNode(node))?
        };
        self.reject_if_revoked(node).await?;
        let request_bytes = shard::encode_shard_request_frame(&request).map_err(NetError::Wire)?;
        let request = shard::decode_shard_request_frame(&request_bytes).map_err(NetError::Wire)?;
        let request_id = request.request_id().clone();
        let reply = match service.shard(request).await {
            Ok(response) => shard::ShardReply::Ok(response),
            Err(NetError::Handler(message)) => shard::ShardReply::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::HandlerFailed,
                message,
            )),
            Err(other) => shard::ShardReply::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::Internal,
                other.to_string(),
            )),
        };
        let reply_bytes = shard::encode_shard_reply_frame(&reply).map_err(NetError::Wire)?;
        let reply = shard::decode_shard_reply_frame(&reply_bytes).map_err(NetError::Wire)?;
        match reply {
            shard::ShardReply::Ok(response) => Ok(response),
            shard::ShardReply::Error(error) => Err(NetError::Remote(error)),
        }
    }

    /// Replaces the registered manifest for an existing node with a freshly
    /// signed, currently valid manifest for the same node id.
    ///
    /// Used by long-running local nodes to renew their validity window before
    /// it expires; the handler/service registration is preserved.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::UnknownNode`] if the node is not registered, or
    /// [`NetError::InvalidManifest`] if the new manifest fails verification.
    pub async fn refresh_manifest(&self, manifest: SignedNodeManifest) -> Result<(), NetError> {
        manifest.verify_at(unix_ms_now()?)?;
        let node_id = manifest.manifest.node_id;
        let mut nodes = self.nodes.write().await;
        let registered = nodes
            .get_mut(&node_id)
            .ok_or(NetError::UnknownNode(node_id))?;
        registered.manifest = manifest;
        Ok(())
    }

    /// Routes `request` to `node` through a framed wire-v2 round trip.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::UnknownNode`] for a missing node, [`NetError::Wire`]
    /// when the request/response frame fails validation or codec handling,
    /// [`NetError::Decode`] for an unexpected frame variant, or
    /// [`NetError::Remote`] when the handler failed. Handler
    /// [`NetError::Handler`] errors are carried as a `HandlerFailed` remote
    /// error; other handler errors become `Internal`; both messages are
    /// sanitized and truncated by `RemoteError::new`.
    pub async fn infer(
        &self,
        node: NodeId,
        request: InferRequest,
    ) -> Result<InferResponse, NetError> {
        let service = {
            let nodes = self.nodes.read().await;
            nodes
                .get(&node)
                .map(|registered| Arc::clone(&registered.service))
                .ok_or(NetError::UnknownNode(node))?
        };
        self.reject_if_revoked(node).await?;
        let request_frame = WireFrame::new(WireBody::Request(request));
        let request_bytes = encode_frame(&request_frame).map_err(NetError::Wire)?;
        let decoded = decode_frame(&request_bytes).map_err(NetError::Wire)?;
        let WireBody::Request(request) = decoded.body else {
            return Err(NetError::Decode("expected request frame".to_owned()));
        };
        let request_id = request.request_id.clone();
        let body = match service.infer(request).await {
            Ok(response) => WireBody::Response(Box::new(response)),
            Err(err) => {
                let (code, message) = match err {
                    NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                    other => (RemoteErrorCode::Internal, other.to_string()),
                };
                WireBody::Error(RemoteError::new(Some(request_id), code, message))
            }
        };
        let response_frame = WireFrame::new(body);
        let response_bytes = encode_frame(&response_frame).map_err(NetError::Wire)?;
        let decoded = decode_frame(&response_bytes).map_err(NetError::Wire)?;
        match decoded.body {
            WireBody::Response(response) => Ok(*response),
            WireBody::Error(error) => Err(NetError::Remote(error)),
            _ => Err(NetError::Decode("unexpected response frame".to_owned())),
        }
    }

    /// Routes `request` to `node` while forwarding deltas as framed wire-v2
    /// `StreamChunk` messages (each proven through `encode_frame`/
    /// `decode_frame`) and returning the final framed response.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::UnknownNode`] for a missing node, wire/codec
    /// errors as in [`Self::infer`], [`NetError::Remote`] when the handler
    /// failed, or `NetError::Transport("stream consumer disconnected")` when
    /// the caller dropped its delta receiver.
    pub async fn infer_stream(
        &self,
        node: NodeId,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let service = {
            let nodes = self.nodes.read().await;
            nodes
                .get(&node)
                .map(|registered| Arc::clone(&registered.service))
                .ok_or(NetError::UnknownNode(node))?
        };
        self.reject_if_revoked(node).await?;
        let request_frame = WireFrame::new(WireBody::Request(request));
        let request_bytes = encode_frame(&request_frame).map_err(NetError::Wire)?;
        let decoded = decode_frame(&request_bytes).map_err(NetError::Wire)?;
        let WireBody::Request(request) = decoded.body else {
            return Err(NetError::Decode("expected request frame".to_owned()));
        };
        let request_id = request.request_id.clone();
        let (delta_tx, mut delta_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let forward_request_id = request_id.clone();
        let forward_deltas = deltas.clone();
        let mut forwarder = tokio::spawn(async move {
            let mut assembled = String::new();
            loop {
                let next = tokio::select! {
                    biased;
                    () = forward_deltas.closed() => {
                        return Err(NetError::Transport(
                            "stream consumer disconnected".to_owned(),
                        ));
                    }
                    delta = delta_rx.recv() => delta,
                };
                let Some(delta) = next else {
                    break;
                };
                if delta.is_empty() {
                    continue;
                }
                for piece in split_text_chunks(&delta, MAX_CHUNK_BYTES) {
                    let total = assembled.len().checked_add(piece.len()).ok_or_else(|| {
                        NetError::Transport("streamed output size overflow".to_owned())
                    })?;
                    if total > MAX_OUTPUT_BYTES {
                        return Err(NetError::Transport(format!(
                            "streamed output exceeds {MAX_OUTPUT_BYTES} bytes"
                        )));
                    }
                    assembled.push_str(piece);
                    let chunk_frame = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: forward_request_id.clone(),
                        delta: piece.to_owned(),
                    }));
                    let chunk_bytes = encode_frame(&chunk_frame).map_err(NetError::Wire)?;
                    let decoded_chunk = decode_frame(&chunk_bytes).map_err(NetError::Wire)?;
                    let WireBody::StreamChunk(chunk) = decoded_chunk.body else {
                        return Err(NetError::Decode("expected stream chunk frame".to_owned()));
                    };
                    if forward_deltas.send(chunk.delta).await.is_err() {
                        return Err(NetError::Transport(
                            "stream consumer disconnected".to_owned(),
                        ));
                    }
                }
            }
            if forward_deltas.is_closed() {
                return Err(NetError::Transport(
                    "stream consumer disconnected".to_owned(),
                ));
            }
            Ok(assembled)
        });
        let mut service_future = service.infer_stream(request, delta_tx);
        enum StreamRace {
            Forwarded(Result<Result<String, NetError>, tokio::task::JoinError>),
            Service(Box<Result<InferResponse, NetError>>),
        }
        let raced = tokio::select! {
            biased;
            forward_result = &mut forwarder => StreamRace::Forwarded(forward_result),
            outcome_result = &mut service_future => StreamRace::Service(Box::new(outcome_result)),
        };
        let (outcome, assembled) = match raced {
            StreamRace::Forwarded(forward_result) => {
                let forward_result = forward_result.map_err(|err| {
                    NetError::Transport(format!("stream forwarder task failed: {err}"))
                })?;
                match forward_result {
                    Err(err) => return Err(err),
                    Ok(assembled) => (service_future.await, assembled),
                }
            }
            StreamRace::Service(outcome) => {
                let assembled = forwarder.await.map_err(|err| {
                    NetError::Transport(format!("stream forwarder task failed: {err}"))
                })??;
                (*outcome, assembled)
            }
        };
        if let Ok(ref response) = outcome
            && assembled != response.output
        {
            return Err(NetError::Transport(
                "streamed chunks do not match final output".to_owned(),
            ));
        }
        let body = match outcome {
            Ok(response) => WireBody::Response(Box::new(response)),
            Err(err) => {
                let (code, message) = match err {
                    NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                    other => (RemoteErrorCode::Internal, other.to_string()),
                };
                WireBody::Error(RemoteError::new(Some(request_id), code, message))
            }
        };
        let response_frame = WireFrame::new(body);
        let response_bytes = encode_frame(&response_frame).map_err(NetError::Wire)?;
        let decoded = decode_frame(&response_bytes).map_err(NetError::Wire)?;
        match decoded.body {
            WireBody::Response(response) => Ok(*response),
            WireBody::Error(error) => Err(NetError::Remote(error)),
            _ => Err(NetError::Decode("unexpected response frame".to_owned())),
        }
    }
}

#[async_trait]
impl Directory for LocalNetwork {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        let revocations = self.revocations.read().await;
        Ok(self
            .nodes
            .read()
            .await
            .values()
            .filter(|registered| !revocations.contains_key(&registered.manifest.manifest.node_id))
            .map(|registered| registered.manifest.clone())
            .collect())
    }

    async fn directory_view(&self) -> Result<DirectoryView, NetError> {
        let revocations_map = self.revocations.read().await;
        let manifests = self
            .nodes
            .read()
            .await
            .values()
            .filter(|registered| {
                !revocations_map.contains_key(&registered.manifest.manifest.node_id)
            })
            .map(|registered| registered.manifest.clone())
            .collect();
        Ok(DirectoryView {
            manifests,
            revocations: revocations_map.values().cloned().collect(),
        })
    }
}

#[async_trait]
impl NodeTransport for LocalNetwork {
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError> {
        LocalNetwork::infer(self, node, request).await
    }

    async fn infer_stream(
        &self,
        node: NodeId,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        LocalNetwork::infer_stream(self, node, request, deltas).await
    }

    async fn shard(
        &self,
        node: NodeId,
        request: shard::ShardRequest,
    ) -> Result<shard::ShardResponse, NetError> {
        LocalNetwork::shard(self, node, request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, RECEIPT_SCHEMA_V1, ReceiptBody};
    use tensornet_crypto::{Identity, sign_receipt};

    struct EchoService {
        identity: Identity,
        model: ModelProfile,
    }

    #[async_trait]
    impl NodeService for EchoService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            if request
                .messages
                .iter()
                .any(|message| message.content == "fail")
            {
                return Err(NetError::Handler("synthetic failure".to_owned()));
            }
            let joined = request
                .messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("+");
            let output = format!("echo:{joined}");
            let receipt = sign_receipt(
                &self.identity,
                ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id: request.request_id.clone(),
                    chunk: 0,
                    layer_lo: 0,
                    layer_hi: self.model.layers,
                    model_digest: self.model.digest,
                    engine_digest: [9u8; 32],
                    input_digest: [1u8; 32],
                    output_digest: [2u8; 32],
                    accepted_tokens: 1,
                    nonce: [0u8; 16],
                    issued_unix_ms: 1,
                },
            )
            .map_err(|err| NetError::Handler(err.to_string()))?;
            Ok(InferResponse {
                request_id: request.request_id,
                output,
                prompt_tokens: 1,
                completion_tokens: 1,
                receipt,
            })
        }
    }

    fn model() -> ModelProfile {
        ModelProfile {
            id: "echo".to_owned(),
            digest: [3u8; 32],
            layers: 4,
            weights_mb: 16,
            kv_kb_per_token: 1,
        }
    }

    fn manifest_body(
        identity: &Identity,
        issued_unix_ms: u64,
        expires_unix_ms: u64,
    ) -> NodeManifest {
        NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_024,
                reserve_mb: 256,
            },
            models: vec![model()],
            engine_digest: [9u8; 32],
            issued_unix_ms,
            expires_unix_ms,
        }
    }

    fn manifest(identity: &Identity) -> SignedNodeManifest {
        let now = unix_ms_now().expect("clock");
        SignedNodeManifest::sign(
            identity,
            manifest_body(identity, now, now + DEFAULT_MANIFEST_TTL_MS),
        )
        .expect("sign manifest")
    }

    fn service(identity: &Identity) -> Arc<EchoService> {
        Arc::new(EchoService {
            identity: identity.clone(),
            model: model(),
        })
    }

    async fn setup() -> (Arc<LocalNetwork>, NodeId, Identity) {
        let identity = Identity::from_seed([11u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        network
            .register(manifest(&identity), service(&identity))
            .await
            .expect("register");
        (network, node_id, identity)
    }

    fn request(prompt: &str) -> InferRequest {
        InferRequest {
            request_id: RequestId::parse("req-net").expect("valid id"),
            model: "echo".to_owned(),
            messages: vec![ChatMessage::new("user", prompt)],
            max_tokens: 8,
            context_tokens: 4,
        }
    }

    #[tokio::test]
    async fn register_list_and_duplicate_rejection() {
        let (network, node_id, identity) = setup().await;
        let now = unix_ms_now().expect("clock");
        let listed = Directory::manifests(network.as_ref()).await.expect("list");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].manifest.node_id, node_id);
        listed[0].verify_at(now).expect("stored manifest verifies");
        assert_eq!(listed[0].signature.len(), 64);
        let duplicate =
            LocalNetwork::register(network.as_ref(), manifest(&identity), service(&identity)).await;
        assert!(matches!(duplicate, Err(NetError::AlreadyRegistered(id)) if id == node_id));
    }

    #[tokio::test]
    async fn register_rejects_tampered_expired_and_future_manifests() {
        let (network, _, identity) = setup().await;

        let mut tampered = manifest(&identity);
        tampered.manifest.engine_digest[0] ^= 0xff;
        let error = LocalNetwork::register(network.as_ref(), tampered, service(&identity))
            .await
            .expect_err("tampered manifest must be rejected");
        assert!(
            matches!(
                error,
                NetError::InvalidManifest(ManifestError::InvalidSignature)
            ),
            "got {error:?}"
        );

        let other = Identity::from_seed([12u8; 32]);
        let now = unix_ms_now().expect("clock");
        let expired =
            SignedNodeManifest::sign(&other, manifest_body(&other, now - 10_000, now - 5_000))
                .expect("sign expired");
        let error = LocalNetwork::register(network.as_ref(), expired, service(&other))
            .await
            .expect_err("expired manifest must be rejected");
        assert!(
            matches!(
                error,
                NetError::InvalidManifest(ManifestError::Expired { .. })
            ),
            "got {error:?}"
        );

        let future_identity = Identity::from_seed([13u8; 32]);
        let issued = now + MAX_MANIFEST_CLOCK_SKEW_MS + 60_000;
        let future = SignedNodeManifest::sign(
            &future_identity,
            manifest_body(&future_identity, issued, issued + 60_000),
        )
        .expect("sign future");
        let error = LocalNetwork::register(network.as_ref(), future, service(&future_identity))
            .await
            .expect_err("future manifest must be rejected");
        assert!(
            matches!(
                error,
                NetError::InvalidManifest(ManifestError::NotYetValid { .. })
            ),
            "got {error:?}"
        );

        // No rejected manifest was inserted.
        assert_eq!(
            Directory::manifests(network.as_ref())
                .await
                .expect("list")
                .len(),
            1
        );
    }

    #[tokio::test]
    async fn refresh_manifest_rotates_valid_manifest_and_rejects_invalid() {
        let (network, node_id, identity) = setup().await;
        let now = unix_ms_now().expect("clock");

        let mut fresh_body = manifest_body(&identity, now, now + 120_000);
        fresh_body.device.memory_mb = 2_048;
        let fresh = SignedNodeManifest::sign(&identity, fresh_body).expect("sign refreshed");
        network
            .refresh_manifest(fresh.clone())
            .await
            .expect("refresh");
        let listed = network.list_manifests().await;
        assert_eq!(listed, vec![fresh.clone()]);
        assert_eq!(listed[0].manifest.node_id, node_id);

        let mut tampered = manifest(&identity);
        tampered.manifest.device.memory_mb = 4_096;
        let error = network
            .refresh_manifest(tampered)
            .await
            .expect_err("tampered refresh must fail");
        assert!(matches!(
            error,
            NetError::InvalidManifest(ManifestError::InvalidSignature)
        ));
        assert_eq!(
            network.list_manifests().await[0],
            fresh,
            "failed refresh must not alter the stored manifest"
        );

        let other = Identity::from_seed([14u8; 32]);
        let unknown = SignedNodeManifest::sign(
            &other,
            manifest_body(&other, now, now + DEFAULT_MANIFEST_TTL_MS),
        )
        .expect("sign other");
        assert!(matches!(
            network.refresh_manifest(unknown).await,
            Err(NetError::UnknownNode(id)) if id == other.node_id()
        ));

        let expired = SignedNodeManifest::sign(
            &identity,
            manifest_body(&identity, now - 10_000, now - 5_000),
        )
        .expect("sign expired");
        assert!(matches!(
            network.refresh_manifest(expired).await,
            Err(NetError::InvalidManifest(ManifestError::Expired { .. }))
        ));
        assert_eq!(network.list_manifests().await[0], fresh);
    }

    #[tokio::test]
    async fn infer_roundtrips_through_wire_codec() {
        let (network, node_id, _) = setup().await;
        let response = NodeTransport::infer(network.as_ref(), node_id, request("hi"))
            .await
            .expect("infer");
        assert_eq!(response.output, "echo:hi");
        assert_eq!(response.receipt.signer, node_id);
    }

    #[tokio::test]
    async fn unknown_node_and_handler_errors_propagate() {
        let (network, _node_id, _) = setup().await;
        let unknown = NodeId::new([255u8; 32]);
        assert!(matches!(
            NodeTransport::infer(network.as_ref(), unknown, request("hi")).await,
            Err(NetError::UnknownNode(id)) if id == unknown
        ));
        let node_id = Directory::manifests(network.as_ref()).await.expect("list")[0]
            .manifest
            .node_id;
        let failed = NodeTransport::infer(network.as_ref(), node_id, request("fail")).await;
        assert!(matches!(
            failed,
            Err(NetError::Remote(error))
                if error.code == RemoteErrorCode::HandlerFailed
                    && error.message == "synthetic failure"
                    && error.request_id.as_ref().map(RequestId::as_str) == Some("req-net")
        ));
    }

    #[tokio::test]
    async fn deregister_removes_node() {
        let (network, node_id, _) = setup().await;
        assert!(network.deregister(node_id).await);
        assert!(!network.deregister(node_id).await);
        assert!(
            Directory::manifests(network.as_ref())
                .await
                .expect("list")
                .is_empty()
        );
    }

    fn signed_response(
        identity: &Identity,
        model_profile: &ModelProfile,
        request_id: RequestId,
        output: String,
    ) -> InferResponse {
        let receipt = sign_receipt(
            identity,
            ReceiptBody {
                schema: RECEIPT_SCHEMA_V1,
                request_id: request_id.clone(),
                chunk: 0,
                layer_lo: 0,
                layer_hi: model_profile.layers,
                model_digest: model_profile.digest,
                engine_digest: [9u8; 32],
                input_digest: [1u8; 32],
                output_digest: [2u8; 32],
                accepted_tokens: 1,
                nonce: [0u8; 16],
                issued_unix_ms: 1,
            },
        )
        .expect("sign receipt");
        InferResponse {
            request_id,
            output,
            prompt_tokens: 1,
            completion_tokens: 1,
            receipt,
        }
    }

    struct BigOutputService {
        identity: Identity,
        model: ModelProfile,
        output: String,
    }

    #[async_trait]
    impl NodeService for BigOutputService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            Ok(signed_response(
                &self.identity,
                &self.model,
                request.request_id,
                self.output.clone(),
            ))
        }
    }

    struct DeltaService {
        identity: Identity,
        model: ModelProfile,
        deltas: Vec<String>,
    }

    #[async_trait]
    impl NodeService for DeltaService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let output = self.deltas.concat();
            Ok(signed_response(
                &self.identity,
                &self.model,
                request.request_id,
                output,
            ))
        }

        async fn infer_stream(
            &self,
            request: InferRequest,
            deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            for delta in &self.deltas {
                if deltas.send(delta.clone()).await.is_err() {
                    return Err(NetError::Handler("stream consumer closed".to_owned()));
                }
            }
            self.infer(request).await
        }
    }

    struct DirectTransport {
        identity: Identity,
        output: String,
    }

    #[async_trait]
    impl NodeTransport for DirectTransport {
        async fn infer(
            &self,
            _node: NodeId,
            request: InferRequest,
        ) -> Result<InferResponse, NetError> {
            Ok(signed_response(
                &self.identity,
                &model(),
                request.request_id,
                self.output.clone(),
            ))
        }
    }

    async fn collect_stream(
        network: &LocalNetwork,
        node: NodeId,
        request: InferRequest,
    ) -> (Result<InferResponse, NetError>, Vec<String>) {
        let (tx, mut rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let collect = tokio::spawn(async move {
            let mut deltas = Vec::new();
            while let Some(delta) = rx.recv().await {
                assert!(!delta.is_empty());
                assert!(delta.len() <= MAX_CHUNK_BYTES);
                deltas.push(delta);
            }
            deltas
        });
        let result = NodeTransport::infer_stream(network, node, request, tx).await;
        let deltas = collect.await.expect("collect");
        (result, deltas)
    }

    #[test]
    fn split_text_chunks_respects_utf8_boundaries_and_caps() {
        assert!(split_text_chunks("", 64).is_empty());
        assert!(split_text_chunks("abc", 0).is_empty());
        assert_eq!(split_text_chunks("abcdef", 3), vec!["abc", "def"]);
        assert_eq!(split_text_chunks("abc", 1), vec!["a", "b", "c"]);
        assert_eq!(split_text_chunks("aé😀b", 2), vec!["a", "é", "😀", "b"]);
        assert_eq!(split_text_chunks("aé😀b", 4), vec!["aé", "😀", "b"]);
        let long = "x".repeat(200_000);
        let chunks = split_text_chunks(&long, MAX_CHUNK_BYTES);
        assert!(chunks.len() > 1);
        assert!(
            chunks
                .iter()
                .all(|chunk| !chunk.is_empty() && chunk.len() <= MAX_CHUNK_BYTES)
        );
        assert_eq!(chunks.concat(), long);
    }

    #[tokio::test]
    async fn default_service_stream_splits_large_output_into_wire_legal_chunks() {
        let identity = Identity::from_seed([21u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        let output = format!("{}😀tail", "é".repeat(40_000));
        assert!(output.len() > MAX_CHUNK_BYTES);
        network
            .register(
                manifest(&identity),
                Arc::new(BigOutputService {
                    identity: identity.clone(),
                    model: model(),
                    output: output.clone(),
                }),
            )
            .await
            .expect("register");
        let (result, deltas) = collect_stream(network.as_ref(), node_id, request("hi")).await;
        let response = result.expect("stream response");
        assert_eq!(response.output, output);
        assert_eq!(response.receipt.signer, node_id);
        assert!(deltas.len() > 1, "large output must span multiple chunks");
        assert_eq!(deltas.concat(), output);
    }

    #[tokio::test]
    async fn native_streaming_service_forwards_deltas_in_order() {
        let identity = Identity::from_seed([22u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        let deltas_in = vec![
            "The".to_owned(),
            " capital".to_owned(),
            String::new(),
            " of France".to_owned(),
            ".".to_owned(),
        ];
        network
            .register(
                manifest(&identity),
                Arc::new(DeltaService {
                    identity: identity.clone(),
                    model: model(),
                    deltas: deltas_in.clone(),
                }),
            )
            .await
            .expect("register");
        let (result, deltas) = collect_stream(network.as_ref(), node_id, request("hi")).await;
        let response = result.expect("stream response");
        assert_eq!(response.output, "The capital of France.");
        assert_eq!(deltas, vec!["The", " capital", " of France", "."]);
        assert_eq!(response.receipt.signer, node_id);
    }

    #[tokio::test]
    async fn caller_disconnect_mid_stream_returns_transport_error() {
        let identity = Identity::from_seed([23u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        let deltas_in: Vec<String> = (0..8).map(|index| format!("d{index}")).collect();
        network
            .register(
                manifest(&identity),
                Arc::new(DeltaService {
                    identity: identity.clone(),
                    model: model(),
                    deltas: deltas_in,
                }),
            )
            .await
            .expect("register");
        let (tx, mut rx) = mpsc::channel::<String>(1);
        let task = tokio::spawn({
            let network = Arc::clone(&network);
            async move {
                NodeTransport::infer_stream(network.as_ref(), node_id, request("hi"), tx).await
            }
        });
        let first = rx.recv().await.expect("first delta");
        assert_eq!(first, "d0");
        drop(rx);
        let error = task
            .await
            .expect("join")
            .expect_err("cancelled stream must fail");
        assert!(
            matches!(error, NetError::Transport(ref message) if message.contains("stream consumer disconnected")),
            "got {error:?}"
        );
    }

    #[tokio::test]
    async fn stream_unknown_node_and_remote_errors_propagate() {
        let (network, _, _) = setup().await;
        let unknown = NodeId::new([255u8; 32]);
        let (tx, _rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let error = NodeTransport::infer_stream(network.as_ref(), unknown, request("hi"), tx)
            .await
            .expect_err("unknown node");
        assert!(matches!(error, NetError::UnknownNode(id) if id == unknown));

        let node_id = Directory::manifests(network.as_ref()).await.expect("list")[0]
            .manifest
            .node_id;
        let (result, deltas) = collect_stream(network.as_ref(), node_id, request("fail")).await;
        assert!(deltas.is_empty());
        assert!(matches!(
            result,
            Err(NetError::Remote(error))
                if error.code == RemoteErrorCode::HandlerFailed
                    && error.message == "synthetic failure"
        ));
    }

    #[tokio::test]
    async fn default_transport_stream_fallback_splits_large_output() {
        let identity = Identity::from_seed([24u8; 32]);
        let output = "z".repeat(150_000);
        let transport = DirectTransport {
            identity: identity.clone(),
            output: output.clone(),
        };
        let (tx, mut rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let collect = tokio::spawn(async move {
            let mut deltas = Vec::new();
            while let Some(delta) = rx.recv().await {
                deltas.push(delta);
            }
            deltas
        });
        let response =
            NodeTransport::infer_stream(&transport, identity.node_id(), request("hi"), tx)
                .await
                .expect("default stream transport");
        let deltas = collect.await.expect("collect");
        assert_eq!(response.output, output);
        assert!(deltas.len() > 1);
        assert!(
            deltas
                .iter()
                .all(|delta| !delta.is_empty() && delta.len() <= MAX_CHUNK_BYTES)
        );
        assert_eq!(deltas.concat(), output);
    }

    #[tokio::test]
    async fn echo_stream_matches_non_stream_response() {
        let (network, node_id, _) = setup().await;
        let non_stream = NodeTransport::infer(network.as_ref(), node_id, request("hi"))
            .await
            .expect("infer");
        let (result, deltas) = collect_stream(network.as_ref(), node_id, request("hi")).await;
        let streamed = result.expect("stream");
        assert_eq!(deltas, vec!["echo:hi".to_owned()]);
        assert_eq!(streamed, non_stream);
    }

    struct PendingService {
        entered: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl NodeService for PendingService {
        async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
            Err(NetError::Handler("must stream".to_owned()))
        }

        async fn infer_stream(
            &self,
            _request: InferRequest,
            _deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            self.entered.notify_one();
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            Err(NetError::Handler("pending service timed out".to_owned()))
        }
    }

    #[tokio::test]
    async fn caller_disconnect_before_first_delta_cancels_pending_service() {
        let identity = Identity::from_seed([25u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        let entered = Arc::new(tokio::sync::Notify::new());
        network
            .register(
                manifest(&identity),
                Arc::new(PendingService {
                    entered: Arc::clone(&entered),
                }),
            )
            .await
            .expect("register");
        let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let task = tokio::spawn({
            let network = Arc::clone(&network);
            async move {
                NodeTransport::infer_stream(network.as_ref(), node_id, request("hi"), tx).await
            }
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), entered.notified())
            .await
            .expect("service entered");
        drop(rx);
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .expect("cancellation must not wait for the pending service")
            .expect("join");
        let error = result.expect_err("disconnected caller must fail");
        assert!(
            matches!(error, NetError::Transport(ref message) if message.contains("stream consumer disconnected")),
            "got {error:?}"
        );
    }

    #[tokio::test]
    async fn already_closed_caller_gets_consumer_disconnected() {
        let (network, node_id, _) = setup().await;
        let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        drop(rx);
        let error = NodeTransport::infer_stream(network.as_ref(), node_id, request("hi"), tx)
            .await
            .expect_err("closed caller must fail");
        assert!(
            matches!(error, NetError::Transport(ref message) if message.contains("stream consumer disconnected")),
            "got {error:?}"
        );
    }

    struct MismatchService {
        identity: Identity,
        model: ModelProfile,
    }

    #[async_trait]
    impl NodeService for MismatchService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            Ok(signed_response(
                &self.identity,
                &self.model,
                request.request_id,
                "expected".to_owned(),
            ))
        }

        async fn infer_stream(
            &self,
            request: InferRequest,
            deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            if deltas.send("different".to_owned()).await.is_err() {
                return Err(NetError::Transport(
                    "stream consumer disconnected".to_owned(),
                ));
            }
            self.infer(request).await
        }
    }

    #[tokio::test]
    async fn local_network_rejects_chunks_that_do_not_match_final_output() {
        let identity = Identity::from_seed([26u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        network
            .register(
                manifest(&identity),
                Arc::new(MismatchService {
                    identity: identity.clone(),
                    model: model(),
                }),
            )
            .await
            .expect("register");
        let (result, deltas) = collect_stream(network.as_ref(), node_id, request("hi")).await;
        assert_eq!(deltas, vec!["different".to_owned()]);
        let error = result.expect_err("mismatched chunks must be rejected");
        assert!(
            matches!(error, NetError::Transport(ref message) if message.contains("streamed chunks do not match final output")),
            "got {error:?}"
        );
    }

    fn self_revocation(identity: &Identity, issued_unix_ms: u64) -> SignedRevocation {
        SignedRevocation::sign(
            identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms,
                reason: RevocationReason::Retired,
            },
        )
        .expect("sign revocation")
    }

    #[tokio::test]
    async fn revoke_filters_directory_views_and_rejects_inferred_requests() {
        let (network, node_id, identity) = setup().await;
        let now = unix_ms_now().expect("clock");
        let revocation = self_revocation(&identity, now);

        network
            .revoke(revocation.clone())
            .await
            .expect("revoke local node");
        assert!(network.revocations().await == vec![revocation.clone()]);
        assert!(
            Directory::manifests(network.as_ref())
                .await
                .expect("manifests")
                .is_empty()
        );
        let view = Directory::directory_view(network.as_ref())
            .await
            .expect("view");
        assert!(view.manifests.is_empty());
        assert_eq!(view.revocations, vec![revocation]);
        // The raw registration still exists for bookkeeping, but directory
        // views hide it.
        assert_eq!(network.list_manifests().await.len(), 1);

        let error = NodeTransport::infer(network.as_ref(), node_id, request("hi"))
            .await
            .expect_err("revoked node must not serve inference");
        assert!(
            matches!(error, NetError::Handler(ref message) if message.contains("revoked")),
            "got {error:?}"
        );
        let (tx, mut rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let error = NodeTransport::infer_stream(network.as_ref(), node_id, request("hi"), tx)
            .await
            .expect_err("revoked node must not stream");
        assert!(
            matches!(error, NetError::Handler(ref message) if message.contains("revoked")),
            "got {error:?}"
        );
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn revoke_rejects_invalid_and_future_revocations() {
        let (network, node_id, identity) = setup().await;
        let now = unix_ms_now().expect("clock");

        let mut tampered = self_revocation(&identity, now);
        tampered.revocation.reason = RevocationReason::Compromised;
        let error = network
            .revoke(tampered)
            .await
            .expect_err("tampered revocation must fail");
        assert!(
            matches!(
                error,
                NetError::InvalidRevocation(RevocationError::InvalidSignature)
            ),
            "got {error:?}"
        );

        let future = self_revocation(&identity, now + MAX_REVOCATION_CLOCK_SKEW_MS + 5_000);
        let error = network
            .revoke(future)
            .await
            .expect_err("future revocation must fail");
        assert!(
            matches!(
                error,
                NetError::InvalidRevocation(RevocationError::NotYetValid { .. })
            ),
            "got {error:?}"
        );
        assert!(network.revocations().await.is_empty());
        assert_eq!(
            Directory::manifests(network.as_ref())
                .await
                .expect("manifests")
                .len(),
            1
        );
        // Node remains usable after rejected revocations.
        let response = NodeTransport::infer(network.as_ref(), node_id, request("hi"))
            .await
            .expect("infer still works");
        assert_eq!(response.output, "echo:hi");
    }

    fn self_revocation_with_reason(
        identity: &Identity,
        issued_unix_ms: u64,
        reason: RevocationReason,
    ) -> SignedRevocation {
        SignedRevocation::sign(
            identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms,
                reason,
            },
        )
        .expect("sign revocation")
    }

    #[tokio::test]
    async fn local_network_revocations_are_canonical_and_sorted() {
        let now = unix_ms_now().expect("clock");
        let identity = Identity::from_seed([27u8; 32]);
        let older = self_revocation_with_reason(
            &identity,
            now.saturating_sub(100).max(1),
            RevocationReason::Retired,
        );
        let newer = self_revocation_with_reason(&identity, now, RevocationReason::Compromised);

        let network = Arc::new(LocalNetwork::new());
        network
            .register(manifest(&identity), service(&identity))
            .await
            .expect("register");
        network.revoke(newer.clone()).await.expect("revoke newer");
        network.revoke(older.clone()).await.expect("revoke older");
        assert_eq!(network.revocations().await, vec![older.clone()]);
        let view = Directory::directory_view(network.as_ref())
            .await
            .expect("view");
        assert!(view.manifests.is_empty());
        assert_eq!(view.revocations, vec![older.clone()]);

        // A second revoked node is returned in NodeId-ascending order.
        let other_identity = Identity::from_seed([30u8; 32]);
        let other_revocation = self_revocation(&other_identity, now);
        network
            .revoke(other_revocation.clone())
            .await
            .expect("revoke other");
        let mut expected = vec![older.clone(), other_revocation];
        expected.sort_by_key(|revocation| revocation.revocation.node_id);
        assert_eq!(network.revocations().await, expected);

        // Reversed insertion order converges to the same canonical record.
        let reversed = Arc::new(LocalNetwork::new());
        reversed
            .register(manifest(&identity), service(&identity))
            .await
            .expect("register");
        reversed.revoke(older.clone()).await.expect("revoke older");
        reversed.revoke(newer).await.expect("revoke newer");
        assert_eq!(reversed.revocations().await, vec![older]);
    }

    #[tokio::test]
    async fn post_revoke_registration_and_refresh_stay_hidden_and_rejected() {
        let (network, revoked_id, identity) = setup().await;
        let now = unix_ms_now().expect("clock");
        network
            .revoke(self_revocation(&identity, now))
            .await
            .expect("revoke");

        // A new node registered after the revocation is visible and sorted.
        let fresh_identity = Identity::from_seed([28u8; 32]);
        let fresh_id = fresh_identity.node_id();
        network
            .register(manifest(&fresh_identity), service(&fresh_identity))
            .await
            .expect("register fresh");
        let manifests = Directory::manifests(network.as_ref())
            .await
            .expect("manifests");
        assert_eq!(manifests.len(), 1);
        assert_eq!(manifests[0].manifest.node_id, fresh_id);
        let view = Directory::directory_view(network.as_ref())
            .await
            .expect("view");
        assert_eq!(
            view.manifests
                .iter()
                .map(|m| m.manifest.node_id)
                .collect::<Vec<_>>(),
            vec![fresh_id]
        );
        assert_eq!(view.revocations.len(), 1);

        // Refreshing a revoked node's signed manifest updates raw storage but
        // never resurrects it in directory views or direct inference.
        let refreshed = SignedNodeManifest::sign(
            &identity,
            manifest_body(&identity, now, now + DEFAULT_MANIFEST_TTL_MS),
        )
        .expect("sign refreshed");
        network
            .refresh_manifest(refreshed)
            .await
            .expect("refresh allowed");
        assert!(
            !Directory::manifests(network.as_ref())
                .await
                .expect("manifests")
                .iter()
                .any(|m| m.manifest.node_id == revoked_id)
        );
        assert_eq!(
            network.list_manifests().await.len(),
            2,
            "raw registration remains, directory filters it"
        );
        assert!(matches!(
            NodeTransport::infer(network.as_ref(), revoked_id, request("hi")).await,
            Err(NetError::Handler(_))
        ));
    }

    struct OnlyManifests(Vec<SignedNodeManifest>);

    #[async_trait]
    impl Directory for OnlyManifests {
        async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn directory_view_default_impl_returns_manifests_without_revocations() {
        let identity = Identity::from_seed([29u8; 32]);
        let signed = manifest(&identity);
        let directory = OnlyManifests(vec![signed.clone()]);
        let view = Directory::directory_view(&directory)
            .await
            .expect("default directory view");
        assert_eq!(view.manifests, vec![signed]);
        assert!(view.revocations.is_empty());
    }
}
