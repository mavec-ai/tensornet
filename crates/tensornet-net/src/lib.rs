#![forbid(unsafe_code)]
//! Transport abstraction, signed node manifests, and in-process loopback network.
//!
//! `LocalNetwork` routes requests between nodes in one process and round-trips
//! every message through the canonical wire contract so compatibility is
//! exercised without opening sockets. The iroh/QUIC transport implements the
//! same [`Directory`] + [`NodeTransport`] traits in M4.

pub mod manifest;
pub mod wire;

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tensornet_core::{ChatMessage, NodeId, RequestId};
use tensornet_crypto::SignedReceipt;
use thiserror::Error;
use tokio::sync::RwLock;

pub use manifest::{
    DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1, MANIFEST_SIGNING_DOMAIN,
    MAX_MANIFEST_CLOCK_SKEW_MS, MAX_MANIFEST_TTL_MS, ManifestError, NodeManifest,
    SignedNodeManifest, unix_ms_now,
};
pub use wire::{
    MAX_CHUNK_BYTES, MAX_CONTEXT_TOKENS, MAX_FRAME_BYTES, MAX_OUTPUT_BYTES, MAX_REMOTE_ERROR_BYTES,
    MAX_REQUEST_TOKENS, RemoteError, RemoteErrorCode, StreamChunk, WIRE_PROTOCOL_VERSION, WireBody,
    WireError, WireFrame, decode_frame, encode_frame, read_frame, write_frame,
};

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
}

/// Sends inference requests to specific nodes.
#[async_trait]
pub trait NodeTransport: Send + Sync {
    /// Sends `request` to `node` and waits for its response.
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError>;
}

/// Server side of a node: handles inference requests.
#[async_trait]
pub trait NodeService: Send + Sync {
    /// Serves one inference request.
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError>;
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
}

#[async_trait]
impl Directory for LocalNetwork {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        Ok(self.list_manifests().await)
    }
}

#[async_trait]
impl NodeTransport for LocalNetwork {
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError> {
        LocalNetwork::infer(self, node, request).await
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
}
