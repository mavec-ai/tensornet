#![forbid(unsafe_code)]
//! Transport abstraction and in-process loopback network.
//!
//! M2 scope: `LocalNetwork` routes requests between nodes in one process and
//! round-trips every message through the canonical postcard codec so wire
//! compatibility is exercised without opening sockets. The iroh/QUIC transport
//! implements the same [`Directory`] + [`NodeTransport`] traits in M4.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tensornet_core::{ChatMessage, DeviceProfile, Digest, ModelProfile, NodeId, RequestId, codec};
use tensornet_crypto::SignedReceipt;
use thiserror::Error;
use tokio::sync::RwLock;

/// What a node advertises to the directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeManifest {
    pub node_id: NodeId,
    pub device: DeviceProfile,
    pub models: Vec<ModelProfile>,
    pub engine_digest: Digest,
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
}

/// Read-only view of online nodes and their manifests.
#[async_trait]
pub trait Directory: Send + Sync {
    /// Lists all online node manifests.
    async fn manifests(&self) -> Result<Vec<NodeManifest>, NetError>;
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

#[derive(Clone)]
struct RegisteredNode {
    manifest: NodeManifest,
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

    /// Registers a node's manifest and handler.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::AlreadyRegistered`] if the node id is already
    /// registered.
    pub async fn register(
        &self,
        manifest: NodeManifest,
        service: Arc<dyn NodeService>,
    ) -> Result<(), NetError> {
        let mut nodes = self.nodes.write().await;
        if nodes.contains_key(&manifest.node_id) {
            return Err(NetError::AlreadyRegistered(manifest.node_id));
        }
        nodes.insert(manifest.node_id, RegisteredNode { manifest, service });
        Ok(())
    }

    /// Removes a node; returns true when it existed.
    pub async fn deregister(&self, node: NodeId) -> bool {
        self.nodes.write().await.remove(&node).is_some()
    }

    /// Lists manifests ordered by node id.
    pub async fn list_manifests(&self) -> Vec<NodeManifest> {
        self.nodes
            .read()
            .await
            .values()
            .map(|registered| registered.manifest.clone())
            .collect()
    }

    /// Routes `request` to `node` through a wire-format round trip.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::UnknownNode`], codec errors, or the handler error.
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
        let request_bytes =
            codec::encode(&request).map_err(|err| NetError::Encode(err.to_string()))?;
        let request: InferRequest =
            codec::decode(&request_bytes).map_err(|err| NetError::Decode(err.to_string()))?;
        let response = service.infer(request).await?;
        let response_bytes =
            codec::encode(&response).map_err(|err| NetError::Encode(err.to_string()))?;
        codec::decode(&response_bytes).map_err(|err| NetError::Decode(err.to_string()))
    }
}

#[async_trait]
impl Directory for LocalNetwork {
    async fn manifests(&self) -> Result<Vec<NodeManifest>, NetError> {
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
    use tensornet_core::{DeviceKind, RECEIPT_SCHEMA_V1, ReceiptBody};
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

    fn manifest(identity: &Identity) -> NodeManifest {
        NodeManifest {
            node_id: identity.node_id(),
            device: DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_024,
                reserve_mb: 256,
            },
            models: vec![model()],
            engine_digest: [9u8; 32],
        }
    }

    async fn setup() -> (Arc<LocalNetwork>, NodeId, Identity) {
        let identity = Identity::from_seed([11u8; 32]);
        let node_id = identity.node_id();
        let network = Arc::new(LocalNetwork::new());
        network
            .register(
                manifest(&identity),
                Arc::new(EchoService {
                    identity: identity.clone(),
                    model: model(),
                }),
            )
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
        let listed = Directory::manifests(network.as_ref()).await.expect("list");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].node_id, node_id);
        let duplicate = LocalNetwork::register(
            network.as_ref(),
            manifest(&identity),
            Arc::new(EchoService {
                identity,
                model: model(),
            }),
        )
        .await;
        assert!(matches!(duplicate, Err(NetError::AlreadyRegistered(id)) if id == node_id));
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
        let node_id = Directory::manifests(network.as_ref()).await.expect("list")[0].node_id;
        let failed = NodeTransport::infer(network.as_ref(), node_id, request("fail")).await;
        assert!(
            matches!(failed, Err(NetError::Handler(message)) if message == "synthetic failure")
        );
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
