//! iroh client implementing `Directory` and `NodeTransport`.

use std::collections::BTreeMap;
use std::sync::RwLock;

use async_trait::async_trait;
use futures_util::stream::{FuturesUnordered, StreamExt};
use iroh::endpoint::Connection;
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey};
use tensornet_core::NodeId;
use tensornet_net::{
    DeltaSender, Directory, InferRequest, InferResponse, MAX_OUTPUT_BYTES, NetError, NodeTransport,
    SignedNodeManifest, WireBody, WireError, WireFrame, read_frame, unix_ms_now, write_frame,
};

use crate::directory::{
    DirectoryMessage, MAX_MANIFESTS_PER_RESPONSE, read_directory_frame, write_directory_frame,
};
use crate::endpoint::{IrohClientConfig, bind_endpoint};
use crate::{ALPN_DIRECTORY, ALPN_INFERENCE, ALPN_INFERENCE_STREAM, IrohError};

/// An iroh-backed directory and inference transport for a TensorNet coordinator.
///
/// The client's `peers` map is both the bootstrap directory set (queried by
/// [`Directory::manifests`]) and the dial address book (used by
/// [`NodeTransport::infer`]); [`Self::add_peer`] updates both.
pub struct IrohClient {
    endpoint: Endpoint,
    config: IrohClientConfig,
    peers: RwLock<BTreeMap<NodeId, EndpointAddr>>,
}

fn endpoint_id_of(node: NodeId) -> Result<EndpointId, NetError> {
    EndpointId::from_bytes(node.as_bytes())
        .map_err(|_| NetError::Transport("invalid node id (not a valid ed25519 key)".to_owned()))
}

fn map_iroh_to_net(error: IrohError) -> NetError {
    match error {
        IrohError::Remote(remote) => NetError::Remote(remote),
        other => NetError::Transport(other.to_string()),
    }
}

fn map_wire_io_to_net(error: WireError) -> NetError {
    match error {
        WireError::Io(err) => NetError::Transport(format!("wire I/O error: {err}")),
        other => NetError::Wire(other),
    }
}

fn map_directory_wire(error: WireError) -> IrohError {
    match error {
        WireError::Io(err) => IrohError::Io(err.to_string()),
        other => IrohError::Protocol(other.to_string()),
    }
}

fn lock_peers(
    peers: &RwLock<BTreeMap<NodeId, EndpointAddr>>,
) -> std::sync::RwLockReadGuard<'_, BTreeMap<NodeId, EndpointAddr>> {
    peers
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl IrohClient {
    /// Binds a client endpoint with `secret_key` and registers `bootstraps` as
    /// initial directory/dial peers.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Config`] for invalid config, [`IrohError::Bind`]
    /// for endpoint bind failures, or [`IrohError::Timeout`] when online-mode
    /// startup cannot reach a relay within `online_timeout`.
    pub async fn bind(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let endpoint = bind_endpoint(secret_key, &config.endpoint).await?;
        let mut peers = BTreeMap::new();
        for addr in bootstraps {
            peers.insert(NodeId::new(*addr.id.as_bytes()), addr);
        }
        Ok(Self {
            endpoint,
            config,
            peers: RwLock::new(peers),
        })
    }

    /// Client endpoint id.
    #[must_use]
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Underlying endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Registers or replaces a peer as both a directory bootstrap and a dial
    /// address (idempotent per node id).
    pub fn add_peer(&self, addr: EndpointAddr) {
        let node = NodeId::new(*addr.id.as_bytes());
        self.peers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(node, addr);
    }

    /// Closes the client endpoint (idempotent; safe even while other clones
    /// of an enclosing `Arc<IrohClient>` still exist).
    pub async fn close(&self) {
        self.endpoint.close().await;
    }

    async fn connect_peer(
        &self,
        addr: &EndpointAddr,
        alpn: &[u8],
    ) -> Result<Connection, IrohError> {
        match tokio::time::timeout(
            self.config.connect_timeout,
            self.endpoint.connect(addr.clone(), alpn),
        )
        .await
        {
            Ok(Ok(connection)) => Ok(connection),
            Ok(Err(err)) => Err(IrohError::Connect(err.to_string())),
            Err(_) => Err(IrohError::Timeout(format!(
                "connect timed out after {:?}",
                self.config.connect_timeout
            ))),
        }
    }

    async fn fetch_manifests_from(
        &self,
        bootstrap: &EndpointAddr,
    ) -> Result<Vec<SignedNodeManifest>, IrohError> {
        let connection = self.connect_peer(bootstrap, ALPN_DIRECTORY).await?;
        let work = async {
            let (mut send, mut recv) = connection
                .open_bi()
                .await
                .map_err(|err| IrohError::Io(format!("open directory stream failed: {err}")))?;
            write_directory_frame(&mut send, &DirectoryMessage::ManifestRequest)
                .await
                .map_err(map_directory_wire)?;
            send.finish()
                .map_err(|err| IrohError::Io(format!("finish directory stream failed: {err}")))?;
            let message = read_directory_frame(&mut recv)
                .await
                .map_err(map_directory_wire)?;
            let manifests = match message {
                Some(DirectoryMessage::ManifestResponse(manifests)) => manifests,
                Some(DirectoryMessage::Error(remote)) => return Err(IrohError::Remote(remote)),
                Some(DirectoryMessage::ManifestRequest) => {
                    return Err(IrohError::Protocol(
                        "peer answered a manifest request with a manifest request".to_owned(),
                    ));
                }
                None => {
                    return Err(IrohError::Protocol(
                        "connection closed before directory response".to_owned(),
                    ));
                }
            };
            if manifests.len() > MAX_MANIFESTS_PER_RESPONSE {
                return Err(IrohError::Protocol(format!(
                    "manifest response contains too many manifests ({})",
                    manifests.len()
                )));
            }
            let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
            let bootstrap_node = NodeId::new(*bootstrap.id.as_bytes());
            let mut valid = Vec::with_capacity(manifests.len());
            for manifest in manifests {
                if manifest.verify_at(now).is_ok() {
                    valid.push(manifest);
                }
            }
            if !valid
                .iter()
                .any(|manifest| manifest.manifest.node_id == bootstrap_node)
            {
                return Err(IrohError::Protocol(
                    "bootstrap response did not include its own valid signed manifest".to_owned(),
                ));
            }
            Ok(valid)
        };
        let outcome = tokio::time::timeout(self.config.manifest_timeout, work).await;
        connection.close(0u32.into(), b"done");
        match outcome {
            Ok(result) => result,
            Err(_) => Err(IrohError::Timeout(format!(
                "manifest request timed out after {:?}",
                self.config.manifest_timeout
            ))),
        }
    }
}

#[async_trait]
impl Directory for IrohClient {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        let peers: Vec<EndpointAddr> = lock_peers(&self.peers).values().cloned().collect();
        if peers.is_empty() {
            return Err(NetError::Transport(
                "no bootstrap peers configured".to_owned(),
            ));
        }
        let mut pending = FuturesUnordered::new();
        for addr in &peers {
            pending.push(self.fetch_manifests_from(addr));
        }
        let mut merged: BTreeMap<NodeId, SignedNodeManifest> = BTreeMap::new();
        let mut errors = Vec::new();
        let mut successes = 0usize;
        let mut grace_deadline: Option<tokio::time::Instant> = None;
        let directory_deadline = tokio::time::Instant::now() + self.config.directory_timeout;
        loop {
            let deadline = match grace_deadline {
                Some(grace) if grace < directory_deadline => grace,
                _ => directory_deadline,
            };
            let next = match tokio::time::timeout_at(deadline, pending.next()).await {
                Ok(result) => result,
                Err(_) => break,
            };
            let Some(result) = next else {
                break;
            };
            match result {
                Ok(manifests) => {
                    successes += 1;
                    for manifest in manifests {
                        let node_id = manifest.manifest.node_id;
                        match merged.get(&node_id) {
                            Some(existing)
                                if existing.manifest.issued_unix_ms
                                    >= manifest.manifest.issued_unix_ms => {}
                            _ => {
                                merged.insert(node_id, manifest);
                            }
                        }
                    }
                    if grace_deadline.is_none() {
                        grace_deadline =
                            Some(tokio::time::Instant::now() + self.config.straggler_grace);
                    }
                }
                Err(err) => errors.push(err.to_string()),
            }
        }
        if successes == 0 {
            let detail = if errors.is_empty() {
                format!(
                    "directory query timed out after {:?}",
                    self.config.directory_timeout
                )
            } else {
                errors.join("; ")
            };
            return Err(NetError::Transport(format!(
                "all bootstrap peers failed: {detail}"
            )));
        }
        Ok(merged.into_values().collect())
    }
}

#[async_trait]
impl NodeTransport for IrohClient {
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError> {
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        let connection = self
            .connect_peer(&addr, ALPN_INFERENCE)
            .await
            .map_err(map_iroh_to_net)?;
        let work = async {
            let (mut send, mut recv) = connection.open_bi().await.map_err(|err| {
                NetError::Transport(format!("open inference stream failed: {err}"))
            })?;
            write_frame(&mut send, &frame)
                .await
                .map_err(map_wire_io_to_net)?;
            send.finish().map_err(|err| {
                NetError::Transport(format!("finish inference stream failed: {err}"))
            })?;
            let response_frame = match read_frame(&mut recv).await.map_err(map_wire_io_to_net)? {
                Some(frame) => frame,
                None => {
                    return Err(NetError::Transport(
                        "connection closed before inference response".to_owned(),
                    ));
                }
            };
            match response_frame.body {
                WireBody::Response(response) => {
                    if response.request_id != request_id {
                        return Err(NetError::Transport(
                            "inference response request id mismatch".to_owned(),
                        ));
                    }
                    Ok(*response)
                }
                WireBody::Error(remote) => Err(NetError::Remote(remote)),
                WireBody::StreamChunk(_) => Err(NetError::Transport(
                    "unexpected stream chunk for non-streaming request".to_owned(),
                )),
                WireBody::Request(_) => Err(NetError::Transport(
                    "unexpected frame in inference response".to_owned(),
                )),
            }
        };
        let outcome = tokio::time::timeout(self.config.infer_timeout, work).await;
        connection.close(0u32.into(), b"done");
        match outcome {
            Ok(result) => result,
            Err(_) => Err(NetError::Transport(format!(
                "inference request timed out after {:?}",
                self.config.infer_timeout
            ))),
        }
    }

    async fn infer_stream(
        &self,
        node: NodeId,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        let connection = self
            .connect_peer(&addr, ALPN_INFERENCE_STREAM)
            .await
            .map_err(map_iroh_to_net)?;
        let work =
            async {
                let (mut send, mut recv) = connection.open_bi().await.map_err(|err| {
                    NetError::Transport(format!("open streaming inference stream failed: {err}"))
                })?;
                write_frame(&mut send, &frame)
                    .await
                    .map_err(map_wire_io_to_net)?;
                send.finish().map_err(|err| {
                    NetError::Transport(format!("finish streaming inference stream failed: {err}"))
                })?;
                let mut assembled = String::new();
                loop {
                    let next_frame = tokio::select! {
                        biased;
                        () = deltas.closed() => {
                            return Err(NetError::Transport(
                                "stream consumer disconnected".to_owned(),
                            ));
                        }
                        frame = read_frame(&mut recv) => frame.map_err(map_wire_io_to_net)?,
                    };
                    let Some(next_frame) = next_frame else {
                        return Err(NetError::Transport(
                            "connection closed before streamed inference completed".to_owned(),
                        ));
                    };
                    match next_frame.body {
                        WireBody::StreamChunk(chunk) => {
                            if chunk.request_id != request_id {
                                return Err(NetError::Transport(
                                    "stream chunk request id mismatch".to_owned(),
                                ));
                            }
                            if chunk.delta.is_empty() {
                                return Err(NetError::Transport(
                                    "empty stream chunk delta".to_owned(),
                                ));
                            }
                            let total = assembled.len().checked_add(chunk.delta.len()).ok_or_else(
                                || NetError::Transport("streamed output size overflow".to_owned()),
                            )?;
                            if total > MAX_OUTPUT_BYTES {
                                return Err(NetError::Transport(format!(
                                    "streamed output exceeds {MAX_OUTPUT_BYTES} bytes"
                                )));
                            }
                            assembled.push_str(&chunk.delta);
                            if deltas.send(chunk.delta).await.is_err() {
                                return Err(NetError::Transport(
                                    "stream consumer disconnected".to_owned(),
                                ));
                            }
                        }
                        WireBody::Response(response) => {
                            if response.request_id != request_id {
                                return Err(NetError::Transport(
                                    "inference response request id mismatch".to_owned(),
                                ));
                            }
                            if assembled != response.output {
                                return Err(NetError::Transport(
                                    "streamed chunks do not match final output".to_owned(),
                                ));
                            }
                            return Ok(*response);
                        }
                        WireBody::Error(remote) => return Err(NetError::Remote(remote)),
                        WireBody::Request(_) => {
                            return Err(NetError::Transport(
                                "unexpected frame in streaming inference response".to_owned(),
                            ));
                        }
                    }
                }
            };
        let outcome = tokio::time::timeout(self.config.infer_timeout, work).await;
        connection.close(0u32.into(), b"done");
        match outcome {
            Ok(result) => result,
            Err(_) => Err(NetError::Transport(format!(
                "inference request timed out after {:?}",
                self.config.infer_timeout
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EndpointOptions;

    #[test]
    fn wire_io_errors_map_to_transport_and_decode_errors_to_wire() {
        let io = WireError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "reset",
        ));
        assert!(matches!(map_wire_io_to_net(io), NetError::Transport(_)));
        assert!(matches!(
            map_wire_io_to_net(WireError::UnexpectedEof),
            NetError::Wire(WireError::UnexpectedEof)
        ));
    }

    #[tokio::test]
    async fn directory_without_peers_reports_transport_error() {
        let config = IrohClientConfig {
            endpoint: EndpointOptions {
                bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
                ..EndpointOptions::offline_direct()
            },
            ..Default::default()
        };
        let secret = SecretKey::from_bytes(&[31u8; 32]);
        let client = IrohClient::bind(secret, config, Vec::new())
            .await
            .expect("bind client");
        assert!(matches!(
            client.manifests().await,
            Err(NetError::Transport(message)) if message.contains("no bootstrap peers")
        ));
        client.close().await;
    }
}
