//! iroh client implementing `Directory` and `NodeTransport`.

use std::collections::BTreeMap;
use std::sync::{Mutex, RwLock};

use async_trait::async_trait;
use futures_util::stream::{FuturesUnordered, StreamExt};
use iroh::endpoint::Connection;
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey};
use tensornet_core::NodeId;
use tensornet_net::{
    DeltaSender, Directory, DirectoryCache, DirectoryView, InferRequest, InferResponse,
    MAX_OUTPUT_BYTES, NetError, NodeTransport, ObserveOutcome, SignedNodeManifest,
    SignedRevocation, WireBody, WireError, WireFrame, read_frame, unix_ms_now, write_frame,
};

use crate::directory::{
    DirectoryMessage, DirectoryMessageV2, MAX_MANIFESTS_PER_RESPONSE, encode_directory_v2_frame,
    pack_directory_view, read_directory_frame, read_directory_v2_frame, write_directory_frame,
    write_directory_v2_frame,
};
use crate::endpoint::{IrohClientConfig, bind_endpoint};
use crate::{ALPN_DIRECTORY, ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_STREAM, IrohError};

/// An iroh-backed directory and inference transport for a TensorNet coordinator.
///
/// The client's `peers` map is both the bootstrap directory set (queried by
/// [`Directory::manifests`]/[`Directory::directory_view`]) and the dial
/// address book (used by [`NodeTransport::infer`]); [`Self::add_peer`] updates
/// both. A bounded [`DirectoryCache`] persists freshness and revocation state
/// across directory queries.
pub struct IrohClient {
    endpoint: Endpoint,
    config: IrohClientConfig,
    peers: RwLock<BTreeMap<NodeId, EndpointAddr>>,
    directory: Mutex<DirectoryCache>,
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

fn lock_directory(directory: &Mutex<DirectoryCache>) -> std::sync::MutexGuard<'_, DirectoryCache> {
    directory
        .lock()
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
            directory: Mutex::new(DirectoryCache::new()),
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

    /// Verifies and seeds a signed revocation into the client directory cache.
    ///
    /// Seeded revocations are excluded from directory views, refused as
    /// inference targets, and offered to peers during v2 directory sync.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Revocation`] when the revocation is invalid,
    /// future-dated, has a bad signature, or the revocation cache is full.
    pub fn add_revocation(&self, revocation: SignedRevocation) -> Result<(), IrohError> {
        let now = unix_ms_now().map_err(|err| IrohError::Revocation(err.to_string()))?;
        match lock_directory(&self.directory).observe_revocation(revocation, now) {
            Ok(ObserveOutcome::CapacityReached) => {
                Err(IrohError::Revocation("revocation cache is full".to_owned()))
            }
            Ok(_) => Ok(()),
            Err(err) => Err(IrohError::Revocation(err.to_string())),
        }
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

    async fn sync_v2_on_connection(
        &self,
        connection: Connection,
        bootstrap_node: NodeId,
    ) -> Result<(), IrohError> {
        let work = async {
            let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
            let offers = {
                let cache = lock_directory(&self.directory);
                cache.directory_view_at(now)
            };
            let offers = pack_directory_view(offers, None, |candidate| {
                encode_directory_v2_frame(&DirectoryMessageV2::SyncRequest(candidate.clone()))
                    .map(|_| ())
            })
            .map_err(|err| {
                IrohError::Protocol(format!("could not pack directory sync request: {err}"))
            })?;
            let (mut send, mut recv) = connection
                .open_bi()
                .await
                .map_err(|err| IrohError::Io(format!("open directory stream failed: {err}")))?;
            write_directory_v2_frame(&mut send, &DirectoryMessageV2::SyncRequest(offers))
                .await
                .map_err(map_directory_wire)?;
            send.finish()
                .map_err(|err| IrohError::Io(format!("finish directory stream failed: {err}")))?;
            let message = read_directory_v2_frame(&mut recv)
                .await
                .map_err(map_directory_wire)?;
            match message {
                Some(DirectoryMessageV2::SyncResponse(view)) => {
                    let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
                    let own_manifest = view.manifests.iter().any(|manifest| {
                        manifest.manifest.node_id == bootstrap_node
                            && manifest.verify_at(now).is_ok()
                    });
                    let own_revocation = view.revocations.iter().any(|revocation| {
                        revocation.revocation.node_id == bootstrap_node
                            && revocation.verify_at(now).is_ok()
                    });
                    if !own_manifest && !own_revocation {
                        return Err(IrohError::Protocol(
                            "bootstrap response did not include its own valid signed manifest or revocation"
                                .to_owned(),
                        ));
                    }
                    lock_directory(&self.directory).merge_records(view, now);
                    Ok(())
                }
                Some(DirectoryMessageV2::Error(remote)) => Err(IrohError::Remote(remote)),
                Some(DirectoryMessageV2::SyncRequest(_)) => Err(IrohError::Protocol(
                    "peer answered a directory sync request with a directory sync request"
                        .to_owned(),
                )),
                None => Err(IrohError::Protocol(
                    "connection closed before directory sync response".to_owned(),
                )),
            }
        };
        let outcome = tokio::time::timeout(self.config.manifest_timeout, work).await;
        connection.close(0u32.into(), b"done");
        match outcome {
            Ok(result) => result,
            Err(_) => Err(IrohError::Timeout(format!(
                "directory sync timed out after {:?}",
                self.config.manifest_timeout
            ))),
        }
    }

    async fn sync_v1_from(&self, bootstrap: &EndpointAddr) -> Result<(), IrohError> {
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
            let mut cache = lock_directory(&self.directory);
            if cache.is_revoked(bootstrap_node) {
                return Err(IrohError::Protocol(
                    "bootstrap node identity is revoked".to_owned(),
                ));
            }
            let own_valid = manifests.iter().any(|manifest| {
                manifest.manifest.node_id == bootstrap_node && manifest.verify_at(now).is_ok()
            });
            if !own_valid {
                return Err(IrohError::Protocol(
                    "bootstrap response did not include its own valid signed manifest".to_owned(),
                ));
            }
            for manifest in manifests {
                let _ = cache.observe_manifest(manifest, now);
            }
            Ok(())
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

    async fn fetch_directory_from(&self, bootstrap: &EndpointAddr) -> Result<(), IrohError> {
        let bootstrap_node = NodeId::new(*bootstrap.id.as_bytes());
        match self.connect_peer(bootstrap, ALPN_DIRECTORY_V2).await {
            Ok(connection) => self.sync_v2_on_connection(connection, bootstrap_node).await,
            Err(v2_error) => match self.sync_v1_from(bootstrap).await {
                Ok(()) => Ok(()),
                Err(v1_error) => Err(IrohError::Connect(format!(
                    "v2 directory: {v2_error}; v1 fallback: {v1_error}"
                ))),
            },
        }
    }
}

#[async_trait]
impl Directory for IrohClient {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        Ok(self.directory_view().await?.manifests)
    }

    async fn directory_view(&self) -> Result<DirectoryView, NetError> {
        let peers: Vec<EndpointAddr> = lock_peers(&self.peers).values().cloned().collect();
        if peers.is_empty() {
            return Err(NetError::Transport(
                "no bootstrap peers configured".to_owned(),
            ));
        }
        let mut pending = FuturesUnordered::new();
        for addr in &peers {
            pending.push(self.fetch_directory_from(addr));
        }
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
                Ok(()) => {
                    successes += 1;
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
        let now = unix_ms_now().map_err(NetError::InvalidManifest)?;
        let cache = lock_directory(&self.directory);
        Ok(cache.directory_view_at(now))
    }
}

#[async_trait]
impl NodeTransport for IrohClient {
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError> {
        if lock_directory(&self.directory).is_revoked(node) {
            return Err(NetError::Transport("node identity is revoked".to_owned()));
        }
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
        if lock_directory(&self.directory).is_revoked(node) {
            return Err(NetError::Transport("node identity is revoked".to_owned()));
        }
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
