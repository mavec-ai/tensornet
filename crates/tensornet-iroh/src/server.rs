//! iroh server node: serves signed node manifests and inference over QUIC.

use std::sync::{Arc, Mutex};

use iroh::endpoint::{Connection, SendStream};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey};
use tensornet_core::{NodeId, RequestId};
use tensornet_net::{
    DirectoryCache, DirectoryView, MAX_CHUNK_BYTES, MAX_DIRECTORY_REVOCATIONS, ManifestSource,
    NetError, NodeService, ObserveOutcome, RemoteError, RemoteErrorCode, STREAM_CHANNEL_CAPACITY,
    SignedNodeManifest, SignedRevocation, StreamChunk, WireBody, WireFrame, read_frame,
    split_text_chunks, unix_ms_now, write_frame,
};
use tokio::sync::mpsc;

use crate::directory::{
    DirectoryMessage, DirectoryMessageV2, MAX_MANIFESTS_PER_RESPONSE, encode_directory_frame,
    encode_directory_v2_frame, pack_directory_view, read_directory_frame, read_directory_v2_frame,
    write_directory_frame, write_directory_v2_frame,
};
use crate::endpoint::{IrohServerConfig, bind_endpoint};
use crate::limiter::Limiter;
use crate::{ALPN_DIRECTORY, ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_STREAM, IrohError};

const APP_CLOSE_PROTOCOL_ERROR: u32 = 1;
const APP_CLOSE_IO_TIMEOUT: u32 = 2;

struct NodeState {
    node_id: NodeId,
    service: Arc<dyn NodeService>,
    manifests: Arc<dyn ManifestSource>,
    directory: Mutex<DirectoryCache>,
    limiter: Arc<Limiter>,
    config: IrohServerConfig,
}

/// Validates that a manifest source output is safe to serve: bounded count,
/// every manifest structurally valid, correctly signed and currently valid,
/// and containing this node's own manifest (so endpoint id == manifest node id).
fn validate_served_manifests(
    manifests: Vec<SignedNodeManifest>,
    own_node_id: NodeId,
) -> Result<Vec<SignedNodeManifest>, IrohError> {
    if manifests.len() > MAX_MANIFESTS_PER_RESPONSE {
        return Err(IrohError::Manifest(format!(
            "manifest source returned {} manifests (max {MAX_MANIFESTS_PER_RESPONSE})",
            manifests.len()
        )));
    }
    let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
    let mut own_present = false;
    for manifest in &manifests {
        manifest.verify_at(now).map_err(|err| {
            IrohError::Manifest(format!("manifest source returned invalid manifest: {err}"))
        })?;
        if manifest.manifest.node_id == own_node_id {
            own_present = true;
        }
    }
    if !own_present {
        return Err(IrohError::Manifest(
            "manifest source must include a valid manifest for this node's own identity".to_owned(),
        ));
    }
    Ok(manifests)
}

fn build_initial_cache(
    manifests: Vec<SignedNodeManifest>,
    revocations: Vec<SignedRevocation>,
    node_id: NodeId,
    now: u64,
) -> Result<DirectoryCache, IrohError> {
    if revocations.len() > MAX_DIRECTORY_REVOCATIONS {
        return Err(IrohError::Revocation(format!(
            "too many initial revocations ({}, max {MAX_DIRECTORY_REVOCATIONS})",
            revocations.len()
        )));
    }
    let mut cache = DirectoryCache::new();
    cache.pin_node(node_id);
    for revocation in revocations {
        match cache.observe_revocation(revocation, now) {
            Ok(
                ObserveOutcome::Accepted
                | ObserveOutcome::Updated
                | ObserveOutcome::Unchanged
                | ObserveOutcome::Stale
                | ObserveOutcome::Revoked,
            ) => {}
            Ok(ObserveOutcome::CapacityReached) => {
                return Err(IrohError::Revocation("revocation cache is full".to_owned()));
            }
            Err(err) => return Err(IrohError::Revocation(err.to_string())),
        }
    }
    if cache.is_revoked(node_id) {
        return Err(IrohError::Revocation(
            "cannot start a node whose own identity is revoked".to_owned(),
        ));
    }
    for manifest in manifests {
        cache
            .observe_manifest(manifest, now)
            .map_err(|err| IrohError::Manifest(err.to_string()))?;
    }
    if !cache
        .manifests_at(now)
        .iter()
        .any(|manifest| manifest.manifest.node_id == node_id)
    {
        return Err(IrohError::Config(
            "endpoint identity does not have a valid own manifest".to_owned(),
        ));
    }
    Ok(cache)
}

impl NodeState {
    fn with_directory<R>(&self, observe: impl FnOnce(&mut DirectoryCache) -> R) -> R {
        let mut guard = self
            .directory
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        observe(&mut guard)
    }

    fn own_identity_revoked(&self) -> bool {
        self.with_directory(|cache| cache.is_revoked(self.node_id))
    }

    async fn fresh_source_manifests(&self) -> Result<Vec<SignedNodeManifest>, String> {
        let fetched =
            tokio::time::timeout(self.config.io_timeout, self.manifests.manifests()).await;
        match fetched {
            Ok(Ok(manifests)) => validate_served_manifests(manifests, self.node_id)
                .map_err(|err| format!("manifest source error: {err}")),
            Ok(Err(err)) => Err(format!("manifest source error: {err}")),
            Err(_) => Err("manifest source timed out".to_owned()),
        }
    }

    async fn finish_connection(&self, connection: &Connection) {
        if tokio::time::timeout(self.config.close_grace, connection.closed())
            .await
            .is_err()
        {
            connection.close(0u32.into(), b"done");
        }
    }

    fn revoked_error(&self, request_id: RequestId) -> WireFrame {
        WireFrame::new(WireBody::Error(RemoteError::new(
            Some(request_id),
            RemoteErrorCode::HandlerFailed,
            "node identity is revoked",
        )))
    }

    async fn handle_infer(&self, connection: Connection) {
        let remote_node = NodeId::new(*connection.remote_id().as_bytes());
        let (mut send, mut recv) =
            match tokio::time::timeout(self.config.io_timeout, connection.accept_bi()).await {
                Ok(Ok(streams)) => streams,
                Ok(Err(_)) => {
                    connection.close(0u32.into(), b"done");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            };
        let frame = match tokio::time::timeout(self.config.io_timeout, read_frame(&mut recv)).await
        {
            Ok(Ok(Some(frame))) => frame,
            _ => {
                connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                return;
            }
        };
        let response = match frame.body {
            WireBody::Request(request) => {
                let request_id = request.request_id.clone();
                if self.own_identity_revoked() {
                    self.revoked_error(request_id)
                } else {
                    match self.limiter.try_acquire(remote_node) {
                        None => WireFrame::new(WireBody::Error(RemoteError::new(
                            Some(request_id),
                            RemoteErrorCode::Overloaded,
                            "too many in-flight requests",
                        ))),
                        Some(_permit) => {
                            let outcome = tokio::time::timeout(
                                self.config.request_timeout,
                                self.service.infer(request),
                            )
                            .await;
                            match outcome {
                                Ok(Ok(response)) => {
                                    WireFrame::new(WireBody::Response(Box::new(response)))
                                }
                                Ok(Err(NetError::Handler(message))) => {
                                    WireFrame::new(WireBody::Error(RemoteError::new(
                                        Some(request_id),
                                        RemoteErrorCode::HandlerFailed,
                                        message,
                                    )))
                                }
                                Ok(Err(other)) => {
                                    WireFrame::new(WireBody::Error(RemoteError::new(
                                        Some(request_id),
                                        RemoteErrorCode::Internal,
                                        other.to_string(),
                                    )))
                                }
                                Err(_) => WireFrame::new(WireBody::Error(RemoteError::new(
                                    Some(request_id),
                                    RemoteErrorCode::GenerationFailed,
                                    "inference request timed out",
                                ))),
                            }
                        }
                    }
                }
            }
            _ => WireFrame::new(WireBody::Error(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "expected an inference request frame",
            ))),
        };

        if !matches!(
            tokio::time::timeout(self.config.io_timeout, write_frame(&mut send, &response)).await,
            Ok(Ok(()))
        ) {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"write failed");
            return;
        }
        if send.finish().is_err() {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"finish failed");
            return;
        }
        self.finish_connection(&connection).await;
    }

    async fn write_stream_terminal(
        &self,
        connection: &Connection,
        mut send: SendStream,
        response: &WireFrame,
    ) -> bool {
        if !matches!(
            tokio::time::timeout(self.config.io_timeout, write_frame(&mut send, response)).await,
            Ok(Ok(()))
        ) {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"write failed");
            return false;
        }
        if send.finish().is_err() {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"finish failed");
            return false;
        }
        true
    }

    async fn handle_infer_stream(&self, connection: Connection) {
        let remote_node = NodeId::new(*connection.remote_id().as_bytes());
        let (send, mut recv) =
            match tokio::time::timeout(self.config.io_timeout, connection.accept_bi()).await {
                Ok(Ok(streams)) => streams,
                Ok(Err(_)) => {
                    connection.close(0u32.into(), b"done");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            };
        let frame = match tokio::time::timeout(self.config.io_timeout, read_frame(&mut recv)).await
        {
            Ok(Ok(Some(frame))) => frame,
            _ => {
                connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                return;
            }
        };
        let request = match frame.body {
            WireBody::Request(request) => request,
            _ => {
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected an inference request frame",
                )));
                if self
                    .write_stream_terminal(&connection, send, &response)
                    .await
                {
                    self.finish_connection(&connection).await;
                }
                return;
            }
        };
        let request_id = request.request_id.clone();
        if self.own_identity_revoked() {
            let response = self.revoked_error(request_id);
            if self
                .write_stream_terminal(&connection, send, &response)
                .await
            {
                self.finish_connection(&connection).await;
            }
            return;
        }
        let Some(permit) = self.limiter.try_acquire(remote_node) else {
            let response = WireFrame::new(WireBody::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::Overloaded,
                "too many in-flight requests",
            )));
            if self
                .write_stream_terminal(&connection, send, &response)
                .await
            {
                self.finish_connection(&connection).await;
            }
            return;
        };

        let (delta_tx, mut delta_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let write_request_id = request_id.clone();
        let io_timeout = self.config.io_timeout;
        let writer_connection = connection.clone();
        let writer = tokio::spawn(async move {
            let mut send = send;
            loop {
                let next = tokio::select! {
                    biased;
                    _ = writer_connection.closed() => return None,
                    delta = delta_rx.recv() => delta,
                };
                let Some(delta) = next else {
                    break;
                };
                if delta.is_empty() {
                    continue;
                }
                for piece in split_text_chunks(&delta, MAX_CHUNK_BYTES) {
                    let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: write_request_id.clone(),
                        delta: piece.to_owned(),
                    }));
                    if !matches!(
                        tokio::time::timeout(io_timeout, write_frame(&mut send, &chunk)).await,
                        Ok(Ok(()))
                    ) {
                        return None;
                    }
                }
            }
            Some(send)
        });
        let outcome = tokio::time::timeout(
            self.config.request_timeout,
            self.service.infer_stream(request, delta_tx),
        )
        .await;
        let Some(send) = writer.await.ok().flatten() else {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"stream write failed");
            return;
        };
        let terminal = match outcome {
            Ok(Ok(response)) => WireFrame::new(WireBody::Response(Box::new(response))),
            Ok(Err(NetError::Handler(message))) => WireFrame::new(WireBody::Error(
                RemoteError::new(Some(request_id), RemoteErrorCode::HandlerFailed, message),
            )),
            Ok(Err(other)) => WireFrame::new(WireBody::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::Internal,
                other.to_string(),
            ))),
            Err(_) => WireFrame::new(WireBody::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::GenerationFailed,
                "inference request timed out",
            ))),
        };
        let written = self
            .write_stream_terminal(&connection, send, &terminal)
            .await;
        drop(permit);
        if written {
            self.finish_connection(&connection).await;
        }
    }

    async fn directory_v1_response(&self) -> DirectoryMessage {
        let manifests = match self.fresh_source_manifests().await {
            Ok(manifests) => manifests,
            Err(message) => {
                return DirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    message,
                ));
            }
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return DirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("manifest source error: {err}"),
                ));
            }
        };
        let (view, own_revoked) = self.with_directory(|cache| {
            for manifest in manifests {
                let _ = cache.observe_manifest(manifest, now);
            }
            (cache.directory_view_at(now), cache.is_revoked(self.node_id))
        });
        if own_revoked {
            return DirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "node identity is revoked",
            ));
        }
        if !view
            .manifests
            .iter()
            .any(|manifest| manifest.manifest.node_id == self.node_id)
        {
            return DirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "own manifest unavailable".to_owned(),
            ));
        }
        let packed = match pack_directory_view(view, Some(self.node_id), |candidate| {
            encode_directory_frame(&DirectoryMessage::ManifestResponse(
                candidate.manifests.clone(),
            ))
            .map(|_| ())
        }) {
            Ok(packed) => packed,
            Err(err) => {
                return DirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("manifest response packing failed: {err}"),
                ));
            }
        };
        DirectoryMessage::ManifestResponse(packed.manifests)
    }

    async fn directory_v2_response(&self, offers: DirectoryView) -> DirectoryMessageV2 {
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return DirectoryMessageV2::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        self.with_directory(|cache| cache.merge_records(offers, now));
        let manifests = match self.fresh_source_manifests().await {
            Ok(manifests) => manifests,
            Err(message) => {
                return DirectoryMessageV2::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    message,
                ));
            }
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return DirectoryMessageV2::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        let (view, own_revoked) = self.with_directory(|cache| {
            for manifest in manifests {
                let _ = cache.observe_manifest(manifest, now);
            }
            (cache.directory_view_at(now), cache.is_revoked(self.node_id))
        });
        let own_record_present = if own_revoked {
            view.revocations
                .iter()
                .any(|revocation| revocation.revocation.node_id == self.node_id)
        } else {
            view.manifests
                .iter()
                .any(|manifest| manifest.manifest.node_id == self.node_id)
        };
        if !own_record_present {
            return DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "own directory record unavailable".to_owned(),
            ));
        }
        match pack_directory_view(view, Some(self.node_id), |candidate| {
            encode_directory_v2_frame(&DirectoryMessageV2::SyncResponse(candidate.clone()))
                .map(|_| ())
        }) {
            Ok(packed) => DirectoryMessageV2::SyncResponse(packed),
            Err(err) => DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                format!("directory response packing failed: {err}"),
            )),
        }
    }

    async fn handle_directory(&self, connection: Connection) {
        let (mut send, mut recv) =
            match tokio::time::timeout(self.config.io_timeout, connection.accept_bi()).await {
                Ok(Ok(streams)) => streams,
                Ok(Err(_)) => {
                    connection.close(0u32.into(), b"done");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            };
        let message =
            match tokio::time::timeout(self.config.io_timeout, read_directory_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(message))) => message,
                _ => {
                    connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                    return;
                }
            };
        let response = match message {
            DirectoryMessage::ManifestRequest => self.directory_v1_response().await,
            _ => DirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "expected a manifest request",
            )),
        };
        if !matches!(
            tokio::time::timeout(
                self.config.io_timeout,
                write_directory_frame(&mut send, &response)
            )
            .await,
            Ok(Ok(()))
        ) {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"write failed");
            return;
        }
        if send.finish().is_err() {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"finish failed");
            return;
        }
        self.finish_connection(&connection).await;
    }

    async fn handle_directory_v2(&self, connection: Connection) {
        let (mut send, mut recv) =
            match tokio::time::timeout(self.config.io_timeout, connection.accept_bi()).await {
                Ok(Ok(streams)) => streams,
                Ok(Err(_)) => {
                    connection.close(0u32.into(), b"done");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            };
        let message =
            match tokio::time::timeout(self.config.io_timeout, read_directory_v2_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(message))) => message,
                _ => {
                    connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                    return;
                }
            };
        let response = match message {
            DirectoryMessageV2::SyncRequest(offers) => self.directory_v2_response(offers).await,
            _ => DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "expected a directory sync request",
            )),
        };
        if !matches!(
            tokio::time::timeout(
                self.config.io_timeout,
                write_directory_v2_frame(&mut send, &response)
            )
            .await,
            Ok(Ok(()))
        ) {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"write failed");
            return;
        }
        if send.finish().is_err() {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"finish failed");
            return;
        }
        self.finish_connection(&connection).await;
    }
}

struct InferHandler {
    state: Arc<NodeState>,
}

impl std::fmt::Debug for InferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InferHandler")
    }
}

impl ProtocolHandler for InferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.state.handle_infer(connection).await;
        Ok(())
    }
}

struct StreamInferHandler {
    state: Arc<NodeState>,
}

impl std::fmt::Debug for StreamInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StreamInferHandler")
    }
}

impl ProtocolHandler for StreamInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.state.handle_infer_stream(connection).await;
        Ok(())
    }
}

struct DirectoryHandler {
    state: Arc<NodeState>,
}

impl std::fmt::Debug for DirectoryHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DirectoryHandler")
    }
}

impl ProtocolHandler for DirectoryHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.state.handle_directory(connection).await;
        Ok(())
    }
}

struct DirectoryV2Handler {
    state: Arc<NodeState>,
}

impl std::fmt::Debug for DirectoryV2Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DirectoryV2Handler")
    }
}

impl ProtocolHandler for DirectoryV2Handler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.state.handle_directory_v2(connection).await;
        Ok(())
    }
}

/// A running iroh server node serving signed manifests and inference.
pub struct IrohNode {
    endpoint: Endpoint,
    router: Router,
    node_id: NodeId,
}

impl IrohNode {
    /// Binds an iroh endpoint with `secret_key`, validates that `manifests`
    /// includes a currently valid manifest signed by that same identity, and
    /// starts serving `service` plus manifest requests.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Config`] for invalid config or a manifest/identity
    /// mismatch, or bind/manifest errors.
    pub async fn start(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
    ) -> Result<Self, IrohError> {
        Self::start_with_revocations(secret_key, config, service, manifests, Vec::new()).await
    }

    /// Like [`Self::start`], additionally seeding the directory cache with
    /// signed revocations (for example from CLI `--revocation` tokens).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::start`], plus
    /// [`IrohError::Revocation`] for invalid/future/over-capacity revocations
    /// or if the node's own identity is revoked in the initial list.
    pub async fn start_with_revocations(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        revocations: Vec<SignedRevocation>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let endpoint_id = secret_key.public();
        let node_id = NodeId::new(*endpoint_id.as_bytes());
        let endpoint = bind_endpoint(secret_key, &config.endpoint).await?;

        let initial = tokio::time::timeout(config.io_timeout, manifests.manifests()).await;
        let initial = match initial {
            Ok(Ok(manifests)) => manifests,
            Ok(Err(err)) => {
                endpoint.close().await;
                return Err(IrohError::Manifest(err.to_string()));
            }
            Err(_) => {
                endpoint.close().await;
                return Err(IrohError::Config(
                    "manifest source timed out during startup".to_owned(),
                ));
            }
        };
        let initial = match validate_served_manifests(initial, node_id) {
            Ok(manifests) => manifests,
            Err(err) => {
                endpoint.close().await;
                return Err(IrohError::Config(format!(
                    "endpoint identity does not match served manifests: {err}"
                )));
            }
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                endpoint.close().await;
                return Err(IrohError::Manifest(err.to_string()));
            }
        };
        let cache = match build_initial_cache(initial, revocations, node_id, now) {
            Ok(cache) => cache,
            Err(err) => {
                endpoint.close().await;
                return Err(err);
            }
        };

        let limiter = Arc::new(Limiter::new(
            config.max_in_flight_requests,
            config.max_in_flight_per_peer,
        )?);
        let state = Arc::new(NodeState {
            node_id,
            service,
            manifests,
            directory: Mutex::new(cache),
            limiter,
            config,
        });
        let router = Router::builder(endpoint.clone())
            .accept(
                ALPN_INFERENCE,
                InferHandler {
                    state: Arc::clone(&state),
                },
            )
            .accept(
                ALPN_INFERENCE_STREAM,
                StreamInferHandler {
                    state: Arc::clone(&state),
                },
            )
            .accept(
                ALPN_DIRECTORY_V2,
                DirectoryV2Handler {
                    state: Arc::clone(&state),
                },
            )
            .accept(ALPN_DIRECTORY, DirectoryHandler { state })
            .spawn();
        Ok(Self {
            endpoint,
            router,
            node_id,
        })
    }

    /// TensorNet node id (`EndpointId` bytes as a `NodeId`).
    #[must_use]
    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    /// iroh endpoint id (same bytes as [`Self::node_id`]).
    #[must_use]
    pub fn endpoint_id(&self) -> EndpointId {
        self.endpoint.id()
    }

    /// Current endpoint address (id + direct/relay addresses).
    #[must_use]
    pub fn addr(&self) -> EndpointAddr {
        self.endpoint.addr()
    }

    /// Underlying endpoint (for sharing with a client or tests).
    #[must_use]
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// Shuts down the router and closes the endpoint.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Io`] if the router task failed.
    pub async fn shutdown(self) -> Result<(), IrohError> {
        self.router
            .shutdown()
            .await
            .map_err(|err| IrohError::Io(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iroh::RelayMode;
    use tensornet_core::ChatMessage;
    use tensornet_crypto::Identity;
    use tensornet_engine::MockEngine;
    use tensornet_net::{InferRequest, InferResponse};
    use tensornet_node::Worker;

    use crate::EndpointOptions;

    struct EchoService;

    #[async_trait::async_trait]
    impl NodeService for EchoService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            Err(NetError::Handler(format!("unused {}", request.request_id)))
        }
    }

    struct StaticSource(Vec<SignedNodeManifest>);

    #[async_trait::async_trait]
    impl ManifestSource for StaticSource {
        async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
            Ok(self.0.clone())
        }
    }

    fn offline_config() -> IrohServerConfig {
        let offline = EndpointOptions {
            bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
            ..EndpointOptions::offline_direct()
        };
        assert!(matches!(offline.relay_mode, RelayMode::Disabled));
        IrohServerConfig {
            endpoint: offline,
            io_timeout: std::time::Duration::from_secs(2),
            close_grace: std::time::Duration::from_millis(200),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn start_rejects_key_manifest_mismatch() {
        let worker_identity = Arc::new(Identity::from_seed([21u8; 32]));
        let other_secret = SecretKey::from_bytes(&[22u8; 32]);
        let engine: Arc<dyn tensornet_engine::Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            worker_identity,
            engine,
            tensornet_core::DeviceProfile {
                kind: tensornet_core::DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        ));
        let error = IrohNode::start(other_secret, offline_config(), worker.clone(), worker)
            .await
            .err()
            .expect("mismatched key must fail");
        assert!(matches!(error, IrohError::Config(_)), "got {error:?}");
    }

    #[tokio::test]
    async fn start_validates_manifest_source_and_binds_identity() {
        let seed = [23u8; 32];
        let identity = Arc::new(Identity::from_seed(seed));
        let secret = SecretKey::from_bytes(&seed);
        let engine: Arc<dyn tensornet_engine::Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&identity),
            engine,
            tensornet_core::DeviceProfile {
                kind: tensornet_core::DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        ));
        let node = IrohNode::start(secret, offline_config(), worker.clone(), worker)
            .await
            .expect("start node");
        assert_eq!(node.node_id(), identity.node_id());
        assert_eq!(node.endpoint_id().as_bytes(), identity.node_id().as_bytes());
        assert!(!node.addr().addrs.is_empty());
        node.shutdown().await.expect("shutdown");

        let bad_id = Identity::from_seed([24u8; 32]);
        let wrong_source = Arc::new(StaticSource(vec![
            tensornet_net::SignedNodeManifest::sign(
                &bad_id,
                tensornet_net::NodeManifest {
                    schema: tensornet_net::MANIFEST_SCHEMA_V1,
                    node_id: bad_id.node_id(),
                    device: tensornet_core::DeviceProfile {
                        kind: tensornet_core::DeviceKind::Cpu,
                        memory_mb: 4_096,
                        reserve_mb: 1_024,
                    },
                    models: vec![tensornet_engine::mock_model()],
                    engine_digest: [1u8; 32],
                    issued_unix_ms: unix_ms_now().expect("clock"),
                    expires_unix_ms: unix_ms_now().expect("clock") + 60_000,
                },
            )
            .expect("sign wrong manifest"),
        ]));
        let error = IrohNode::start(
            SecretKey::from_bytes(&[25u8; 32]),
            offline_config(),
            Arc::new(EchoService),
            wrong_source,
        )
        .await
        .err()
        .expect("missing own manifest must fail");
        assert!(matches!(error, IrohError::Config(_)), "got {error:?}");

        // Keep request type referenced for clarity of imports.
        let _ = ChatMessage::new("user", "hi");
    }
}
