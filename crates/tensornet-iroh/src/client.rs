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
    MAX_OUTPUT_BYTES, MeshDelegation, MeshDirectoryCache, NetError, NodeTransport, ObserveOutcome,
    SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest, SignedRevocation, WireBody,
    WireError, WireFrame, canonicalize_mesh_revocations, read_frame, unix_ms_now, write_frame,
};

use crate::directory::{
    DirectoryMessage, DirectoryMessageV2, MAX_MANIFESTS_PER_RESPONSE, encode_directory_v2_frame,
    pack_directory_view, read_directory_frame, read_directory_v2_frame, write_directory_frame,
    write_directory_v2_frame,
};
use crate::endpoint::{IrohClientConfig, MESH_ALPNS, bind_endpoint, bind_endpoint_with_alpns};
use crate::mesh::{
    MeshAuth, MeshCacheHandle, MeshDirectoryMessage, MeshSyncRequest, encode_mesh_directory_frame,
    pack_mesh_view, read_mesh_directory_frame, write_mesh_auth_frame, write_mesh_directory_frame,
};
use crate::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_MESH, ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_MESH,
    ALPN_INFERENCE_STREAM, ALPN_INFERENCE_STREAM_MESH, IrohError,
};

/// Configuration for a private-mesh client.
#[derive(Clone, Debug)]
pub struct MeshClientConfig {
    pub delegation: MeshDelegation,
    pub initial_revocations: Vec<SignedMeshRevocation>,
}

struct MeshClientState {
    delegation: MeshDelegation,
    invite: SignedMeshInvite,
    cache: MeshCacheHandle,
}

fn mesh_own_membership_valid_locked(
    mesh: &MeshClientState,
    cache: &MeshDirectoryCache,
    now: u64,
) -> bool {
    mesh.invite.verify_at(now).is_ok()
        && !cache.is_revoked(mesh.invite.invitee(), mesh.invite.nonce())
}

fn mesh_own_membership_valid(mesh: &MeshClientState, now: u64) -> bool {
    let cache = mesh.cache.lock();
    mesh_own_membership_valid_locked(mesh, &cache, now)
}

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
    mesh: Option<MeshClientState>,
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
            mesh: None,
        })
    }

    /// Binds a private-mesh client with a fresh private pinned mesh cache.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::bind_mesh_with_cache`].
    pub async fn bind_mesh(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        mesh: MeshClientConfig,
    ) -> Result<Self, IrohError> {
        let mesh_id = mesh.delegation.invite.mesh_id();
        let cache = MeshCacheHandle::new(mesh_id);
        Self::bind_mesh_with_cache(secret_key, config, bootstraps, mesh, cache).await
    }

    /// Binds a private-mesh client sharing `cache` with a mesh node (for
    /// example via [`crate::IrohNode::mesh_cache_handle`]).
    ///
    /// The delegation must verify at the current time and bind
    /// `delegation.delegate` to this client endpoint's node id. Initial mesh
    /// revocations must belong to the same mesh, verify, and canonicalize to
    /// at most [`tensornet_net::MAX_MESH_REVOCATIONS`] distinct subjects. The
    /// cache must be for the same mesh and pinned to the delegation's invitee
    /// and invite nonce (an empty cache is pinned automatically).
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Mesh`] for invalid/expired delegation, mismatched
    /// endpoint/cache/mesh, invalid or over-capacity revocations, or revoked
    /// own membership; bind/config errors otherwise.
    pub async fn bind_mesh_with_cache(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        mesh: MeshClientConfig,
        cache: MeshCacheHandle,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let endpoint_id = secret_key.public();
        let client_node = NodeId::new(*endpoint_id.as_bytes());
        if mesh.delegation.delegate != client_node {
            return Err(IrohError::Mesh(format!(
                "mesh delegation delegate {} does not match client endpoint id {client_node}",
                mesh.delegation.delegate
            )));
        }
        let now = unix_ms_now().map_err(|err| IrohError::Mesh(err.to_string()))?;
        mesh.delegation
            .validate_structure()
            .map_err(|err| IrohError::Mesh(format!("invalid mesh delegation: {err}")))?;
        mesh.delegation
            .verify_at(now)
            .map_err(|err| IrohError::Mesh(format!("invalid mesh delegation: {err}")))?;
        let invite = mesh.delegation.invite.clone();
        let mesh_id = invite.mesh_id();
        let canonical = canonicalize_mesh_revocations(mesh.initial_revocations, mesh_id, now)
            .map_err(|err| IrohError::Mesh(format!("invalid initial mesh revocation: {err}")))?;
        {
            let mut guard = cache.lock();
            if guard.mesh_id() != mesh_id {
                return Err(IrohError::Mesh(
                    "mesh cache does not match the delegation mesh".to_owned(),
                ));
            }
            let expected_pin = (invite.invitee(), invite.nonce());
            match guard.pinned_self() {
                Some(existing) if existing == expected_pin => {}
                Some(_) => {
                    return Err(IrohError::Mesh(
                        "mesh cache is pinned to a different node or invite".to_owned(),
                    ));
                }
                None => guard.pin_self(expected_pin.0, expected_pin.1),
            }
            for revocation in canonical {
                match guard.observe_revocation(revocation, now) {
                    Ok(
                        ObserveOutcome::Accepted
                        | ObserveOutcome::Updated
                        | ObserveOutcome::Unchanged
                        | ObserveOutcome::Stale
                        | ObserveOutcome::Revoked,
                    ) => {}
                    Ok(ObserveOutcome::CapacityReached) => {
                        return Err(IrohError::Mesh("mesh revocation cache is full".to_owned()));
                    }
                    Err(err) => return Err(IrohError::Mesh(err.to_string())),
                }
            }
            if guard.is_revoked(invite.invitee(), invite.nonce()) {
                return Err(IrohError::Mesh(
                    "cannot start a client whose mesh membership is revoked".to_owned(),
                ));
            }
        }
        let endpoint = bind_endpoint_with_alpns(secret_key, &config.endpoint, MESH_ALPNS).await?;
        let mut peers = BTreeMap::new();
        for addr in bootstraps {
            peers.insert(NodeId::new(*addr.id.as_bytes()), addr);
        }
        Ok(Self {
            endpoint,
            config,
            peers: RwLock::new(peers),
            directory: Mutex::new(DirectoryCache::new()),
            mesh: Some(MeshClientState {
                delegation: mesh.delegation,
                invite,
                cache,
            }),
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

    /// Verifies and seeds a mesh-authority revocation into the mesh cache.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Mesh`] if this client is not in mesh mode, the
    /// revocation is invalid/wrong-mesh/future-dated, or the cache is full.
    pub fn add_mesh_revocation(&self, revocation: SignedMeshRevocation) -> Result<(), IrohError> {
        let Some(mesh) = self.mesh.as_ref() else {
            return Err(IrohError::Mesh(
                "client is not configured for a mesh".to_owned(),
            ));
        };
        if revocation.mesh_id() != mesh.invite.mesh_id() {
            return Err(IrohError::Mesh(
                "mesh revocation mesh id does not match the client mesh".to_owned(),
            ));
        }
        let now = unix_ms_now().map_err(|err| IrohError::Mesh(err.to_string()))?;
        match mesh.cache.lock().observe_revocation(revocation, now) {
            Ok(ObserveOutcome::CapacityReached) => {
                Err(IrohError::Mesh("mesh revocation cache is full".to_owned()))
            }
            Ok(_) => Ok(()),
            Err(err) => Err(IrohError::Mesh(err.to_string())),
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

    async fn fetch_mesh_directory_from(
        &self,
        mesh: &MeshClientState,
        bootstrap: &EndpointAddr,
    ) -> Result<(), IrohError> {
        let bootstrap_node = NodeId::new(*bootstrap.id.as_bytes());
        let connection = self.connect_peer(bootstrap, ALPN_DIRECTORY_MESH).await?;
        let work = async {
            let now = unix_ms_now().map_err(|err| IrohError::Mesh(err.to_string()))?;
            let offers = mesh.cache.lock().directory_view_at(now);
            let packed_offers = pack_mesh_view(offers, None, |candidate| {
                encode_mesh_directory_frame(&MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
                    delegation: mesh.delegation.clone(),
                    offers: candidate.clone(),
                }))
                .map(|_| ())
            })
            .map_err(|err| {
                IrohError::Protocol(format!("could not pack mesh directory sync request: {err}"))
            })?;
            let request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
                delegation: mesh.delegation.clone(),
                offers: packed_offers,
            });
            let (mut send, mut recv) = connection.open_bi().await.map_err(|err| {
                IrohError::Io(format!("open mesh directory stream failed: {err}"))
            })?;
            write_mesh_directory_frame(&mut send, &request)
                .await
                .map_err(map_directory_wire)?;
            send.finish().map_err(|err| {
                IrohError::Io(format!("finish mesh directory stream failed: {err}"))
            })?;
            let message = read_mesh_directory_frame(&mut recv)
                .await
                .map_err(map_directory_wire)?;
            match message {
                Some(MeshDirectoryMessage::SyncResponse(view)) => {
                    if view.mesh_id != mesh.invite.mesh_id() {
                        return Err(IrohError::Protocol(
                            "mesh directory response mesh id mismatch".to_owned(),
                        ));
                    }
                    let now = unix_ms_now().map_err(|err| IrohError::Mesh(err.to_string()))?;
                    let own_member = view
                        .verified_members_at(now)
                        .iter()
                        .any(|member| member.node_id() == bootstrap_node);
                    if !own_member {
                        return Err(IrohError::Protocol(
                            "mesh directory response did not include the bootstrap's own valid membership"
                                .to_owned(),
                        ));
                    }
                    mesh.cache.lock().merge_view(view, now).map_err(|err| {
                        IrohError::Protocol(format!("mesh directory merge failed: {err}"))
                    })?;
                    Ok(())
                }
                Some(MeshDirectoryMessage::Error(remote)) => Err(IrohError::Remote(remote)),
                Some(MeshDirectoryMessage::SyncRequest(_)) => Err(IrohError::Protocol(
                    "peer answered a mesh directory sync request with a sync request".to_owned(),
                )),
                None => Err(IrohError::Protocol(
                    "connection closed before mesh directory response".to_owned(),
                )),
            }
        };
        let outcome = tokio::time::timeout(self.config.manifest_timeout, work).await;
        connection.close(0u32.into(), b"done");
        match outcome {
            Ok(result) => result,
            Err(_) => Err(IrohError::Timeout(format!(
                "mesh directory sync timed out after {:?}",
                self.config.manifest_timeout
            ))),
        }
    }

    async fn mesh_directory_view(&self, mesh: &MeshClientState) -> Result<DirectoryView, NetError> {
        let now = unix_ms_now().map_err(NetError::InvalidManifest)?;
        if !mesh_own_membership_valid(mesh, now) {
            return Err(NetError::Transport(
                "mesh membership is revoked or expired".to_owned(),
            ));
        }
        let peers: Vec<EndpointAddr> = lock_peers(&self.peers).values().cloned().collect();
        if peers.is_empty() {
            return Err(NetError::Transport(
                "no bootstrap peers configured".to_owned(),
            ));
        }
        let mut pending = FuturesUnordered::new();
        for addr in &peers {
            pending.push(self.fetch_mesh_directory_from(mesh, addr));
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
                    "mesh directory query timed out after {:?}",
                    self.config.directory_timeout
                )
            } else {
                errors.join("; ")
            };
            return Err(NetError::Transport(format!(
                "all mesh bootstrap peers failed: {detail}"
            )));
        }
        let now = unix_ms_now().map_err(NetError::InvalidManifest)?;
        let cache = mesh.cache.lock();
        // Re-check own membership and snapshot under one lock so a concurrent
        // shared-cache revocation cannot be missed between check and snapshot.
        if !mesh_own_membership_valid_locked(mesh, &cache, now) {
            return Err(NetError::Transport(
                "mesh membership is revoked or expired".to_owned(),
            ));
        }
        Ok(DirectoryView {
            manifests: cache
                .members_at(now)
                .into_iter()
                .map(|member| member.manifest)
                .collect(),
            revocations: Vec::new(),
        })
    }
}

#[async_trait]
impl Directory for IrohClient {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        Ok(self.directory_view().await?.manifests)
    }

    async fn directory_view(&self) -> Result<DirectoryView, NetError> {
        if let Some(mesh) = self.mesh.as_ref() {
            return self.mesh_directory_view(mesh).await;
        }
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
        let mesh_auth = if let Some(mesh) = self.mesh.as_ref() {
            let now = unix_ms_now()
                .map_err(|err| NetError::Transport(format!("system clock error: {err}")))?;
            if !mesh_own_membership_valid(mesh, now) {
                return Err(NetError::Transport(
                    "mesh membership is revoked or expired".to_owned(),
                ));
            }
            if !mesh.cache.lock().is_active_member(node, now) {
                return Err(NetError::Transport(
                    "target is not an active member of this mesh".to_owned(),
                ));
            }
            Some(MeshAuth {
                delegation: mesh.delegation.clone(),
            })
        } else {
            if lock_directory(&self.directory).is_revoked(node) {
                return Err(NetError::Transport("node identity is revoked".to_owned()));
            }
            None
        };
        let alpn = if mesh_auth.is_some() {
            ALPN_INFERENCE_MESH
        } else {
            ALPN_INFERENCE
        };
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        let connection = self
            .connect_peer(&addr, alpn)
            .await
            .map_err(map_iroh_to_net)?;
        let work = async {
            let (mut send, mut recv) = connection.open_bi().await.map_err(|err| {
                NetError::Transport(format!("open inference stream failed: {err}"))
            })?;
            if let Some(auth) = mesh_auth.as_ref() {
                write_mesh_auth_frame(&mut send, auth)
                    .await
                    .map_err(map_wire_io_to_net)?;
            }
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
        let mesh_auth = if let Some(mesh) = self.mesh.as_ref() {
            let now = unix_ms_now()
                .map_err(|err| NetError::Transport(format!("system clock error: {err}")))?;
            if !mesh_own_membership_valid(mesh, now) {
                return Err(NetError::Transport(
                    "mesh membership is revoked or expired".to_owned(),
                ));
            }
            if !mesh.cache.lock().is_active_member(node, now) {
                return Err(NetError::Transport(
                    "target is not an active member of this mesh".to_owned(),
                ));
            }
            Some(MeshAuth {
                delegation: mesh.delegation.clone(),
            })
        } else {
            if lock_directory(&self.directory).is_revoked(node) {
                return Err(NetError::Transport("node identity is revoked".to_owned()));
            }
            None
        };
        let alpn = if mesh_auth.is_some() {
            ALPN_INFERENCE_STREAM_MESH
        } else {
            ALPN_INFERENCE_STREAM
        };
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        let connection = self
            .connect_peer(&addr, alpn)
            .await
            .map_err(map_iroh_to_net)?;
        let work =
            async {
                let (mut send, mut recv) = connection.open_bi().await.map_err(|err| {
                    NetError::Transport(format!("open streaming inference stream failed: {err}"))
                })?;
                if let Some(auth) = mesh_auth.as_ref() {
                    write_mesh_auth_frame(&mut send, auth)
                        .await
                        .map_err(map_wire_io_to_net)?;
                }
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
