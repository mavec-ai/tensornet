//! iroh client implementing `Directory` and `NodeTransport`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};

use async_trait::async_trait;
use futures_util::stream::{FuturesUnordered, StreamExt};
use iroh::endpoint::{Connection, RecvStream, SendStream};
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey};
use tensornet_core::{NodeId, RequestId};
use tensornet_net::{
    DeltaSender, Directory, DirectoryCache, DirectoryView, InferRequest, InferResponse,
    MAX_OUTPUT_BYTES, MeshDelegation, MeshDirectoryCache, MeshError, NetError, NodeTransport,
    ObserveOutcome, SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest, SignedRevocation,
    WireBody, WireError, WireFrame, canonicalize_mesh_revocations, read_frame, unix_ms_now,
    write_frame,
};
use tensornet_store::Store;

use crate::cache::DirectoryCacheHandle;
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
use crate::pool::{ConnectionPool, ConnectionPoolStats, PoolLease};
use crate::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_MESH, ALPN_DIRECTORY_MESH_MUX, ALPN_DIRECTORY_MUX,
    ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_MESH, ALPN_INFERENCE_MESH_MUX,
    ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM, ALPN_INFERENCE_STREAM_MESH,
    ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_INFERENCE_STREAM_MUX, ALPN_SHARD_MUX, IrohError,
};
use tensornet_net::shard::{
    ShardReply, ShardRequest, ShardResponse, read_shard_reply, write_shard_request,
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
///
/// Public and mesh RPCs prefer multiplexed connections from a bounded
/// [`crate::ConnectionPoolConfig`] pool and fall back unpooled to legacy ALPNs
/// only when the initial multiplex ALPN connect is rejected.
pub struct IrohClient {
    endpoint: Endpoint,
    config: IrohClientConfig,
    pool: Arc<ConnectionPool>,
    peers: RwLock<BTreeMap<NodeId, EndpointAddr>>,
    directory: DirectoryCacheHandle,
    mesh: Option<MeshClientState>,
}

/// Resets the request send half and stops recv if an exchange ends early
/// (timeout, cancellation, protocol error) before a terminal frame. Keeping
/// the pooled connection open is only safe when an abandoned stream does not
/// retain QUIC stream credit or truncated request state.
struct ClientStreamGuard {
    send: Option<SendStream>,
    recv: Option<RecvStream>,
    completed: bool,
}

impl ClientStreamGuard {
    fn new(send: SendStream, recv: RecvStream) -> Self {
        Self {
            send: Some(send),
            recv: Some(recv),
            completed: false,
        }
    }

    fn send_mut(&mut self) -> &mut SendStream {
        self.send.as_mut().expect("send stream present")
    }

    fn recv_mut(&mut self) -> &mut RecvStream {
        self.recv.as_mut().expect("recv stream present")
    }

    fn complete(&mut self) {
        self.completed = true;
    }
}

impl Drop for ClientStreamGuard {
    fn drop(&mut self) {
        if !self.completed {
            if let Some(send) = self.send.as_mut() {
                let _ = send.reset(0u32.into());
            }
            if let Some(recv) = self.recv.as_mut() {
                let _ = recv.stop(0u32.into());
            }
        }
    }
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

fn lock_directory(directory: &DirectoryCacheHandle) -> std::sync::MutexGuard<'_, DirectoryCache> {
    directory.lock()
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
        let directory = DirectoryCacheHandle::new(DirectoryCache::new());
        Self::bind_with_handle(secret_key, config, bootstraps, directory, None).await
    }

    /// Binds a standalone client with a persisted directory cache loaded from
    /// `state` (`directory.snapshot`).
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::State`] for corrupt/claimed state, or the same
    /// errors as [`Self::bind`].
    pub async fn bind_with_state(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
        let cache = DirectoryCache::load(Arc::clone(&state), now)
            .map_err(|err| IrohError::State(format!("cannot load directory state: {err}")))?;
        let directory = DirectoryCacheHandle::new(cache);
        Self::bind_with_handle(secret_key, config, bootstraps, directory, Some(state)).await
    }

    /// Binds a client sharing `cache` (for example
    /// [`crate::IrohNode::directory_cache_handle`]) and attaching `state` to
    /// that shared cache. Used when a node and in-process client share
    /// `directory.snapshot`.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::State`] for state attach/claim errors, or the same
    /// errors as [`Self::bind`].
    pub async fn bind_with_cache_and_state(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        cache: DirectoryCacheHandle,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        Self::bind_with_handle(secret_key, config, bootstraps, cache, Some(state)).await
    }

    async fn bind_with_handle(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        directory: DirectoryCacheHandle,
        state: Option<Arc<Store>>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let endpoint = bind_endpoint(secret_key, &config.endpoint).await?;
        let attach_result = state.map(|store| directory.lock().attach_store(store));
        if let Some(Err(error)) = attach_result {
            endpoint.close().await;
            return Err(IrohError::State(format!(
                "cannot attach directory state: {error}"
            )));
        }
        let pool = Arc::new(ConnectionPool::new(
            endpoint.clone(),
            config.connect_timeout,
            config.pool.clone(),
        ));
        let mut peers = BTreeMap::new();
        for addr in bootstraps {
            peers.insert(NodeId::new(*addr.id.as_bytes()), addr);
        }
        Ok(Self {
            endpoint,
            config,
            pool,
            peers: RwLock::new(peers),
            directory,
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
        Self::bind_mesh_with_cache_impl(secret_key, config, bootstraps, mesh, cache, None).await
    }

    /// Binds a private-mesh client sharing `cache` and attaching `state` for
    /// persistent mesh membership/revocation/tombstone state.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::State`] for attach/claim/persist/mismatch errors, or
    /// the same errors as [`Self::bind_mesh_with_cache`].
    pub async fn bind_mesh_with_cache_and_state(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        mesh: MeshClientConfig,
        cache: MeshCacheHandle,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        Self::bind_mesh_with_cache_impl(secret_key, config, bootstraps, mesh, cache, Some(state))
            .await
    }

    /// Binds a private-mesh client with a fresh cache loaded from `state`
    /// (`mesh.snapshot`). A renewed invite for the same invitee rotates the
    /// pinned invite while preserving revocation/tombstone floors.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::State`] for state load/attach/persist/mismatch
    /// errors, or the same errors as [`Self::bind_mesh_with_cache`].
    pub async fn bind_mesh_with_state(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        mesh: MeshClientConfig,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let mesh_id = mesh.delegation.invite.mesh_id();
        let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
        let cache = MeshDirectoryCache::load(Arc::clone(&state), mesh_id, now)
            .map_err(|err| IrohError::State(format!("cannot load mesh state: {err}")))?;
        let cache = MeshCacheHandle::from_arc(Arc::new(Mutex::new(cache)));
        Self::bind_mesh_with_cache_impl(secret_key, config, bootstraps, mesh, cache, Some(state))
            .await
    }

    async fn bind_mesh_with_cache_impl(
        secret_key: SecretKey,
        config: IrohClientConfig,
        bootstraps: Vec<EndpointAddr>,
        mesh: MeshClientConfig,
        cache: MeshCacheHandle,
        state: Option<Arc<Store>>,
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
            if let Some(store) = state.as_ref() {
                guard
                    .attach_store(Arc::clone(store))
                    .map_err(|err| IrohError::State(format!("cannot attach mesh state: {err}")))?;
            }
            if guard.mesh_id() != mesh_id {
                return if state.is_some() {
                    Err(IrohError::State(
                        "mesh state does not match the delegation mesh".to_owned(),
                    ))
                } else {
                    Err(IrohError::Mesh(
                        "mesh cache does not match the delegation mesh".to_owned(),
                    ))
                };
            }
            let expected_pin = (invite.invitee(), invite.nonce());
            match guard.pinned_self() {
                Some(existing) if existing == expected_pin => {}
                Some((pinned_node, _)) if state.is_some() && pinned_node == expected_pin.0 => {
                    guard
                        .rotate_pinned_invite(expected_pin.0, expected_pin.1)
                        .map_err(|err| match err {
                            MeshError::Persistence(_) | MeshError::InvalidState(_) => {
                                IrohError::State(format!("cannot rotate mesh invite state: {err}"))
                            }
                            other => IrohError::Mesh(other.to_string()),
                        })?;
                }
                Some(_) => {
                    return if state.is_some() {
                        Err(IrohError::State(
                            "mesh state is pinned to a different node or invite".to_owned(),
                        ))
                    } else {
                        Err(IrohError::Mesh(
                            "mesh cache is pinned to a different node or invite".to_owned(),
                        ))
                    };
                }
                None => {
                    guard
                        .pin_self(expected_pin.0, expected_pin.1)
                        .map_err(|err| match err {
                            MeshError::Persistence(_) => {
                                IrohError::State(format!("cannot persist mesh state: {err}"))
                            }
                            other => IrohError::Mesh(other.to_string()),
                        })?
                }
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
                    Err(err) if err.is_persistence() => {
                        return Err(IrohError::State("mesh state persistence failed".to_owned()));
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
        let pool = Arc::new(ConnectionPool::new(
            endpoint.clone(),
            config.connect_timeout,
            config.pool.clone(),
        ));
        let mut peers = BTreeMap::new();
        for addr in bootstraps {
            peers.insert(NodeId::new(*addr.id.as_bytes()), addr);
        }
        Ok(Self {
            endpoint,
            config,
            pool,
            peers: RwLock::new(peers),
            directory: DirectoryCacheHandle::new(DirectoryCache::new()),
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

    /// Snapshot of client connection-pool statistics.
    #[must_use]
    pub fn pool_stats(&self) -> ConnectionPoolStats {
        self.pool.stats()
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
            Err(err) if err.is_persistence() => Err(IrohError::State(
                "directory state persistence failed".to_owned(),
            )),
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
            Err(err) if err.is_persistence() => {
                Err(IrohError::State("mesh state persistence failed".to_owned()))
            }
            Err(err) => Err(IrohError::Mesh(err.to_string())),
        }
    }

    /// Closes all pooled connections and the client endpoint (idempotent; safe
    /// even while other clones of an enclosing `Arc<IrohClient>` still exist).
    pub async fn close(&self) {
        self.pool.close_all();
        self.endpoint.close().await;
    }

    /// Opens one mux stream on `lease`, retrying exactly once on a fresh
    /// connection if `lease` was reused and `open_bi` failed (for example the
    /// server idle-closed the pooled connection). A fresh lease failure never
    /// reconnects. All errors are mapped to `IrohError::Io` so callers cannot
    /// mistake a post-connect failure for initial ALPN connect rejection.
    async fn open_mux_stream(
        &self,
        lease: PoolLease,
        node: NodeId,
        addr: &EndpointAddr,
        alpn: &'static [u8],
        context: &str,
    ) -> Result<(PoolLease, SendStream, RecvStream), IrohError> {
        match lease.connection().open_bi().await {
            Ok((send, recv)) => Ok((lease, send, recv)),
            Err(first_error) => {
                let reused = lease.reused();
                self.pool.invalidate(&lease);
                drop(lease);
                if !reused {
                    return Err(IrohError::Io(format!("{context}: {first_error}")));
                }
                let lease =
                    self.pool.acquire(node, addr, alpn).await.map_err(|err| {
                        IrohError::Io(format!("{context}: reacquire failed: {err}"))
                    })?;
                match lease.connection().open_bi().await {
                    Ok((send, recv)) => Ok((lease, send, recv)),
                    Err(second_error) => {
                        self.pool.invalidate(&lease);
                        drop(lease);
                        Err(IrohError::Io(format!("{context}: {second_error}")))
                    }
                }
            }
        }
    }

    async fn directory_v2_mux(
        &self,
        bootstrap: &EndpointAddr,
        bootstrap_node: NodeId,
        lease: PoolLease,
    ) -> Result<(), IrohError> {
        let work = async {
            let (_lease, send, recv) = self
                .open_mux_stream(
                    lease,
                    bootstrap_node,
                    bootstrap,
                    ALPN_DIRECTORY_MUX,
                    "open directory stream failed",
                )
                .await?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.sync_v2_exchange(&mut guard, bootstrap_node).await
        };
        match tokio::time::timeout(self.config.manifest_timeout, work).await {
            Ok(result) => result,
            Err(_) => Err(IrohError::Timeout(format!(
                "directory sync timed out after {:?}",
                self.config.manifest_timeout
            ))),
        }
    }

    async fn sync_v2_exchange(
        &self,
        guard: &mut ClientStreamGuard,
        bootstrap_node: NodeId,
    ) -> Result<(), IrohError> {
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
        write_directory_v2_frame(guard.send_mut(), &DirectoryMessageV2::SyncRequest(offers))
            .await
            .map_err(map_directory_wire)?;
        guard
            .send_mut()
            .finish()
            .map_err(|err| IrohError::Io(format!("finish directory stream failed: {err}")))?;
        let message = read_directory_v2_frame(guard.recv_mut())
            .await
            .map_err(map_directory_wire)?;
        guard.complete();
        match message {
            Some(DirectoryMessageV2::SyncResponse(view)) => {
                let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
                let own_manifest = view.manifests.iter().any(|manifest| {
                    manifest.manifest.node_id == bootstrap_node && manifest.verify_at(now).is_ok()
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
                lock_directory(&self.directory)
                    .merge_records(view, now)
                    .map_err(|_| {
                        IrohError::State("directory state persistence failed".to_owned())
                    })?;
                Ok(())
            }
            Some(DirectoryMessageV2::Error(remote)) => Err(IrohError::Remote(remote)),
            Some(DirectoryMessageV2::SyncRequest(_)) => Err(IrohError::Protocol(
                "peer answered a directory sync request with a directory sync request".to_owned(),
            )),
            None => Err(IrohError::Protocol(
                "connection closed before directory sync response".to_owned(),
            )),
        }
    }

    async fn directory_v2_legacy(
        &self,
        connection: Connection,
        bootstrap_node: NodeId,
    ) -> Result<(), IrohError> {
        let work = async {
            let (send, recv) = connection
                .open_bi()
                .await
                .map_err(|err| IrohError::Io(format!("open directory stream failed: {err}")))?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.sync_v2_exchange(&mut guard, bootstrap_node).await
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
        let connection = self
            .pool
            .connect_unpooled(bootstrap, ALPN_DIRECTORY)
            .await?;
        let work = async {
            let (send, recv) = connection
                .open_bi()
                .await
                .map_err(|err| IrohError::Io(format!("open directory stream failed: {err}")))?;
            let mut guard = ClientStreamGuard::new(send, recv);
            write_directory_frame(guard.send_mut(), &DirectoryMessage::ManifestRequest)
                .await
                .map_err(map_directory_wire)?;
            guard
                .send_mut()
                .finish()
                .map_err(|err| IrohError::Io(format!("finish directory stream failed: {err}")))?;
            let message = read_directory_frame(guard.recv_mut())
                .await
                .map_err(map_directory_wire)?;
            guard.complete();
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
                if let Err(err) = cache.observe_manifest(manifest, now)
                    && err.is_persistence()
                {
                    return Err(IrohError::State(
                        "directory state persistence failed".to_owned(),
                    ));
                }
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
        match self
            .pool
            .acquire(bootstrap_node, bootstrap, ALPN_DIRECTORY_MUX)
            .await
        {
            Ok(lease) => {
                self.directory_v2_mux(bootstrap, bootstrap_node, lease)
                    .await
            }
            Err(IrohError::Connect(mux_error)) => {
                match self
                    .pool
                    .connect_unpooled(bootstrap, ALPN_DIRECTORY_V2)
                    .await
                {
                    Ok(connection) => self.directory_v2_legacy(connection, bootstrap_node).await,
                    Err(IrohError::Connect(v2_error)) => match self.sync_v1_from(bootstrap).await {
                        Ok(()) => Ok(()),
                        Err(IrohError::State(message)) => Err(IrohError::State(message)),
                        Err(v1_error) => Err(IrohError::Connect(format!(
                            "v2 directory: {mux_error}; legacy v2: {v2_error}; v1 fallback: {v1_error}"
                        ))),
                    },
                    Err(other) => Err(other),
                }
            }
            Err(other) => Err(other),
        }
    }

    async fn mesh_directory_mux(
        &self,
        mesh: &MeshClientState,
        bootstrap: &EndpointAddr,
        bootstrap_node: NodeId,
        lease: PoolLease,
    ) -> Result<(), IrohError> {
        let work = async {
            let (_lease, send, recv) = self
                .open_mux_stream(
                    lease,
                    bootstrap_node,
                    bootstrap,
                    ALPN_DIRECTORY_MESH_MUX,
                    "open mesh directory stream failed",
                )
                .await?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.mesh_directory_exchange(mesh, bootstrap_node, &mut guard)
                .await
        };
        match tokio::time::timeout(self.config.manifest_timeout, work).await {
            Ok(result) => result,
            Err(_) => Err(IrohError::Timeout(format!(
                "mesh directory sync timed out after {:?}",
                self.config.manifest_timeout
            ))),
        }
    }

    async fn mesh_directory_legacy(
        &self,
        mesh: &MeshClientState,
        bootstrap: &EndpointAddr,
        bootstrap_node: NodeId,
    ) -> Result<(), IrohError> {
        let connection = self
            .pool
            .connect_unpooled(bootstrap, ALPN_DIRECTORY_MESH)
            .await?;
        let work = async {
            let (send, recv) = connection.open_bi().await.map_err(|err| {
                IrohError::Io(format!("open mesh directory stream failed: {err}"))
            })?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.mesh_directory_exchange(mesh, bootstrap_node, &mut guard)
                .await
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

    async fn mesh_directory_exchange(
        &self,
        mesh: &MeshClientState,
        bootstrap_node: NodeId,
        guard: &mut ClientStreamGuard,
    ) -> Result<(), IrohError> {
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
        write_mesh_directory_frame(guard.send_mut(), &request)
            .await
            .map_err(map_directory_wire)?;
        guard
            .send_mut()
            .finish()
            .map_err(|err| IrohError::Io(format!("finish mesh directory stream failed: {err}")))?;
        let message = read_mesh_directory_frame(guard.recv_mut())
            .await
            .map_err(map_directory_wire)?;
        guard.complete();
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
                mesh.cache
                    .lock()
                    .merge_view(view, now)
                    .map_err(|err| match err {
                        MeshError::Persistence(_) | MeshError::InvalidState(_) => {
                            IrohError::State("mesh state persistence failed".to_owned())
                        }
                        other => {
                            IrohError::Protocol(format!("mesh directory merge failed: {other}"))
                        }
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
    }

    async fn fetch_mesh_directory_from(
        &self,
        mesh: &MeshClientState,
        bootstrap: &EndpointAddr,
    ) -> Result<(), IrohError> {
        let bootstrap_node = NodeId::new(*bootstrap.id.as_bytes());
        match self
            .pool
            .acquire(bootstrap_node, bootstrap, ALPN_DIRECTORY_MESH_MUX)
            .await
        {
            Ok(lease) => {
                self.mesh_directory_mux(mesh, bootstrap, bootstrap_node, lease)
                    .await
            }
            Err(IrohError::Connect(mux_error)) => {
                match self
                    .mesh_directory_legacy(mesh, bootstrap, bootstrap_node)
                    .await
                {
                    Ok(()) => Ok(()),
                    Err(IrohError::Connect(legacy_error)) => Err(IrohError::Connect(format!(
                        "mesh directory mux: {mux_error}; legacy: {legacy_error}"
                    ))),
                    Err(other) => Err(other),
                }
            }
            Err(other) => Err(other),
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

    #[allow(clippy::too_many_arguments)]
    async fn infer_mux_rpc(
        &self,
        node: NodeId,
        addr: &EndpointAddr,
        lease: PoolLease,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
        mux_alpn: &'static [u8],
    ) -> Result<InferResponse, NetError> {
        let work = async {
            let (_lease, send, recv) = self
                .open_mux_stream(lease, node, addr, mux_alpn, "open inference stream failed")
                .await
                .map_err(map_iroh_to_net)?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.infer_exchange(&mut guard, mesh_auth, frame, request_id)
                .await
        };
        match tokio::time::timeout(self.config.infer_timeout, work).await {
            Ok(result) => result,
            Err(_) => Err(NetError::Transport(format!(
                "inference request timed out after {:?}",
                self.config.infer_timeout
            ))),
        }
    }

    async fn infer_exchange(
        &self,
        guard: &mut ClientStreamGuard,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
    ) -> Result<InferResponse, NetError> {
        if let Some(auth) = mesh_auth {
            write_mesh_auth_frame(guard.send_mut(), auth)
                .await
                .map_err(map_wire_io_to_net)?;
        }
        write_frame(guard.send_mut(), frame)
            .await
            .map_err(map_wire_io_to_net)?;
        guard
            .send_mut()
            .finish()
            .map_err(|err| NetError::Transport(format!("finish inference stream failed: {err}")))?;
        let response_frame = match read_frame(guard.recv_mut())
            .await
            .map_err(map_wire_io_to_net)?
        {
            Some(frame) => {
                guard.complete();
                frame
            }
            None => {
                return Err(NetError::Transport(
                    "connection closed before inference response".to_owned(),
                ));
            }
        };
        match response_frame.body {
            WireBody::Response(response) => {
                if response.request_id != *request_id {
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
    }

    async fn infer_legacy_connection(
        &self,
        connection: Connection,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
    ) -> Result<InferResponse, NetError> {
        let work = async {
            let (send, recv) = connection.open_bi().await.map_err(|err| {
                NetError::Transport(format!("open inference stream failed: {err}"))
            })?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.infer_exchange(&mut guard, mesh_auth, frame, request_id)
                .await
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

    #[allow(clippy::too_many_arguments)]
    async fn infer_stream_mux_rpc(
        &self,
        node: NodeId,
        addr: &EndpointAddr,
        lease: PoolLease,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
        mux_alpn: &'static [u8],
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let work = async {
            let (_lease, send, recv) = self
                .open_mux_stream(
                    lease,
                    node,
                    addr,
                    mux_alpn,
                    "open streaming inference stream failed",
                )
                .await
                .map_err(map_iroh_to_net)?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.infer_stream_exchange(&mut guard, mesh_auth, frame, request_id, deltas)
                .await
        };
        match tokio::time::timeout(self.config.infer_timeout, work).await {
            Ok(result) => result,
            Err(_) => Err(NetError::Transport(format!(
                "inference request timed out after {:?}",
                self.config.infer_timeout
            ))),
        }
    }

    async fn infer_stream_exchange(
        &self,
        guard: &mut ClientStreamGuard,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        if let Some(auth) = mesh_auth {
            write_mesh_auth_frame(guard.send_mut(), auth)
                .await
                .map_err(map_wire_io_to_net)?;
        }
        write_frame(guard.send_mut(), frame)
            .await
            .map_err(map_wire_io_to_net)?;
        guard.send_mut().finish().map_err(|err| {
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
                frame = read_frame(guard.recv_mut()) => frame.map_err(map_wire_io_to_net)?,
            };
            let Some(next_frame) = next_frame else {
                return Err(NetError::Transport(
                    "connection closed before streamed inference completed".to_owned(),
                ));
            };
            match next_frame.body {
                WireBody::StreamChunk(chunk) => {
                    if chunk.request_id != *request_id {
                        return Err(NetError::Transport(
                            "stream chunk request id mismatch".to_owned(),
                        ));
                    }
                    if chunk.delta.is_empty() {
                        return Err(NetError::Transport("empty stream chunk delta".to_owned()));
                    }
                    let total =
                        assembled
                            .len()
                            .checked_add(chunk.delta.len())
                            .ok_or_else(|| {
                                NetError::Transport("streamed output size overflow".to_owned())
                            })?;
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
                    guard.complete();
                    if response.request_id != *request_id {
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
                WireBody::Error(remote) => {
                    guard.complete();
                    return Err(NetError::Remote(remote));
                }
                WireBody::Request(_) => {
                    return Err(NetError::Transport(
                        "unexpected frame in streaming inference response".to_owned(),
                    ));
                }
            }
        }
    }

    async fn infer_stream_legacy_connection(
        &self,
        connection: Connection,
        mesh_auth: Option<&MeshAuth>,
        frame: &WireFrame,
        request_id: &RequestId,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let work = async {
            let (send, recv) = connection.open_bi().await.map_err(|err| {
                NetError::Transport(format!("open streaming inference stream failed: {err}"))
            })?;
            let mut guard = ClientStreamGuard::new(send, recv);
            self.infer_stream_exchange(&mut guard, mesh_auth, frame, request_id, deltas)
                .await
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

impl IrohClient {
    /// Sends one public layer-shard RPC over a pooled multiplexed connection.
    ///
    /// Public mode only: mesh clients return a transport error. No legacy
    /// fallback exists for shard RPCs.
    ///
    /// # Errors
    ///
    /// Returns `NetError::Transport` for mesh mode, revoked/unknown peers,
    /// connect/open/write/read/timeout failures, `NetError::Wire` for invalid
    /// request/reply frames, and `NetError::Remote` for remote application
    /// errors.
    pub async fn shard(
        &self,
        node: NodeId,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        if self.mesh.is_some() {
            return Err(NetError::Transport(
                "shard RPC is unavailable in mesh mode".to_owned(),
            ));
        }
        if lock_directory(&self.directory).is_revoked(node) {
            return Err(NetError::Transport("node identity is revoked".to_owned()));
        }
        request.validate().map_err(NetError::Wire)?;
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let lease = self
            .pool
            .acquire(node, &addr, ALPN_SHARD_MUX)
            .await
            .map_err(map_iroh_to_net)?;
        let work = async {
            let (_lease, send, recv) = self
                .open_mux_stream(
                    lease,
                    node,
                    &addr,
                    ALPN_SHARD_MUX,
                    "open shard stream failed",
                )
                .await
                .map_err(map_iroh_to_net)?;
            let mut guard = ClientStreamGuard::new(send, recv);
            write_shard_request(guard.send_mut(), &request)
                .await
                .map_err(map_wire_io_to_net)?;
            guard
                .send_mut()
                .finish()
                .map_err(|err| NetError::Transport(format!("finish shard stream failed: {err}")))?;
            let reply = match read_shard_reply(guard.recv_mut())
                .await
                .map_err(map_wire_io_to_net)?
            {
                Some(reply) => {
                    guard.complete();
                    reply
                }
                None => {
                    return Err(NetError::Transport(
                        "shard reply stream closed unexpectedly".to_owned(),
                    ));
                }
            };
            match reply {
                ShardReply::Ok(response) => Ok(response),
                ShardReply::Error(remote) => Err(NetError::Remote(remote)),
            }
        };
        match tokio::time::timeout(self.config.infer_timeout, work).await {
            Ok(result) => result,
            Err(_) => Err(NetError::Transport(format!(
                "shard request timed out after {:?}",
                self.config.infer_timeout
            ))),
        }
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
        let (mux_alpn, legacy_alpn): (&'static [u8], &'static [u8]) = if mesh_auth.is_some() {
            (ALPN_INFERENCE_MESH_MUX, ALPN_INFERENCE_MESH)
        } else {
            (ALPN_INFERENCE_MUX, ALPN_INFERENCE)
        };
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        match self.pool.acquire(node, &addr, mux_alpn).await {
            Ok(lease) => {
                self.infer_mux_rpc(
                    node,
                    &addr,
                    lease,
                    mesh_auth.as_ref(),
                    &frame,
                    &request_id,
                    mux_alpn,
                )
                .await
            }
            Err(IrohError::Connect(mux_error)) => {
                let connection = match self.pool.connect_unpooled(&addr, legacy_alpn).await {
                    Ok(connection) => connection,
                    Err(IrohError::Connect(legacy_error)) => {
                        return Err(map_iroh_to_net(IrohError::Connect(format!(
                            "mux: {mux_error}; legacy: {legacy_error}"
                        ))));
                    }
                    Err(other) => return Err(map_iroh_to_net(other)),
                };
                self.infer_legacy_connection(connection, mesh_auth.as_ref(), &frame, &request_id)
                    .await
            }
            Err(other) => Err(map_iroh_to_net(other)),
        }
    }

    async fn shard(&self, node: NodeId, request: ShardRequest) -> Result<ShardResponse, NetError> {
        IrohClient::shard(self, node, request).await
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
        let (mux_alpn, legacy_alpn): (&'static [u8], &'static [u8]) = if mesh_auth.is_some() {
            (ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_INFERENCE_STREAM_MESH)
        } else {
            (ALPN_INFERENCE_STREAM_MUX, ALPN_INFERENCE_STREAM)
        };
        let endpoint_id = endpoint_id_of(node)?;
        let addr = lock_peers(&self.peers)
            .get(&node)
            .cloned()
            .unwrap_or_else(|| EndpointAddr::new(endpoint_id));
        let request_id = request.request_id.clone();
        let frame = WireFrame::new(WireBody::Request(request));
        frame.validate().map_err(NetError::Wire)?;

        match self.pool.acquire(node, &addr, mux_alpn).await {
            Ok(lease) => {
                self.infer_stream_mux_rpc(
                    node,
                    &addr,
                    lease,
                    mesh_auth.as_ref(),
                    &frame,
                    &request_id,
                    mux_alpn,
                    deltas,
                )
                .await
            }
            Err(IrohError::Connect(mux_error)) => {
                let connection = match self.pool.connect_unpooled(&addr, legacy_alpn).await {
                    Ok(connection) => connection,
                    Err(IrohError::Connect(legacy_error)) => {
                        return Err(map_iroh_to_net(IrohError::Connect(format!(
                            "mux: {mux_error}; legacy: {legacy_error}"
                        ))));
                    }
                    Err(other) => return Err(map_iroh_to_net(other)),
                };
                self.infer_stream_legacy_connection(
                    connection,
                    mesh_auth.as_ref(),
                    &frame,
                    &request_id,
                    deltas,
                )
                .await
            }
            Err(other) => Err(map_iroh_to_net(other)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    use crate::{
        AbuseConfig, ConnectionPoolConfig, EndpointOptions, IrohNode, IrohServerConfig, RelayMode,
    };
    use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile, RequestId};
    use tensornet_engine::{Engine, MockEngine};
    use tensornet_net::{
        InferRequest, InferResponse, NetError, NodeService, WireBody, WireFrame, write_frame,
    };
    use tensornet_node::Worker;
    use tokio::sync::Semaphore;

    struct GateService {
        inner: Arc<Worker>,
        release: Arc<Semaphore>,
    }

    #[async_trait]
    impl NodeService for GateService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let permit = self.release.acquire().await.expect("release gate open");
            permit.forget();
            self.inner.handle_infer(request).await
        }

        async fn infer_stream(
            &self,
            request: InferRequest,
            deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            let permit = self.release.acquire().await.expect("release gate open");
            permit.forget();
            self.inner.handle_infer_stream(request, deltas).await
        }
    }

    fn worker(seed: u8) -> Arc<Worker> {
        let identity = Arc::new(tensornet_crypto::Identity::from_seed([seed; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        Arc::new(Worker::new(
            identity,
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        ))
    }

    fn offline_endpoints() -> EndpointOptions {
        EndpointOptions {
            relay_mode: RelayMode::Disabled,
            bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
            use_n0_discovery: false,
            online_timeout: Duration::from_secs(5),
        }
    }

    fn infer_request(prompt: &str, max_tokens: u32) -> InferRequest {
        InferRequest {
            request_id: RequestId::new_random(),
            model: "mock-tiny".to_owned(),
            messages: vec![ChatMessage::new("user", prompt)],
            max_tokens,
            context_tokens: 32,
        }
    }

    async fn wait_server_metrics(
        node: &IrohNode,
        label: &str,
        predicate: impl Fn(&crate::ServerMetricsSnapshot) -> bool,
    ) -> crate::ServerMetricsSnapshot {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        loop {
            let snapshot = node.metrics();
            if predicate(&snapshot) {
                return snapshot;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for server metrics ({label}): {snapshot:?}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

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
            pool: ConnectionPoolConfig::default(),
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

    #[tokio::test]
    async fn queued_open_bi_timeout_is_bounded_and_connection_reusable() {
        let manifests = worker(114);
        let release = Arc::new(Semaphore::new(0));
        let server_config = IrohServerConfig {
            endpoint: offline_endpoints(),
            io_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(20),
            close_grace: Duration::from_millis(200),
            max_concurrent_streams: 1,
            abuse: AbuseConfig::default(),
            ..Default::default()
        };
        let node = IrohNode::start(
            SecretKey::from_bytes(&[114; 32]),
            server_config,
            Arc::new(GateService {
                inner: worker(114),
                release: Arc::clone(&release),
            }),
            manifests,
        )
        .await
        .expect("start node");
        let node_id = node.node_id();
        let addr = node.addr();
        let client_config = IrohClientConfig {
            endpoint: offline_endpoints(),
            connect_timeout: Duration::from_secs(5),
            manifest_timeout: Duration::from_secs(5),
            infer_timeout: Duration::from_millis(300),
            straggler_grace: Duration::from_millis(200),
            directory_timeout: Duration::from_secs(10),
            pool: ConnectionPoolConfig::default(),
        };
        let client = IrohClient::bind(
            SecretKey::from_bytes(&[115; 32]),
            client_config,
            vec![addr.clone()],
        )
        .await
        .expect("bind client");

        // Hold the single server stream slot on the client's pooled connection.
        let lease = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("acquire pooled lease");
        let (mut held_send, mut held_recv) = lease
            .connection()
            .open_bi()
            .await
            .expect("open held stream");
        let held_request = infer_request("occupy-stream", 4);
        write_frame(
            &mut held_send,
            &WireFrame::new(WireBody::Request(held_request)),
        )
        .await
        .expect("write held request");
        held_send.finish().expect("finish held request");
        wait_server_metrics(&node, "held stream active", |m| {
            m.inference_active == 1 && m.streams_active == 1 && m.connections_accepted_total == 1
        })
        .await;

        // The queued open_bi blocks at the server stream cap and must be bounded
        // by infer_timeout (not connect_timeout or unconditionally blocked).
        let started = Instant::now();
        let error = client
            .infer(node_id, infer_request("queued", 4))
            .await
            .expect_err("queued open_bi must time out");
        assert!(started.elapsed() < Duration::from_secs(2));
        match error {
            NetError::Transport(message) => assert!(message.contains("timed out"), "{message}"),
            other => panic!("expected timeout transport error, got {other:?}"),
        }
        let snapshot = node.metrics();
        assert_eq!(snapshot.inference_started_total, 1);
        assert_eq!(snapshot.inference_overloaded_total, 0);
        assert_eq!(snapshot.connections_accepted_total, 1);
        assert_eq!(snapshot.connections_active, 1);
        assert_eq!(snapshot.streams_active, 1);
        let stats = client.pool_stats();
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 1);
        assert_eq!(stats.connections_open, 1);

        // The held stream still completes on the same connection after release.
        release.add_permits(1);
        let terminal = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut held_recv))
            .await
            .expect("held reply timeout")
            .expect("read held reply")
            .expect("held reply frame");
        match terminal.body {
            WireBody::Response(response) => assert!(!response.output.is_empty()),
            other => panic!("expected held response, got {other:?}"),
        }
        wait_server_metrics(&node, "held stream completed", |m| {
            m.inference_responses_total == 1 && m.inference_active == 0 && m.streams_active == 0
        })
        .await;
        drop(lease);

        // The freed stream slot accepts a normal pooled request on the same
        // connection (no reconnect, no close/reset of the pooled connection).
        release.add_permits(1);
        let after = client
            .infer(node_id, infer_request("after-release", 4))
            .await
            .expect("stream slot freed");
        assert!(!after.output.is_empty());
        let snapshot = wait_server_metrics(&node, "after release", |m| {
            m.inference_responses_total == 2 && m.inference_active == 0 && m.streams_active == 0
        })
        .await;
        assert_eq!(snapshot.connections_accepted_total, 1);
        assert_eq!(snapshot.inference_started_total, 2);
        let stats = client.pool_stats();
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 2);
        assert_eq!(stats.connections_open, 1);

        client.close().await;
        wait_server_metrics(&node, "closed", |m| m.connections_active == 0).await;
        node.shutdown().await.expect("shutdown node");
    }

    #[tokio::test]
    async fn open_mux_stream_retries_only_reused_leases_and_maps_errors_to_io() {
        let manifests = worker(116);
        let server_config = IrohServerConfig {
            endpoint: offline_endpoints(),
            io_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(10),
            close_grace: Duration::from_millis(200),
            abuse: AbuseConfig::default(),
            ..Default::default()
        };
        let node = IrohNode::start(
            SecretKey::from_bytes(&[116; 32]),
            server_config,
            worker(116),
            manifests,
        )
        .await
        .expect("start node");
        let node_id = node.node_id();
        let addr = node.addr();
        let client_config = IrohClientConfig {
            endpoint: offline_endpoints(),
            connect_timeout: Duration::from_secs(5),
            manifest_timeout: Duration::from_secs(5),
            infer_timeout: Duration::from_secs(5),
            straggler_grace: Duration::from_millis(200),
            directory_timeout: Duration::from_secs(10),
            pool: ConnectionPoolConfig::default(),
        };
        let client = IrohClient::bind(
            SecretKey::from_bytes(&[117; 32]),
            client_config,
            vec![addr.clone()],
        )
        .await
        .expect("bind client");

        // Fresh lease whose connection is already dead: no reconnect attempt,
        // one opened connection total, error mapped to Io (never Connect).
        let fresh = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("fresh lease");
        assert!(!fresh.reused());
        fresh.connection().close(0u32.into(), b"test-close");
        let error = client
            .open_mux_stream(
                fresh,
                node_id,
                &addr,
                ALPN_INFERENCE_MUX,
                "fresh open failed",
            )
            .await
            .err()
            .expect("fresh open on closed connection must fail");
        match error {
            IrohError::Io(message) => {
                assert!(message.starts_with("fresh open failed: "), "{message}")
            }
            other => panic!("expected Io error, got {other:?}"),
        }
        let stats = client.pool_stats();
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 0);
        assert_eq!(stats.connections_open, 0);

        // Reused lease whose connection dies before open_bi: invalidate + drop +
        // re-acquire + open once succeeds on a new connection.
        let active = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("reconnect after fresh failure");
        assert!(!active.reused());
        let reused = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("reused lease");
        assert!(reused.reused());
        let old_id = reused.connection().stable_id();
        reused.connection().close(0u32.into(), b"test-stale");
        let (new_lease, _send, _recv) = client
            .open_mux_stream(reused, node_id, &addr, ALPN_INFERENCE_MUX, "reused open")
            .await
            .expect("reused lease retry opens on replacement connection");
        assert!(!new_lease.reused());
        assert_ne!(new_lease.connection().stable_id(), old_id);
        let stats = client.pool_stats();
        assert_eq!(stats.connections_opened_total, 3);
        assert_eq!(stats.connections_reused_total, 1);
        assert_eq!(stats.connections_replaced_total, 0);
        assert_eq!(stats.connections_open, 1);

        // Reused lease retry where re-acquire fails (closed pool): error is Io
        // with context, never a raw Connect that could trigger legacy fallback.
        let _third = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("third lease");
        let reused = client
            .pool
            .acquire(node_id, &addr, ALPN_INFERENCE_MUX)
            .await
            .expect("reused third lease");
        assert!(reused.reused());
        reused.connection().close(0u32.into(), b"test-stale-2");
        client.pool.close_all();
        let error = client
            .open_mux_stream(reused, node_id, &addr, ALPN_INFERENCE_MUX, "closed retry")
            .await
            .err()
            .expect("reacquire on closed pool must fail");
        match error {
            IrohError::Io(message) => {
                assert!(
                    message.starts_with("closed retry: reacquire failed: "),
                    "{message}"
                );
                assert!(message.contains("connection pool is closed"), "{message}");
            }
            other => panic!("expected Io error, got {other:?}"),
        }
        client.close().await;
        node.shutdown().await.expect("shutdown node");
    }
}
