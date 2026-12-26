//! iroh server node: serves signed node manifests and inference over QUIC.

use std::net::IpAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use iroh::endpoint::{Connection, RecvStream, SendStream};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, EndpointAddr, EndpointId, SecretKey, TransportAddr};
use tensornet_core::{NodeId, RequestId};
use tensornet_net::{
    DirectoryCache, DirectoryView, InferRequest, InferResponse, MAX_CHUNK_BYTES,
    MAX_DIRECTORY_REVOCATIONS, ManifestError, ManifestSource, MeshDelegation, MeshDirectoryCache,
    MeshError, MeshId, MeshMember, NetError, NodeManifest, NodeService, ObserveOutcome,
    RemoteError, RemoteErrorCode, STREAM_CHANNEL_CAPACITY, SignedMeshInvite, SignedMeshRevocation,
    SignedNodeManifest, SignedRevocation, StreamChunk, WireBody, WireFrame,
    canonicalize_mesh_revocations, read_frame, split_text_chunks, unix_ms_now, write_frame,
};
use tensornet_store::Store;
use tokio::sync::{Notify, mpsc};
use tokio::task::{JoinError, JoinSet};

use crate::abuse::{
    AbortBudget, AbortReservation, ConnectionDenial, ConnectionLimiter, ConnectionPermit,
    RateLimiter, normalize_ip,
};
use crate::cache::DirectoryCacheHandle;
use crate::directory::{
    DirectoryMessage, DirectoryMessageV2, MAX_MANIFESTS_PER_RESPONSE, encode_directory_frame,
    encode_directory_v2_frame, pack_directory_view, read_directory_frame, read_directory_v2_frame,
    write_directory_frame, write_directory_v2_frame,
};
use crate::endpoint::{
    IrohServerConfig, MESH_ALPNS, PUBLIC_ALPNS, bind_endpoint_with_alpns_and_transport,
    server_transport_config,
};
use crate::limiter::{Limiter, Permit};
use crate::mesh::{
    MeshAuth, MeshCacheHandle, MeshDirectoryMessage, MeshSyncRequest, encode_mesh_directory_frame,
    pack_mesh_view, read_mesh_auth_frame, read_mesh_directory_frame, write_mesh_directory_frame,
};
use crate::metrics::{
    ActiveGauges, ServerMetrics, ServerMetricsSnapshot, StreamActivityGuard, bump,
};
use crate::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_MESH, ALPN_DIRECTORY_MESH_MUX, ALPN_DIRECTORY_MUX,
    ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_MESH, ALPN_INFERENCE_MESH_MUX,
    ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM, ALPN_INFERENCE_STREAM_MESH,
    ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_INFERENCE_STREAM_MUX, ALPN_SHARD_MUX, IrohError,
};
use tensornet_net::shard::{ShardReply, ShardResponse, read_shard_request, write_shard_reply};

const APP_CLOSE_PROTOCOL_ERROR: u32 = 1;
const APP_CLOSE_IO_TIMEOUT: u32 = 2;
const APP_CLOSE_OVERLOADED: u32 = 3;
const APP_CLOSE_RATE_LIMITED: u32 = 4;
const APP_CLOSE_INTERNAL: u32 = 5;
const MESH_ADMISSION_DENIED: &str = "mesh admission denied";
const MESH_MEMBERSHIP_INVALID: &str = "mesh membership is revoked or expired";
const DIRECTORY_RATE_LIMITED: &str = "directory rate limit exceeded";
const DIRECTORY_OVERLOADED: &str = "too many in-flight directory requests";
const INFERENCE_RATE_LIMITED: &str = "inference rate limit exceeded";
const ABORT_BUDGET_EXHAUSTED: &str = "inference abort budget exhausted";
const INFERENCE_OVERLOADED: &str = "too many in-flight requests";
const MESH_AUTH_OVERLOADED: &str = "too many in-flight mesh auth requests";
const MESH_AUTH_RATE_LIMITED: &str = "mesh auth rate limit exceeded";
/// Consecutive malformed/reset/read-failed mux streams after which the
/// connection is closed with `APP_CLOSE_PROTOCOL_ERROR`.
const MAX_MUX_MALFORMED_STREAMS: usize = 8;

/// Configuration for a private-mesh server node.
#[derive(Clone, Debug)]
pub struct MeshServerConfig {
    pub invite: SignedMeshInvite,
    pub initial_revocations: Vec<SignedMeshRevocation>,
}

struct MeshNodeState {
    invite: SignedMeshInvite,
    cache: Arc<Mutex<MeshDirectoryCache>>,
}

impl MeshNodeState {
    fn with_cache<R>(&self, observe: impl FnOnce(&mut MeshDirectoryCache) -> R) -> R {
        let mut guard = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        observe(&mut guard)
    }

    fn own_membership_valid_at(&self, node_id: NodeId, now: u64) -> bool {
        self.invite.verify_at(now).is_ok()
            && !self.with_cache(|cache| cache.is_revoked(node_id, self.invite.nonce()))
    }

    fn admit_delegation(
        &self,
        delegation: &MeshDelegation,
        remote_node: NodeId,
        now: u64,
    ) -> Result<NodeId, &'static str> {
        if delegation.delegate != remote_node {
            return Err(MESH_ADMISSION_DENIED);
        }
        if delegation.verify_at(now).is_err() {
            return Err(MESH_ADMISSION_DENIED);
        }
        if delegation.invite.mesh_id() != self.invite.mesh_id() {
            return Err(MESH_ADMISSION_DENIED);
        }
        let invitee = delegation.invite.invitee();
        if self.with_cache(|cache| cache.is_revoked(invitee, delegation.invite.nonce())) {
            return Err(MESH_ADMISSION_DENIED);
        }
        Ok(invitee)
    }
}

struct AbuseState {
    connections: Arc<ConnectionLimiter>,
    inference_limiter: Arc<Limiter>,
    directory_limiter: Arc<Limiter>,
    mesh_auth_limiter: Arc<Limiter>,
    directory_rate: Arc<RateLimiter>,
    mesh_auth_rate: Arc<RateLimiter>,
    inference_rate: Arc<RateLimiter>,
    abort_budget: Arc<AbortBudget>,
    metrics: Arc<ServerMetrics>,
}

impl AbuseState {
    fn new(config: &IrohServerConfig) -> Result<Self, IrohError> {
        let abuse = &config.abuse;
        let max_keys = abuse.max_tracked_rate_keys;
        Ok(Self {
            connections: Arc::new(ConnectionLimiter::new(
                abuse.max_connections,
                abuse.max_connections_per_ip,
                abuse.max_connections_per_key,
            )?),
            inference_limiter: Arc::new(Limiter::new(
                config.max_in_flight_requests,
                config.max_in_flight_per_peer,
                abuse.max_in_flight_per_ip,
            )?),
            directory_limiter: Arc::new(Limiter::new(
                abuse.max_directory_in_flight,
                abuse.max_directory_per_peer,
                abuse.max_directory_per_ip,
            )?),
            mesh_auth_limiter: Arc::new(Limiter::new(
                abuse.max_mesh_auth_in_flight,
                abuse.max_mesh_auth_per_peer,
                abuse.max_mesh_auth_per_ip,
            )?),
            directory_rate: Arc::new(RateLimiter::new(abuse.directory_rate, max_keys)?),
            mesh_auth_rate: Arc::new(RateLimiter::new(abuse.mesh_auth_rate, max_keys)?),
            inference_rate: Arc::new(RateLimiter::new(abuse.inference_rate, max_keys)?),
            abort_budget: Arc::new(AbortBudget::new(abuse.abort_budget, max_keys)?),
            metrics: Arc::new(ServerMetrics::new()),
        })
    }

    fn snapshot(&self) -> ServerMetricsSnapshot {
        self.metrics.snapshot(ActiveGauges {
            connections: self.connections.in_use(),
            directory: self.directory_limiter.in_use(),
            mesh_auth: self.mesh_auth_limiter.in_use(),
            inference: self.inference_limiter.in_use(),
        })
    }
}

fn remote_node_id(connection: &Connection) -> NodeId {
    NodeId::new(*connection.remote_id().as_bytes())
}

/// Extracts the observed peer IP from open direct paths, preferring the
/// selected path; relay-only connections return `None`.
fn connection_ip(connection: &Connection) -> Option<IpAddr> {
    let paths = connection.paths();
    let mut fallback = None;
    for path in paths.iter() {
        if let TransportAddr::Ip(addr) = path.remote_addr() {
            let normalized = normalize_ip(addr.ip());
            if path.is_selected() {
                return Some(normalized);
            }
            if fallback.is_none() {
                fallback = Some(normalized);
            }
        }
    }
    fallback
}

fn overload_error(message: &'static str) -> RemoteError {
    RemoteError::new(None, RemoteErrorCode::Overloaded, message)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MuxProtocol {
    DirectoryV2,
    DirectoryMesh,
    Infer,
    InferStream,
    Shard,
}

enum MuxAuthGate {
    Proceed(Option<Permit>),
    Denied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalWrite {
    Written,
    Stopped,
    Failed,
}

enum WriterOutcome {
    Send(SendStream),
    Stopped,
    Failed,
    ConnectionClosed,
}

enum WriterPoll {
    ConnectionClosed,
    Stopped,
    Delta(Option<String>),
}

enum MuxStreamRace {
    ClientClosed,
    ClientStopped,
    WriterFailed,
    TimedOut,
    ServiceDone(Box<Result<InferResponse, NetError>>),
}

/// Panic-notify guard for the spawned streaming writer task: if the writer
/// unwinds before disarming, wake the stream handler so it can classify the
/// stream as a write failure instead of waiting for the request timeout.
struct WriterPanicGuard {
    notify: Arc<Notify>,
    armed: bool,
}

impl WriterPanicGuard {
    fn new(notify: Arc<Notify>) -> Self {
        Self {
            notify,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WriterPanicGuard {
    fn drop(&mut self) {
        if self.armed && std::thread::panicking() {
            self.notify.notify_one();
        }
    }
}

/// Aborts a spawned task if the owning handler future is dropped (for example
/// when the connection loop shuts down straggler stream tasks).
struct AbortOnDrop(Option<tokio::task::AbortHandle>);

impl AbortOnDrop {
    fn new(handle: tokio::task::AbortHandle) -> Self {
        Self(Some(handle))
    }
}

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// RAII guard that resets a server send stream on drop unless disarmed.
///
/// Used around writers and terminal/directory writes so a panicking or aborted
/// stream task never falls back to `SendStream` drop (graceful `finish()`) and
/// instead explicitly resets the stream to reclaim buffered data and QUIC flow
/// control credit. Callers disarm after a helper that itself finished or reset
/// the stream.
struct SendResetGuard {
    send: Option<SendStream>,
}

impl SendResetGuard {
    fn new(send: SendStream) -> Self {
        Self { send: Some(send) }
    }

    fn stream(&mut self) -> &mut SendStream {
        self.send.as_mut().expect("send stream present")
    }

    fn into_inner(mut self) -> SendStream {
        self.send.take().expect("send stream present")
    }

    fn disarm(&mut self) {
        self.send = None;
    }
}

impl Drop for SendResetGuard {
    fn drop(&mut self) {
        if let Some(send) = self.send.as_mut() {
            let _ = send.reset(0u32.into());
        }
    }
}

/// Exactly-once accounting guard for one started mux inference request.
///
/// Explicit settle methods classify a completed stream; dropping an unsettled
/// guard (task abort, panic, connection-loop shutdown) marks the abort-budget
/// reservation unpaid and classifies the request as client-aborted (or a write
/// failure when a request timeout was already latched), so the quiescent
/// partition invariant holds even when a stream task is aborted.
struct InferenceAccounting {
    metrics: Arc<ServerMetrics>,
    reservation: AbortReservation,
    settled: bool,
    timed_out: bool,
}

impl InferenceAccounting {
    fn new(reservation: AbortReservation, metrics: Arc<ServerMetrics>) -> Self {
        Self {
            metrics,
            reservation,
            settled: false,
            timed_out: false,
        }
    }

    /// Latch a request timeout: consume abort budget and count the timeout once.
    fn mark_timeout(&mut self) {
        if !self.settled && !self.timed_out {
            self.timed_out = true;
            self.reservation.mark_unpaid();
            bump(&self.metrics.inference_timed_out_total);
        }
    }

    fn settle_response(&mut self) {
        if !self.settled {
            self.settled = true;
            bump(&self.metrics.inference_responses_total);
        }
    }

    fn settle_client_aborted(&mut self) {
        if !self.settled {
            self.settled = true;
            self.reservation.mark_unpaid();
            bump(&self.metrics.inference_aborted_by_client_total);
        }
    }

    fn settle_writer_failed(&mut self) {
        if !self.settled {
            self.settled = true;
            self.reservation.mark_unpaid();
            bump(&self.metrics.inference_write_failed_total);
        }
    }

    fn settle_write_failed(&mut self) {
        self.settle_writer_failed();
    }
}

impl Drop for InferenceAccounting {
    fn drop(&mut self) {
        if !self.settled {
            self.settled = true;
            self.reservation.mark_unpaid();
            if self.timed_out {
                bump(&self.metrics.inference_write_failed_total);
            } else {
                bump(&self.metrics.inference_aborted_by_client_total);
            }
        }
    }
}

async fn write_mux_shard_reply_guarded(
    send: SendStream,
    reply: &ShardReply,
    io_timeout: Duration,
) -> TerminalWrite {
    let mut guard = SendResetGuard::new(send);
    let outcome = write_mux_shard_reply(guard.stream(), reply, io_timeout).await;
    guard.disarm();
    outcome
}

async fn write_mux_shard_reply(
    send: &mut SendStream,
    reply: &ShardReply,
    io_timeout: Duration,
) -> TerminalWrite {
    let stopped = send.stopped();
    tokio::pin!(stopped);
    let result = tokio::select! {
        biased;
        _ = &mut stopped => None,
        result = tokio::time::timeout(io_timeout, async {
            write_shard_reply(&mut *send, reply).await.is_ok() && send.finish().is_ok()
        }) => Some(matches!(result, Ok(true))),
    };
    finish_mux_write(send, result)
}

async fn write_mux_terminal(
    send: &mut SendStream,
    frame: &WireFrame,
    io_timeout: Duration,
) -> TerminalWrite {
    let stopped = send.stopped();
    tokio::pin!(stopped);
    let result = tokio::select! {
        biased;
        _ = &mut stopped => None,
        result = tokio::time::timeout(io_timeout, async {
            write_frame(&mut *send, frame).await.is_ok() && send.finish().is_ok()
        }) => Some(matches!(result, Ok(true))),
    };
    finish_mux_write(send, result)
}

async fn write_mux_directory_v2(
    send: &mut SendStream,
    message: &DirectoryMessageV2,
    io_timeout: Duration,
) -> TerminalWrite {
    let stopped = send.stopped();
    tokio::pin!(stopped);
    let result = tokio::select! {
        biased;
        _ = &mut stopped => None,
        result = tokio::time::timeout(io_timeout, async {
            write_directory_v2_frame(&mut *send, message).await.is_ok() && send.finish().is_ok()
        }) => Some(matches!(result, Ok(true))),
    };
    finish_mux_write(send, result)
}

async fn write_mux_mesh_directory(
    send: &mut SendStream,
    message: &MeshDirectoryMessage,
    io_timeout: Duration,
) -> TerminalWrite {
    let stopped = send.stopped();
    tokio::pin!(stopped);
    let result = tokio::select! {
        biased;
        _ = &mut stopped => None,
        result = tokio::time::timeout(io_timeout, async {
            write_mesh_directory_frame(&mut *send, message).await.is_ok() && send.finish().is_ok()
        }) => Some(matches!(result, Ok(true))),
    };
    finish_mux_write(send, result)
}

fn finish_mux_write(send: &mut SendStream, result: Option<bool>) -> TerminalWrite {
    match result {
        Some(true) => TerminalWrite::Written,
        Some(false) => {
            let _ = send.reset(0u32.into());
            TerminalWrite::Failed
        }
        None => {
            let _ = send.reset(0u32.into());
            TerminalWrite::Stopped
        }
    }
}

async fn write_mux_directory_v2_guarded(
    send: SendStream,
    message: &DirectoryMessageV2,
    io_timeout: Duration,
) -> TerminalWrite {
    let mut guard = SendResetGuard::new(send);
    let outcome = write_mux_directory_v2(guard.stream(), message, io_timeout).await;
    guard.disarm();
    outcome
}

async fn write_mux_mesh_directory_guarded(
    send: SendStream,
    message: &MeshDirectoryMessage,
    io_timeout: Duration,
) -> TerminalWrite {
    let mut guard = SendResetGuard::new(send);
    let outcome = write_mux_mesh_directory(guard.stream(), message, io_timeout).await;
    guard.disarm();
    outcome
}

fn abort_mux_stream(send: &mut SendStream, recv: &mut RecvStream) {
    let _ = send.reset(0u32.into());
    let _ = recv.stop(0u32.into());
}

fn reset_mux_malformed(malformed: &AtomicUsize) {
    malformed.store(0, Ordering::Relaxed);
}

struct NodeState {
    node_id: NodeId,
    service: Arc<dyn NodeService>,
    manifests: Arc<dyn ManifestSource>,
    directory: DirectoryCacheHandle,
    mesh: Option<Arc<MeshNodeState>>,
    abuse: AbuseState,
    config: IrohServerConfig,
}

enum InferOutcome {
    ClientClosed,
    TimedOut,
    Service(Box<Result<InferResponse, NetError>>),
}

enum ShardOutcome {
    ClientClosed,
    TimedOut,
    Service(Box<Result<ShardResponse, NetError>>),
}

enum StreamRace {
    ClientClosed,
    WriterFailed,
    TimedOut,
    ServiceDone(Box<Result<InferResponse, NetError>>),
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

async fn load_initial_manifests(
    manifests: &Arc<dyn ManifestSource>,
    node_id: NodeId,
    io_timeout: std::time::Duration,
) -> Result<Vec<SignedNodeManifest>, IrohError> {
    let fetched = tokio::time::timeout(io_timeout, manifests.manifests()).await;
    let initial = match fetched {
        Ok(Ok(manifests)) => manifests,
        Ok(Err(err)) => return Err(IrohError::Manifest(err.to_string())),
        Err(_) => {
            return Err(IrohError::Config(
                "manifest source timed out during startup".to_owned(),
            ));
        }
    };
    validate_served_manifests(initial, node_id).map_err(|err| {
        IrohError::Config(format!(
            "endpoint identity does not match served manifests: {err}"
        ))
    })
}

fn same_manifest_body(a: &NodeManifest, b: &NodeManifest) -> bool {
    a.schema == b.schema
        && a.node_id == b.node_id
        && a.device == b.device
        && a.models == b.models
        && a.engine_digest == b.engine_digest
}

fn observe_source_manifest(
    cache: &mut DirectoryCache,
    own_node_id: NodeId,
    manifest: SignedNodeManifest,
    now: u64,
) -> Result<(), ManifestError> {
    if manifest.manifest.node_id == own_node_id {
        let skip = {
            let cached = cache.cached_manifest(own_node_id);
            cached.is_some_and(|cached| {
                cached.verify_at(now).is_ok()
                    && !cache.is_revoked(own_node_id)
                    && same_manifest_body(&cached.manifest, &manifest.manifest)
            })
        };
        if skip {
            return Ok(());
        }
    }
    cache.observe_manifest(manifest, now).map(|_| ())
}

fn load_directory_cache(state: Option<&Arc<Store>>, now: u64) -> Result<DirectoryCache, IrohError> {
    match state {
        Some(store) => DirectoryCache::load(Arc::clone(store), now)
            .map_err(|err| IrohError::State(format!("cannot load directory state: {err}"))),
        None => Ok(DirectoryCache::new()),
    }
}

fn apply_initial_directory_state(
    mut cache: DirectoryCache,
    manifests: Vec<SignedNodeManifest>,
    revocations: Vec<SignedRevocation>,
    node_id: NodeId,
    now: u64,
) -> Result<DirectoryCache, IrohError> {
    if let Some(pinned) = cache.pinned_node() {
        if pinned != node_id {
            return Err(IrohError::State(
                "directory state belongs to a different node identity".to_owned(),
            ));
        }
    } else {
        cache
            .pin_node(node_id)
            .map_err(|err| IrohError::State(format!("cannot persist directory state: {err}")))?;
    }
    if revocations.len() > MAX_DIRECTORY_REVOCATIONS {
        return Err(IrohError::Revocation(format!(
            "too many initial revocations ({}, max {MAX_DIRECTORY_REVOCATIONS})",
            revocations.len()
        )));
    }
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
            Err(err) if err.is_persistence() => {
                return Err(IrohError::State(
                    "directory state persistence failed".to_owned(),
                ));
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
        match cache.observe_manifest(manifest, now) {
            Ok(_) => {}
            Err(err) if err.is_persistence() => {
                return Err(IrohError::State(
                    "directory state persistence failed".to_owned(),
                ));
            }
            Err(err) => return Err(IrohError::Manifest(err.to_string())),
        }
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

fn validate_mesh_server_config(
    mesh: &MeshServerConfig,
    node_id: NodeId,
    now: u64,
) -> Result<Vec<SignedMeshRevocation>, IrohError> {
    let invite = &mesh.invite;
    if invite.invitee() != node_id {
        return Err(IrohError::Mesh(format!(
            "mesh invite invitee {} does not match node identity {node_id}",
            invite.invitee()
        )));
    }
    invite
        .verify_at(now)
        .map_err(|err| IrohError::Mesh(format!("invalid mesh invite: {err}")))?;
    let mesh_id = invite.mesh_id();
    canonicalize_mesh_revocations(mesh.initial_revocations.clone(), mesh_id, now)
        .map_err(|err| IrohError::Mesh(format!("invalid initial mesh revocation: {err}")))
}

fn map_mesh_state_error(err: MeshError) -> IrohError {
    if err.is_persistence() || matches!(err, MeshError::InvalidState(_)) {
        IrohError::State(format!("mesh state error: {err}"))
    } else {
        IrohError::Mesh(err.to_string())
    }
}

fn load_mesh_cache(
    state: Option<&Arc<Store>>,
    mesh_id: MeshId,
    now: u64,
) -> Result<MeshDirectoryCache, IrohError> {
    match state {
        Some(store) => MeshDirectoryCache::load(Arc::clone(store), mesh_id, now)
            .map_err(|err| IrohError::State(format!("cannot load mesh state: {err}"))),
        None => Ok(MeshDirectoryCache::new(mesh_id)),
    }
}

fn apply_initial_mesh_state(
    mut cache: MeshDirectoryCache,
    invite: &SignedMeshInvite,
    revocations: Vec<SignedMeshRevocation>,
    node_id: NodeId,
    now: u64,
) -> Result<MeshDirectoryCache, IrohError> {
    match cache.pinned_self() {
        None => cache
            .pin_self(node_id, invite.nonce())
            .map_err(map_mesh_state_error)?,
        Some((pinned_node, pinned_nonce)) => {
            if pinned_node != node_id {
                return Err(IrohError::State(
                    "mesh state belongs to a different node identity".to_owned(),
                ));
            }
            if pinned_nonce != invite.nonce() {
                cache
                    .rotate_pinned_invite(node_id, invite.nonce())
                    .map_err(map_mesh_state_error)?;
            }
        }
    }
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
                return Err(IrohError::Mesh("mesh revocation cache is full".to_owned()));
            }
            Err(err) if err.is_persistence() => {
                return Err(IrohError::State("mesh state persistence failed".to_owned()));
            }
            Err(err) => return Err(IrohError::Mesh(err.to_string())),
        }
    }
    if cache.is_revoked(node_id, invite.nonce()) {
        return Err(IrohError::Mesh(
            "cannot start a node whose mesh membership is revoked".to_owned(),
        ));
    }
    Ok(cache)
}

fn observe_own_mesh_members(
    cache: &Arc<Mutex<MeshDirectoryCache>>,
    invite: &SignedMeshInvite,
    node_id: NodeId,
    manifests: Vec<SignedNodeManifest>,
    now: u64,
) -> Result<(), IrohError> {
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for manifest in manifests {
        if manifest.manifest.node_id != node_id {
            continue;
        }
        let skip = {
            let cached = guard.member(node_id);
            cached.is_some_and(|member| {
                member.verify_at(invite.mesh_id(), now).is_ok()
                    && !guard.is_revoked(node_id, invite.nonce())
                    && member.invite == *invite
                    && same_manifest_body(&member.manifest.manifest, &manifest.manifest)
            })
        };
        if skip {
            continue;
        }
        let member = MeshMember {
            invite: invite.clone(),
            manifest,
        };
        match guard.observe_member(member, now) {
            Ok(_) => {}
            Err(err) if err.is_persistence() => {
                return Err(IrohError::State("mesh state persistence failed".to_owned()));
            }
            Err(err) => {
                return Err(IrohError::Mesh(format!(
                    "own mesh member is invalid: {err}"
                )));
            }
        }
    }
    if guard.pinned_member_active(now) {
        Ok(())
    } else if !guard.is_revoked(node_id, invite.nonce()) {
        Err(IrohError::Mesh(
            "own mesh member is unavailable or invalid".to_owned(),
        ))
    } else {
        Err(IrohError::Mesh(
            "cannot start a node whose mesh membership is revoked".to_owned(),
        ))
    }
}

impl NodeState {
    fn with_directory<R>(&self, observe: impl FnOnce(&mut DirectoryCache) -> R) -> R {
        let mut guard = self.directory.lock();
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

    fn metrics(&self) -> ServerMetricsSnapshot {
        self.abuse.snapshot()
    }

    fn admit_connection(
        &self,
        connection: &Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
    ) -> Option<ConnectionPermit> {
        match self.abuse.connections.try_acquire(client_ip, remote_node) {
            Ok(permit) => {
                bump(&self.abuse.metrics.connections_accepted_total);
                Some(permit)
            }
            Err(denial) => {
                let counter = match denial {
                    ConnectionDenial::Global => {
                        &self.abuse.metrics.connections_rejected_global_total
                    }
                    ConnectionDenial::PerIp => {
                        &self.abuse.metrics.connections_rejected_per_ip_total
                    }
                    ConnectionDenial::PerKey => {
                        &self.abuse.metrics.connections_rejected_per_key_total
                    }
                };
                bump(counter);
                connection.close(APP_CLOSE_OVERLOADED.into(), b"connection limit");
                None
            }
        }
    }

    fn begin_mesh_auth(
        &self,
        connection: &Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
    ) -> Option<Permit> {
        bump(&self.abuse.metrics.mesh_auth_attempts_total);
        let permit = match self
            .abuse
            .mesh_auth_limiter
            .try_acquire(remote_node, client_ip)
        {
            Some(permit) => permit,
            None => {
                bump(&self.abuse.metrics.mesh_auth_overloaded_total);
                connection.close(APP_CLOSE_OVERLOADED.into(), b"mesh auth overloaded");
                return None;
            }
        };
        if self
            .abuse
            .mesh_auth_rate
            .try_acquire(client_ip, remote_node, Instant::now())
            .is_err()
        {
            drop(permit);
            bump(&self.abuse.metrics.mesh_auth_rate_limited_total);
            connection.close(APP_CLOSE_RATE_LIMITED.into(), b"mesh auth rate limit");
            return None;
        }
        Some(permit)
    }

    fn begin_directory(
        &self,
        client_ip: Option<IpAddr>,
        key: NodeId,
    ) -> Result<Permit, &'static str> {
        let permit = match self.abuse.directory_limiter.try_acquire(key, client_ip) {
            Some(permit) => permit,
            None => {
                bump(&self.abuse.metrics.directory_overloaded_total);
                return Err(DIRECTORY_OVERLOADED);
            }
        };
        if self
            .abuse
            .directory_rate
            .try_acquire(client_ip, key, Instant::now())
            .is_err()
        {
            drop(permit);
            bump(&self.abuse.metrics.directory_rate_limited_total);
            return Err(DIRECTORY_RATE_LIMITED);
        }
        bump(&self.abuse.metrics.directory_started_total);
        Ok(permit)
    }

    fn begin_inference(
        &self,
        client_ip: Option<IpAddr>,
        key: NodeId,
    ) -> Result<(Permit, AbortReservation), &'static str> {
        let permit = match self.abuse.inference_limiter.try_acquire(key, client_ip) {
            Some(permit) => permit,
            None => {
                bump(&self.abuse.metrics.inference_overloaded_total);
                return Err(INFERENCE_OVERLOADED);
            }
        };
        let reservation = match self
            .abuse
            .abort_budget
            .try_reserve(client_ip, key, Instant::now())
        {
            Ok(reservation) => reservation,
            Err(_) => {
                drop(permit);
                bump(&self.abuse.metrics.inference_abort_budget_rejected_total);
                return Err(ABORT_BUDGET_EXHAUSTED);
            }
        };
        if self
            .abuse
            .inference_rate
            .try_acquire(client_ip, key, Instant::now())
            .is_err()
        {
            drop(reservation);
            drop(permit);
            bump(&self.abuse.metrics.inference_rate_limited_total);
            return Err(INFERENCE_RATE_LIMITED);
        }
        bump(&self.abuse.metrics.inference_started_total);
        Ok((permit, reservation))
    }

    async fn write_terminal(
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

    async fn run_infer_cancellable(
        &self,
        connection: &Connection,
        request: InferRequest,
    ) -> InferOutcome {
        let mut service = std::pin::pin!(self.service.infer(request));
        let deadline = tokio::time::Instant::now() + self.config.request_timeout;
        tokio::select! {
            biased;
            _ = connection.closed() => InferOutcome::ClientClosed,
            result = tokio::time::timeout_at(deadline, &mut service) => match result {
                Ok(service_result) => InferOutcome::Service(Box::new(service_result)),
                Err(_) => InferOutcome::TimedOut,
            },
        }
    }

    fn denial_error(&self, request_id: RequestId, message: &'static str) -> WireFrame {
        WireFrame::new(WireBody::Error(RemoteError::new(
            Some(request_id),
            RemoteErrorCode::HandlerFailed,
            message,
        )))
    }

    fn service_denial_message(&self) -> Option<&'static str> {
        if let Some(mesh) = self.mesh.as_ref() {
            let valid =
                unix_ms_now().is_ok_and(|now| mesh.own_membership_valid_at(self.node_id, now));
            if valid {
                None
            } else {
                Some(MESH_MEMBERSHIP_INVALID)
            }
        } else if self.own_identity_revoked() {
            Some("node identity is revoked")
        } else {
            None
        }
    }

    fn mesh_inference_admission(
        &self,
        remote_node: NodeId,
        auth: &MeshAuth,
    ) -> Result<Option<NodeId>, &'static str> {
        let Some(mesh) = self.mesh.as_ref() else {
            return Ok(None);
        };
        let now = unix_ms_now().map_err(|_| MESH_ADMISSION_DENIED)?;
        if !mesh.own_membership_valid_at(self.node_id, now) {
            return Err(MESH_MEMBERSHIP_INVALID);
        }
        let invitee = mesh.admit_delegation(&auth.delegation, remote_node, now)?;
        Ok(Some(invitee))
    }

    fn mesh_directory_admission(
        &self,
        remote_node: NodeId,
        request: &MeshSyncRequest,
    ) -> Result<NodeId, RemoteError> {
        let Some(mesh) = self.mesh.as_ref() else {
            return Err(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "mesh mode is not configured",
            ));
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return Err(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        if !mesh.own_membership_valid_at(self.node_id, now) {
            return Err(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                MESH_MEMBERSHIP_INVALID,
            ));
        }
        if request.offers.mesh_id != mesh.invite.mesh_id() {
            return Err(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "mesh id mismatch",
            ));
        }
        mesh.admit_delegation(&request.delegation, remote_node, now)
            .map_err(|message| RemoteError::new(None, RemoteErrorCode::HandlerFailed, message))
    }

    async fn mesh_directory_response_after_admission(
        &self,
        request: MeshSyncRequest,
        caller_invitee: NodeId,
    ) -> MeshDirectoryMessage {
        let Some(mesh) = self.mesh.clone() else {
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "mesh mode is not configured",
            ));
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        let merge = mesh.with_cache(|cache| cache.merge_view(request.offers, now));
        let outcome = match merge {
            Ok(outcome) => outcome,
            Err(MeshError::Persistence(_) | MeshError::InvalidState(_)) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    "mesh state persistence failed",
                ));
            }
            Err(_) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "mesh id mismatch",
                ));
            }
        };
        let caller_revoked = outcome
            .revokes_member(caller_invitee, request.delegation.invite.nonce())
            || mesh.with_cache(|cache| {
                cache.is_revoked(caller_invitee, request.delegation.invite.nonce())
            });
        if caller_revoked {
            bump(&self.abuse.metrics.mesh_auth_denied_total);
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                MESH_ADMISSION_DENIED,
            ));
        }
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        if outcome.revokes_member(self.node_id, mesh.invite.nonce())
            || !mesh.own_membership_valid_at(self.node_id, now)
        {
            bump(&self.abuse.metrics.mesh_auth_denied_total);
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                MESH_MEMBERSHIP_INVALID,
            ));
        }
        let manifests = match self.fresh_source_manifests().await {
            Ok(manifests) => manifests,
            Err(message) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    message,
                ));
            }
        };
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("clock error: {err}"),
                ));
            }
        };
        if let Err(err) =
            observe_own_mesh_members(&mesh.cache, &mesh.invite, self.node_id, manifests, now)
        {
            if matches!(err, IrohError::State(_)) {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    "mesh state persistence failed",
                ));
            }
            return if mesh.own_membership_valid_at(self.node_id, now) {
                MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    "own mesh member unavailable",
                ))
            } else {
                bump(&self.abuse.metrics.mesh_auth_denied_total);
                MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::HandlerFailed,
                    MESH_MEMBERSHIP_INVALID,
                ))
            };
        }
        // Re-check own membership and snapshot under one lock so a concurrent
        // shared-cache revocation cannot make the snapshot omit the pinned own
        // member while still reporting membership valid.
        let (view, own_valid, own_active) = mesh.with_cache(|cache| {
            let own_valid = mesh.invite.verify_at(now).is_ok()
                && !cache.is_revoked(self.node_id, mesh.invite.nonce());
            let own_active = cache.pinned_member_active(now);
            (cache.directory_view_at(now), own_valid, own_active)
        });
        if !own_valid {
            bump(&self.abuse.metrics.mesh_auth_denied_total);
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                MESH_MEMBERSHIP_INVALID,
            ));
        }
        if !own_active {
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "own mesh member unavailable",
            ));
        }
        let packed = match pack_mesh_view(view, Some(self.node_id), |candidate| {
            encode_mesh_directory_frame(&MeshDirectoryMessage::SyncResponse(candidate.clone()))
                .map(|_| ())
        }) {
            Ok(packed) => packed,
            Err(err) => {
                return MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::Internal,
                    format!("mesh directory packing failed: {err}"),
                ));
            }
        };
        if !packed
            .members
            .iter()
            .any(|member| member.node_id() == self.node_id)
        {
            return MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "own mesh member unavailable",
            ));
        }
        MeshDirectoryMessage::SyncResponse(packed)
    }

    async fn handle_mesh_directory(&self, connection: Connection) {
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
        let mesh_auth_permit = match self.begin_mesh_auth(&connection, remote_node, client_ip) {
            Some(permit) => permit,
            None => return,
        };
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
        let _stream_guard = self.abuse.metrics.begin_stream();
        let message = match tokio::time::timeout(
            self.config.io_timeout,
            read_mesh_directory_frame(&mut recv),
        )
        .await
        {
            Ok(Ok(Some(message))) => message,
            Ok(Ok(None)) | Ok(Err(_)) => {
                connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                return;
            }
            Err(_) => {
                connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                return;
            }
        };
        let response = match message {
            MeshDirectoryMessage::SyncRequest(request) => {
                match self.mesh_directory_admission(remote_node, &request) {
                    Ok(invitee) => {
                        drop(mesh_auth_permit);
                        match self.begin_directory(client_ip, invitee) {
                            Ok(permit) => {
                                let response = self
                                    .mesh_directory_response_after_admission(request, invitee)
                                    .await;
                                drop(permit);
                                response
                            }
                            Err(message) => MeshDirectoryMessage::Error(overload_error(message)),
                        }
                    }
                    Err(remote) => {
                        if remote.code == RemoteErrorCode::HandlerFailed {
                            bump(&self.abuse.metrics.mesh_auth_denied_total);
                        }
                        drop(mesh_auth_permit);
                        MeshDirectoryMessage::Error(remote)
                    }
                }
            }
            _ => {
                drop(mesh_auth_permit);
                MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected a mesh directory sync request",
                ))
            }
        };
        if !matches!(
            tokio::time::timeout(
                self.config.io_timeout,
                write_mesh_directory_frame(&mut send, &response)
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

    async fn handle_infer(&self, connection: Connection) {
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
        let mesh_auth_permit = if self.mesh.is_some() {
            match self.begin_mesh_auth(&connection, remote_node, client_ip) {
                Some(permit) => Some(permit),
                None => return,
            }
        } else {
            None
        };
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
        let _stream_guard = self.abuse.metrics.begin_stream();
        let mesh_auth = if self.mesh.is_some() {
            match tokio::time::timeout(self.config.io_timeout, read_mesh_auth_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(auth))) => Some(auth),
                Ok(Ok(None)) | Ok(Err(_)) => {
                    connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            }
        } else {
            None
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
                drop(mesh_auth_permit);
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected an inference request frame",
                )));
                if self.write_terminal(&connection, send, &response).await {
                    self.finish_connection(&connection).await;
                }
                return;
            }
        };
        let (limiter_key, mesh_denial) = match (self.mesh.as_ref(), mesh_auth.as_ref()) {
            (Some(_), Some(auth)) => match self.mesh_inference_admission(remote_node, auth) {
                Ok(Some(invitee)) => (invitee, None),
                Ok(None) => (remote_node, None),
                Err(message) => {
                    bump(&self.abuse.metrics.mesh_auth_denied_total);
                    (remote_node, Some(message))
                }
            },
            _ => (remote_node, None),
        };
        drop(mesh_auth_permit);
        let request_id = request.request_id.clone();
        if let Some(message) = mesh_denial {
            let response = self.denial_error(request_id, message);
            if self.write_terminal(&connection, send, &response).await {
                self.finish_connection(&connection).await;
            }
            return;
        }
        if let Some(message) = self.service_denial_message() {
            let response = self.denial_error(request_id, message);
            if self.write_terminal(&connection, send, &response).await {
                self.finish_connection(&connection).await;
            }
            return;
        }
        let (permit, mut reservation) = match self.begin_inference(client_ip, limiter_key) {
            Ok(admitted) => admitted,
            Err(message) => {
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Overloaded,
                    message,
                )));
                if self.write_terminal(&connection, send, &response).await {
                    self.finish_connection(&connection).await;
                }
                return;
            }
        };

        let outcome = self.run_infer_cancellable(&connection, request).await;
        let response = match outcome {
            InferOutcome::ClientClosed => {
                reservation.mark_unpaid();
                bump(&self.abuse.metrics.inference_aborted_by_client_total);
                drop(permit);
                drop(reservation);
                return;
            }
            InferOutcome::TimedOut => {
                reservation.mark_unpaid();
                bump(&self.abuse.metrics.inference_timed_out_total);
                WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::GenerationFailed,
                    "inference request timed out",
                )))
            }
            InferOutcome::Service(result) => match *result {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(NetError::Handler(message)) => WireFrame::new(WireBody::Error(
                    RemoteError::new(Some(request_id), RemoteErrorCode::HandlerFailed, message),
                )),
                Err(other) => WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Internal,
                    other.to_string(),
                ))),
            },
        };
        let written = self.write_terminal(&connection, send, &response).await;
        drop(permit);
        if written {
            bump(&self.abuse.metrics.inference_responses_total);
        } else {
            reservation.mark_unpaid();
            bump(&self.abuse.metrics.inference_write_failed_total);
        }
        drop(reservation);
        if written {
            self.finish_connection(&connection).await;
        }
    }

    async fn handle_infer_stream(&self, connection: Connection) {
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
        let mesh_auth_permit = if self.mesh.is_some() {
            match self.begin_mesh_auth(&connection, remote_node, client_ip) {
                Some(permit) => Some(permit),
                None => return,
            }
        } else {
            None
        };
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
        let _stream_guard = self.abuse.metrics.begin_stream();
        let mesh_auth = if self.mesh.is_some() {
            match tokio::time::timeout(self.config.io_timeout, read_mesh_auth_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(auth))) => Some(auth),
                Ok(Ok(None)) | Ok(Err(_)) => {
                    connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
                    return;
                }
                Err(_) => {
                    connection.close(APP_CLOSE_IO_TIMEOUT.into(), b"io timeout");
                    return;
                }
            }
        } else {
            None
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
                drop(mesh_auth_permit);
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected an inference request frame",
                )));
                if self.write_terminal(&connection, send, &response).await {
                    self.finish_connection(&connection).await;
                }
                return;
            }
        };
        let (limiter_key, mesh_denial) = match (self.mesh.as_ref(), mesh_auth.as_ref()) {
            (Some(_), Some(auth)) => match self.mesh_inference_admission(remote_node, auth) {
                Ok(Some(invitee)) => (invitee, None),
                Ok(None) => (remote_node, None),
                Err(message) => {
                    bump(&self.abuse.metrics.mesh_auth_denied_total);
                    (remote_node, Some(message))
                }
            },
            _ => (remote_node, None),
        };
        drop(mesh_auth_permit);
        let request_id = request.request_id.clone();
        if let Some(message) = mesh_denial {
            let response = self.denial_error(request_id, message);
            if self.write_terminal(&connection, send, &response).await {
                self.finish_connection(&connection).await;
            }
            return;
        }
        if let Some(message) = self.service_denial_message() {
            let response = self.denial_error(request_id, message);
            if self.write_terminal(&connection, send, &response).await {
                self.finish_connection(&connection).await;
            }
            return;
        }
        let (permit, mut reservation) = match self.begin_inference(client_ip, limiter_key) {
            Ok(admitted) => admitted,
            Err(message) => {
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Overloaded,
                    message,
                )));
                if self.write_terminal(&connection, send, &response).await {
                    self.finish_connection(&connection).await;
                }
                return;
            }
        };

        let (delta_tx, mut delta_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let writer_failed = Arc::new(Notify::new());
        let writer_failed_task = Arc::clone(&writer_failed);
        let io_timeout = self.config.io_timeout;
        let writer_connection = connection.clone();
        let write_request_id = request_id.clone();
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
                        writer_failed_task.notify_one();
                        return None;
                    }
                }
            }
            Some(send)
        });

        let deadline = tokio::time::Instant::now() + self.config.request_timeout;
        let mut service_fut = Box::pin(self.service.infer_stream(request, delta_tx));
        let raced = tokio::select! {
            biased;
            _ = connection.closed() => StreamRace::ClientClosed,
            () = writer_failed.notified() => StreamRace::WriterFailed,
            result = tokio::time::timeout_at(deadline, &mut service_fut) => match result {
                Ok(service_result) => StreamRace::ServiceDone(Box::new(service_result)),
                Err(_) => StreamRace::TimedOut,
            },
        };
        let raced = match raced {
            StreamRace::ClientClosed => {
                reservation.mark_unpaid();
                bump(&self.abuse.metrics.inference_aborted_by_client_total);
                drop(service_fut);
                writer.abort();
                let _ = writer.await;
                drop(permit);
                drop(reservation);
                return;
            }
            StreamRace::WriterFailed => {
                reservation.mark_unpaid();
                bump(&self.abuse.metrics.inference_write_failed_total);
                drop(service_fut);
                writer.abort();
                let _ = writer.await;
                connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"stream write failed");
                drop(permit);
                drop(reservation);
                return;
            }
            other => other,
        };
        if matches!(&raced, StreamRace::TimedOut) {
            reservation.mark_unpaid();
            bump(&self.abuse.metrics.inference_timed_out_total);
        }
        drop(service_fut);
        let Some(send) = writer.await.ok().flatten() else {
            reservation.mark_unpaid();
            bump(&self.abuse.metrics.inference_write_failed_total);
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"stream write failed");
            drop(permit);
            drop(reservation);
            return;
        };
        let terminal = match raced {
            StreamRace::TimedOut => WireFrame::new(WireBody::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::GenerationFailed,
                "inference request timed out",
            ))),
            StreamRace::ServiceDone(result) => match *result {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(NetError::Handler(message)) => WireFrame::new(WireBody::Error(
                    RemoteError::new(Some(request_id), RemoteErrorCode::HandlerFailed, message),
                )),
                Err(other) => WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Internal,
                    other.to_string(),
                ))),
            },
            StreamRace::ClientClosed | StreamRace::WriterFailed => {
                unreachable!("abort branches handled above")
            }
        };
        let written = self.write_terminal(&connection, send, &terminal).await;
        drop(permit);
        if written {
            bump(&self.abuse.metrics.inference_responses_total);
        } else {
            reservation.mark_unpaid();
            bump(&self.abuse.metrics.inference_write_failed_total);
        }
        drop(reservation);
        if written {
            self.finish_connection(&connection).await;
        }
    }

    async fn send_mux_mesh_auth_denial(
        &self,
        kind: MuxProtocol,
        message: &'static str,
        send: &mut SendStream,
        recv: &mut RecvStream,
    ) {
        match kind {
            MuxProtocol::DirectoryMesh => {
                let response = MeshDirectoryMessage::Error(overload_error(message));
                let _ = write_mux_mesh_directory(send, &response, self.config.io_timeout).await;
            }
            MuxProtocol::Infer | MuxProtocol::InferStream => {
                let frame = WireFrame::new(WireBody::Error(overload_error(message)));
                let _ = write_mux_terminal(send, &frame, self.config.io_timeout).await;
            }
            MuxProtocol::DirectoryV2 | MuxProtocol::Shard => {}
        }
        let _ = recv.stop(0u32.into());
    }

    async fn mux_mesh_auth_gate(
        &self,
        kind: MuxProtocol,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        send: &mut SendStream,
        recv: &mut RecvStream,
    ) -> MuxAuthGate {
        if self.mesh.is_none() {
            return MuxAuthGate::Proceed(None);
        }
        bump(&self.abuse.metrics.mesh_auth_attempts_total);
        let permit = match self
            .abuse
            .mesh_auth_limiter
            .try_acquire(remote_node, client_ip)
        {
            Some(permit) => permit,
            None => {
                bump(&self.abuse.metrics.mesh_auth_overloaded_total);
                self.send_mux_mesh_auth_denial(kind, MESH_AUTH_OVERLOADED, send, recv)
                    .await;
                return MuxAuthGate::Denied;
            }
        };
        if self
            .abuse
            .mesh_auth_rate
            .try_acquire(client_ip, remote_node, Instant::now())
            .is_err()
        {
            drop(permit);
            bump(&self.abuse.metrics.mesh_auth_rate_limited_total);
            self.send_mux_mesh_auth_denial(kind, MESH_AUTH_RATE_LIMITED, send, recv)
                .await;
            return MuxAuthGate::Denied;
        }
        MuxAuthGate::Proceed(Some(permit))
    }

    fn mux_stream_read_failed(
        &self,
        connection: &Connection,
        send: &mut SendStream,
        recv: &mut RecvStream,
        malformed: &AtomicUsize,
    ) {
        abort_mux_stream(send, recv);
        let count = malformed.fetch_add(1, Ordering::Relaxed) + 1;
        if count >= MAX_MUX_MALFORMED_STREAMS && connection.close_reason().is_none() {
            connection.close(APP_CLOSE_PROTOCOL_ERROR.into(), b"protocol error");
        }
    }

    fn close_mux_internal(&self, connection: &Connection) {
        if connection.close_reason().is_none() {
            connection.close(APP_CLOSE_INTERNAL.into(), b"internal error");
        }
    }

    fn mux_task_panicked(result: &Result<(), JoinError>) -> bool {
        matches!(result, Err(err) if err.is_panic())
    }

    async fn serve_mux_connection(self: &Arc<Self>, connection: Connection, kind: MuxProtocol) {
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
        let malformed = Arc::new(AtomicUsize::new(0));
        let mut tasks: JoinSet<()> = JoinSet::new();
        let mut idle = false;
        loop {
            let mut panicked = false;
            while let Some(result) = tasks.try_join_next() {
                if Self::mux_task_panicked(&result) {
                    panicked = true;
                }
            }
            if panicked {
                self.close_mux_internal(&connection);
                break;
            }
            if tasks.len() >= self.config.max_concurrent_streams {
                tokio::select! {
                    biased;
                    _ = connection.closed() => break,
                    result = tasks.join_next() => match result {
                        Some(result) => {
                            if Self::mux_task_panicked(&result) {
                                self.close_mux_internal(&connection);
                                break;
                            }
                        }
                        None => break,
                    },
                }
                continue;
            }
            if tasks.is_empty() {
                tokio::select! {
                    biased;
                    _ = connection.closed() => break,
                    accepted = connection.accept_bi() => match accepted {
                        Ok((send, recv)) => {
                            let stream_ip = connection_ip(&connection);
                            self.spawn_mux_stream(
                                &connection,
                                remote_node,
                                stream_ip,
                                kind,
                                send,
                                recv,
                                Arc::clone(&malformed),
                                &mut tasks,
                            );
                        }
                        Err(_) => break,
                    },
                    () = tokio::time::sleep(self.config.connection_idle_timeout) => {
                        idle = true;
                        break;
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    _ = connection.closed() => break,
                    accepted = connection.accept_bi() => match accepted {
                        Ok((send, recv)) => {
                            let stream_ip = connection_ip(&connection);
                            self.spawn_mux_stream(
                                &connection,
                                remote_node,
                                stream_ip,
                                kind,
                                send,
                                recv,
                                Arc::clone(&malformed),
                                &mut tasks,
                            );
                        }
                        Err(_) => break,
                    },
                    result = tasks.join_next() => match result {
                        Some(result) => {
                            if Self::mux_task_panicked(&result) {
                                self.close_mux_internal(&connection);
                                break;
                            }
                        }
                        None => break,
                    },
                }
            }
        }
        if idle {
            if connection.close_reason().is_none() {
                connection.close(0u32.into(), b"idle");
                bump(&self.abuse.metrics.connections_idle_closed_total);
            }
            return;
        }
        let grace_deadline = tokio::time::Instant::now() + self.config.close_grace;
        let mut drain_panicked = false;
        loop {
            match tokio::time::timeout_at(grace_deadline, tasks.join_next()).await {
                Ok(Some(result)) => {
                    if Self::mux_task_panicked(&result) {
                        drain_panicked = true;
                        break;
                    }
                }
                Ok(None) => break,
                Err(_) => break,
            }
        }
        if drain_panicked {
            self.close_mux_internal(&connection);
        }
        if !tasks.is_empty() {
            tasks.shutdown().await;
        }
        if connection.close_reason().is_none() {
            connection.close(0u32.into(), b"done");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_mux_stream(
        self: &Arc<Self>,
        connection: &Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        kind: MuxProtocol,
        send: SendStream,
        recv: RecvStream,
        malformed: Arc<AtomicUsize>,
        tasks: &mut JoinSet<()>,
    ) {
        let stream_guard = self.abuse.metrics.begin_stream();
        let state = Arc::clone(self);
        let connection = connection.clone();
        tasks.spawn(async move {
            state
                .handle_mux_stream(
                    connection,
                    remote_node,
                    client_ip,
                    kind,
                    send,
                    recv,
                    malformed,
                    stream_guard,
                )
                .await;
        });
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_mux_stream(
        &self,
        connection: Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        kind: MuxProtocol,
        send: SendStream,
        recv: RecvStream,
        malformed: Arc<AtomicUsize>,
        _stream_guard: StreamActivityGuard,
    ) {
        match kind {
            MuxProtocol::DirectoryV2 => {
                self.handle_mux_directory_v2(connection, send, recv, &malformed)
                    .await;
            }
            MuxProtocol::DirectoryMesh => {
                self.handle_mux_directory_mesh(
                    connection,
                    remote_node,
                    client_ip,
                    send,
                    recv,
                    &malformed,
                )
                .await;
            }
            MuxProtocol::Infer => {
                self.handle_mux_infer(connection, remote_node, client_ip, send, recv, &malformed)
                    .await;
            }
            MuxProtocol::InferStream => {
                self.handle_mux_infer_stream(
                    connection,
                    remote_node,
                    client_ip,
                    send,
                    recv,
                    &malformed,
                )
                .await;
            }
            MuxProtocol::Shard => {
                self.handle_mux_shard(connection, remote_node, client_ip, send, recv, &malformed)
                    .await;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_mux_shard(
        &self,
        connection: Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        mut send: SendStream,
        mut recv: RecvStream,
        malformed: &AtomicUsize,
    ) {
        let request =
            match tokio::time::timeout(self.config.io_timeout, read_shard_request(&mut recv)).await
            {
                Ok(Ok(Some(request))) => {
                    reset_mux_malformed(malformed);
                    request
                }
                _ => {
                    self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                    return;
                }
            };
        let request_id = request.request_id().clone();
        if let Some(message) = self.service_denial_message() {
            let reply = ShardReply::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::HandlerFailed,
                message,
            ));
            let _ = write_mux_shard_reply_guarded(send, &reply, self.config.io_timeout).await;
            return;
        }
        let (permit, reservation) = match self.begin_inference(client_ip, remote_node) {
            Ok(admitted) => admitted,
            Err(message) => {
                let reply = ShardReply::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Overloaded,
                    message,
                ));
                let _ = write_mux_shard_reply_guarded(send, &reply, self.config.io_timeout).await;
                return;
            }
        };
        let mut accounting = InferenceAccounting::new(reservation, Arc::clone(&self.abuse.metrics));
        let mut send_guard = SendResetGuard::new(send);
        let outcome = self
            .run_shard_mux_cancellable(&connection, send_guard.stream(), remote_node, request)
            .await;
        let mut reply = match outcome {
            ShardOutcome::ClientClosed => {
                let _ = send_guard.stream().reset(0u32.into());
                send_guard.disarm();
                let _ = recv.stop(0u32.into());
                accounting.settle_client_aborted();
                drop(permit);
                return;
            }
            ShardOutcome::TimedOut => {
                accounting.mark_timeout();
                ShardReply::Error(RemoteError::new(
                    Some(request_id.clone()),
                    RemoteErrorCode::GenerationFailed,
                    "shard request timed out",
                ))
            }
            ShardOutcome::Service(result) => match *result {
                Ok(response) => ShardReply::Ok(response),
                Err(NetError::Handler(message)) => ShardReply::Error(RemoteError::new(
                    Some(request_id.clone()),
                    RemoteErrorCode::HandlerFailed,
                    message,
                )),
                Err(other) => ShardReply::Error(RemoteError::new(
                    Some(request_id.clone()),
                    RemoteErrorCode::Internal,
                    other.to_string(),
                )),
            },
        };
        if reply.validate().is_err() {
            reply = ShardReply::Error(RemoteError::new(
                Some(request_id),
                RemoteErrorCode::Internal,
                "shard response validation failed",
            ));
        }
        let written =
            write_mux_shard_reply(send_guard.stream(), &reply, self.config.io_timeout).await;
        send_guard.disarm();
        drop(permit);
        match written {
            TerminalWrite::Written => accounting.settle_response(),
            TerminalWrite::Stopped => accounting.settle_client_aborted(),
            TerminalWrite::Failed => accounting.settle_write_failed(),
        }
    }

    async fn run_shard_mux_cancellable(
        &self,
        connection: &Connection,
        send: &SendStream,
        caller: NodeId,
        request: tensornet_net::shard::ShardRequest,
    ) -> ShardOutcome {
        let mut stopped = std::pin::pin!(send.stopped());
        let mut service = std::pin::pin!(self.service.shard_from(caller, request));
        let deadline = tokio::time::Instant::now() + self.config.request_timeout;
        tokio::select! {
            biased;
            _ = connection.closed() => ShardOutcome::ClientClosed,
            _ = &mut stopped => ShardOutcome::ClientClosed,
            result = tokio::time::timeout_at(deadline, &mut service) => match result {
                Ok(service_result) => ShardOutcome::Service(Box::new(service_result)),
                Err(_) => ShardOutcome::TimedOut,
            },
        }
    }

    async fn handle_mux_directory_v2(
        &self,
        connection: Connection,
        mut send: SendStream,
        mut recv: RecvStream,
        malformed: &AtomicUsize,
    ) {
        let client_ip = connection_ip(&connection);
        let remote_node = remote_node_id(&connection);
        let message =
            match tokio::time::timeout(self.config.io_timeout, read_directory_v2_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(message))) => {
                    reset_mux_malformed(malformed);
                    message
                }
                _ => {
                    self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                    return;
                }
            };
        let response = match message {
            DirectoryMessageV2::SyncRequest(offers) => {
                match self.begin_directory(client_ip, remote_node) {
                    Ok(permit) => {
                        let response = self.directory_v2_response(offers).await;
                        drop(permit);
                        response
                    }
                    Err(message) => DirectoryMessageV2::Error(overload_error(message)),
                }
            }
            _ => DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::InvalidRequest,
                "expected a directory sync request",
            )),
        };
        let _ = write_mux_directory_v2_guarded(send, &response, self.config.io_timeout).await;
    }

    async fn handle_mux_directory_mesh(
        &self,
        connection: Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        mut send: SendStream,
        mut recv: RecvStream,
        malformed: &AtomicUsize,
    ) {
        let mesh_auth_permit = match self
            .mux_mesh_auth_gate(
                MuxProtocol::DirectoryMesh,
                remote_node,
                client_ip,
                &mut send,
                &mut recv,
            )
            .await
        {
            MuxAuthGate::Proceed(permit) => permit,
            MuxAuthGate::Denied => return,
        };
        let message = match tokio::time::timeout(
            self.config.io_timeout,
            read_mesh_directory_frame(&mut recv),
        )
        .await
        {
            Ok(Ok(Some(message))) => {
                reset_mux_malformed(malformed);
                message
            }
            _ => {
                drop(mesh_auth_permit);
                self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                return;
            }
        };
        let response = match message {
            MeshDirectoryMessage::SyncRequest(request) => {
                match self.mesh_directory_admission(remote_node, &request) {
                    Ok(invitee) => {
                        drop(mesh_auth_permit);
                        match self.begin_directory(client_ip, invitee) {
                            Ok(permit) => {
                                let response = self
                                    .mesh_directory_response_after_admission(request, invitee)
                                    .await;
                                drop(permit);
                                response
                            }
                            Err(message) => MeshDirectoryMessage::Error(overload_error(message)),
                        }
                    }
                    Err(remote) => {
                        if remote.code == RemoteErrorCode::HandlerFailed {
                            bump(&self.abuse.metrics.mesh_auth_denied_total);
                        }
                        drop(mesh_auth_permit);
                        MeshDirectoryMessage::Error(remote)
                    }
                }
            }
            _ => {
                drop(mesh_auth_permit);
                MeshDirectoryMessage::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected a mesh directory sync request",
                ))
            }
        };
        let _ = write_mux_mesh_directory_guarded(send, &response, self.config.io_timeout).await;
    }

    async fn handle_mux_infer(
        &self,
        connection: Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        mut send: SendStream,
        mut recv: RecvStream,
        malformed: &AtomicUsize,
    ) {
        let mesh_auth_permit = match self
            .mux_mesh_auth_gate(
                MuxProtocol::Infer,
                remote_node,
                client_ip,
                &mut send,
                &mut recv,
            )
            .await
        {
            MuxAuthGate::Proceed(permit) => permit,
            MuxAuthGate::Denied => return,
        };
        let mesh_auth = if self.mesh.is_some() {
            match tokio::time::timeout(self.config.io_timeout, read_mesh_auth_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(auth))) => {
                    reset_mux_malformed(malformed);
                    Some(auth)
                }
                _ => {
                    drop(mesh_auth_permit);
                    self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                    return;
                }
            }
        } else {
            None
        };
        let frame = match tokio::time::timeout(self.config.io_timeout, read_frame(&mut recv)).await
        {
            Ok(Ok(Some(frame))) => {
                reset_mux_malformed(malformed);
                frame
            }
            _ => {
                drop(mesh_auth_permit);
                self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                return;
            }
        };
        let request = match frame.body {
            WireBody::Request(request) => request,
            _ => {
                drop(mesh_auth_permit);
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected an inference request frame",
                )));
                let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
                return;
            }
        };
        let (limiter_key, mesh_denial) = match (self.mesh.as_ref(), mesh_auth.as_ref()) {
            (Some(_), Some(auth)) => match self.mesh_inference_admission(remote_node, auth) {
                Ok(Some(invitee)) => (invitee, None),
                Ok(None) => (remote_node, None),
                Err(message) => {
                    bump(&self.abuse.metrics.mesh_auth_denied_total);
                    (remote_node, Some(message))
                }
            },
            _ => (remote_node, None),
        };
        drop(mesh_auth_permit);
        let request_id = request.request_id.clone();
        if let Some(message) = mesh_denial {
            let response = self.denial_error(request_id, message);
            let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
            return;
        }
        if let Some(message) = self.service_denial_message() {
            let response = self.denial_error(request_id, message);
            let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
            return;
        }
        let (permit, reservation) = match self.begin_inference(client_ip, limiter_key) {
            Ok(admitted) => admitted,
            Err(message) => {
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Overloaded,
                    message,
                )));
                let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
                return;
            }
        };
        let mut accounting = InferenceAccounting::new(reservation, Arc::clone(&self.abuse.metrics));
        let mut send_guard = SendResetGuard::new(send);
        let outcome = self
            .run_infer_mux_cancellable(&connection, send_guard.stream(), request)
            .await;
        let response = match outcome {
            InferOutcome::ClientClosed => {
                let _ = send_guard.stream().reset(0u32.into());
                send_guard.disarm();
                let _ = recv.stop(0u32.into());
                accounting.settle_client_aborted();
                drop(permit);
                return;
            }
            InferOutcome::TimedOut => {
                accounting.mark_timeout();
                WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::GenerationFailed,
                    "inference request timed out",
                )))
            }
            InferOutcome::Service(result) => match *result {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(NetError::Handler(message)) => WireFrame::new(WireBody::Error(
                    RemoteError::new(Some(request_id), RemoteErrorCode::HandlerFailed, message),
                )),
                Err(other) => WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Internal,
                    other.to_string(),
                ))),
            },
        };
        // If this task is aborted during the terminal write, the guard resets
        // the send half; after the helper returns it already finished or reset.
        let written =
            write_mux_terminal(send_guard.stream(), &response, self.config.io_timeout).await;
        send_guard.disarm();
        drop(permit);
        match written {
            TerminalWrite::Written => accounting.settle_response(),
            TerminalWrite::Stopped => accounting.settle_client_aborted(),
            TerminalWrite::Failed => accounting.settle_write_failed(),
        }
    }

    async fn run_infer_mux_cancellable(
        &self,
        connection: &Connection,
        send: &SendStream,
        request: InferRequest,
    ) -> InferOutcome {
        let mut stopped = std::pin::pin!(send.stopped());
        let mut service = std::pin::pin!(self.service.infer(request));
        let deadline = tokio::time::Instant::now() + self.config.request_timeout;
        tokio::select! {
            biased;
            _ = connection.closed() => InferOutcome::ClientClosed,
            _ = &mut stopped => InferOutcome::ClientClosed,
            result = tokio::time::timeout_at(deadline, &mut service) => match result {
                Ok(service_result) => InferOutcome::Service(Box::new(service_result)),
                Err(_) => InferOutcome::TimedOut,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_mux_infer_stream(
        &self,
        connection: Connection,
        remote_node: NodeId,
        client_ip: Option<IpAddr>,
        mut send: SendStream,
        mut recv: RecvStream,
        malformed: &AtomicUsize,
    ) {
        let mesh_auth_permit = match self
            .mux_mesh_auth_gate(
                MuxProtocol::InferStream,
                remote_node,
                client_ip,
                &mut send,
                &mut recv,
            )
            .await
        {
            MuxAuthGate::Proceed(permit) => permit,
            MuxAuthGate::Denied => return,
        };
        let mesh_auth = if self.mesh.is_some() {
            match tokio::time::timeout(self.config.io_timeout, read_mesh_auth_frame(&mut recv))
                .await
            {
                Ok(Ok(Some(auth))) => {
                    reset_mux_malformed(malformed);
                    Some(auth)
                }
                _ => {
                    drop(mesh_auth_permit);
                    self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                    return;
                }
            }
        } else {
            None
        };
        let frame = match tokio::time::timeout(self.config.io_timeout, read_frame(&mut recv)).await
        {
            Ok(Ok(Some(frame))) => {
                reset_mux_malformed(malformed);
                frame
            }
            _ => {
                drop(mesh_auth_permit);
                self.mux_stream_read_failed(&connection, &mut send, &mut recv, malformed);
                return;
            }
        };
        let request = match frame.body {
            WireBody::Request(request) => request,
            _ => {
                drop(mesh_auth_permit);
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    None,
                    RemoteErrorCode::InvalidRequest,
                    "expected an inference request frame",
                )));
                let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
                return;
            }
        };
        let (limiter_key, mesh_denial) = match (self.mesh.as_ref(), mesh_auth.as_ref()) {
            (Some(_), Some(auth)) => match self.mesh_inference_admission(remote_node, auth) {
                Ok(Some(invitee)) => (invitee, None),
                Ok(None) => (remote_node, None),
                Err(message) => {
                    bump(&self.abuse.metrics.mesh_auth_denied_total);
                    (remote_node, Some(message))
                }
            },
            _ => (remote_node, None),
        };
        drop(mesh_auth_permit);
        let request_id = request.request_id.clone();
        if let Some(message) = mesh_denial {
            let response = self.denial_error(request_id, message);
            let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
            return;
        }
        if let Some(message) = self.service_denial_message() {
            let response = self.denial_error(request_id, message);
            let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
            return;
        }
        let (permit, reservation) = match self.begin_inference(client_ip, limiter_key) {
            Ok(admitted) => admitted,
            Err(message) => {
                let response = WireFrame::new(WireBody::Error(RemoteError::new(
                    Some(request_id),
                    RemoteErrorCode::Overloaded,
                    message,
                )));
                let _ = write_mux_terminal(&mut send, &response, self.config.io_timeout).await;
                return;
            }
        };
        let mut accounting = InferenceAccounting::new(reservation, Arc::clone(&self.abuse.metrics));
        let (delta_tx, mut delta_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let writer_stopped = Arc::new(Notify::new());
        let writer_failed = Arc::new(Notify::new());
        let io_timeout = self.config.io_timeout;
        let writer_connection = connection.clone();
        let write_request_id = request_id.clone();
        let stopped_notify = Arc::clone(&writer_stopped);
        let failed_notify = Arc::clone(&writer_failed);
        let writer = tokio::spawn(async move {
            let mut panic_guard = WriterPanicGuard::new(Arc::clone(&failed_notify));
            // Guard resets the send stream if this task panics or is aborted
            // mid-write; normal outcomes explicitly reset or transfer the stream.
            let mut send_guard = SendResetGuard::new(send);
            let outcome = 'outer: loop {
                let polled = {
                    let stopped = send_guard.stream().stopped();
                    tokio::pin!(stopped);
                    tokio::select! {
                        biased;
                        _ = writer_connection.closed() => WriterPoll::ConnectionClosed,
                        _ = &mut stopped => WriterPoll::Stopped,
                        delta = delta_rx.recv() => WriterPoll::Delta(delta),
                    }
                };
                let delta = match polled {
                    WriterPoll::ConnectionClosed => {
                        break 'outer WriterOutcome::ConnectionClosed;
                    }
                    WriterPoll::Stopped => {
                        let _ = send_guard.stream().reset(0u32.into());
                        break 'outer WriterOutcome::Stopped;
                    }
                    WriterPoll::Delta(Some(delta)) => delta,
                    WriterPoll::Delta(None) => {
                        break 'outer WriterOutcome::Send(send_guard.into_inner());
                    }
                };
                if delta.is_empty() {
                    continue;
                }
                for piece in split_text_chunks(&delta, MAX_CHUNK_BYTES) {
                    let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: write_request_id.clone(),
                        delta: piece.to_owned(),
                    }));
                    let stopped = send_guard.stream().stopped();
                    tokio::pin!(stopped);
                    let result = tokio::select! {
                        biased;
                        _ = &mut stopped => None,
                        res = tokio::time::timeout(
                            io_timeout,
                            write_frame(send_guard.stream(), &chunk),
                        ) => Some(matches!(res, Ok(Ok(())))),
                    };
                    match result {
                        None => {
                            let _ = send_guard.stream().reset(0u32.into());
                            break 'outer WriterOutcome::Stopped;
                        }
                        Some(true) => {}
                        Some(false) => {
                            let _ = send_guard.stream().reset(0u32.into());
                            break 'outer WriterOutcome::Failed;
                        }
                    }
                }
            };
            match &outcome {
                WriterOutcome::Stopped => {
                    panic_guard.disarm();
                    stopped_notify.notify_one();
                }
                WriterOutcome::Failed => {
                    panic_guard.disarm();
                    failed_notify.notify_one();
                }
                WriterOutcome::Send(_) | WriterOutcome::ConnectionClosed => {
                    panic_guard.disarm();
                }
            }
            outcome
        });
        let _writer_abort = AbortOnDrop::new(writer.abort_handle());
        let deadline = tokio::time::Instant::now() + self.config.request_timeout;
        let mut service_fut = Box::pin(self.service.infer_stream(request, delta_tx));
        let raced = tokio::select! {
            biased;
            _ = connection.closed() => MuxStreamRace::ClientClosed,
            () = writer_stopped.notified() => MuxStreamRace::ClientStopped,
            () = writer_failed.notified() => MuxStreamRace::WriterFailed,
            result = tokio::time::timeout_at(deadline, &mut service_fut) => match result {
                Ok(service_result) => MuxStreamRace::ServiceDone(Box::new(service_result)),
                Err(_) => MuxStreamRace::TimedOut,
            },
        };
        let raced = match raced {
            MuxStreamRace::ClientClosed | MuxStreamRace::ClientStopped => {
                drop(service_fut);
                writer.abort();
                let _ = writer.await;
                accounting.settle_client_aborted();
                drop(permit);
                return;
            }
            MuxStreamRace::WriterFailed => {
                drop(service_fut);
                writer.abort();
                let _ = writer.await;
                accounting.settle_writer_failed();
                drop(permit);
                return;
            }
            other => other,
        };
        if matches!(raced, MuxStreamRace::TimedOut) {
            accounting.mark_timeout();
        }
        drop(service_fut);
        let outcome = match writer.await {
            Ok(outcome) => outcome,
            Err(_join_error) => {
                accounting.settle_writer_failed();
                drop(permit);
                return;
            }
        };
        match outcome {
            WriterOutcome::Send(send) => {
                let terminal = match raced {
                    MuxStreamRace::TimedOut => WireFrame::new(WireBody::Error(RemoteError::new(
                        Some(request_id),
                        RemoteErrorCode::GenerationFailed,
                        "inference request timed out",
                    ))),
                    MuxStreamRace::ServiceDone(result) => match *result {
                        Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                        Err(NetError::Handler(message)) => {
                            WireFrame::new(WireBody::Error(RemoteError::new(
                                Some(request_id),
                                RemoteErrorCode::HandlerFailed,
                                message,
                            )))
                        }
                        Err(other) => WireFrame::new(WireBody::Error(RemoteError::new(
                            Some(request_id),
                            RemoteErrorCode::Internal,
                            other.to_string(),
                        ))),
                    },
                    MuxStreamRace::ClientClosed
                    | MuxStreamRace::ClientStopped
                    | MuxStreamRace::WriterFailed => {
                        unreachable!("abort branches returned above")
                    }
                };
                let mut terminal_guard = SendResetGuard::new(send);
                let written =
                    write_mux_terminal(terminal_guard.stream(), &terminal, io_timeout).await;
                terminal_guard.disarm();
                drop(permit);
                match written {
                    TerminalWrite::Written => accounting.settle_response(),
                    TerminalWrite::Stopped => accounting.settle_client_aborted(),
                    TerminalWrite::Failed => accounting.settle_write_failed(),
                }
            }
            WriterOutcome::Stopped | WriterOutcome::ConnectionClosed => {
                drop(permit);
                accounting.settle_client_aborted();
            }
            WriterOutcome::Failed => {
                drop(permit);
                accounting.settle_writer_failed();
            }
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
        let (view, own_revoked, persistence_failed) = self.with_directory(|cache| {
            let mut persistence_failed = false;
            for manifest in manifests {
                if let Err(err) = observe_source_manifest(cache, self.node_id, manifest, now)
                    && err.is_persistence()
                {
                    persistence_failed = true;
                    break;
                }
            }
            (
                cache.directory_view_at(now),
                cache.is_revoked(self.node_id),
                persistence_failed,
            )
        });
        if persistence_failed {
            return DirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "directory state persistence failed",
            ));
        }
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
        if self
            .with_directory(|cache| cache.merge_records(offers, now))
            .is_err()
        {
            return DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "directory state persistence failed",
            ));
        }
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
        let (view, own_revoked, persistence_failed) = self.with_directory(|cache| {
            let mut persistence_failed = false;
            for manifest in manifests {
                if let Err(err) = observe_source_manifest(cache, self.node_id, manifest, now)
                    && err.is_persistence()
                {
                    persistence_failed = true;
                    break;
                }
            }
            (
                cache.directory_view_at(now),
                cache.is_revoked(self.node_id),
                persistence_failed,
            )
        });
        if persistence_failed {
            return DirectoryMessageV2::Error(RemoteError::new(
                None,
                RemoteErrorCode::Internal,
                "directory state persistence failed",
            ));
        }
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
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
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
        let _stream_guard = self.abuse.metrics.begin_stream();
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
            DirectoryMessage::ManifestRequest => {
                match self.begin_directory(client_ip, remote_node) {
                    Ok(permit) => {
                        let response = self.directory_v1_response().await;
                        drop(permit);
                        response
                    }
                    Err(message) => DirectoryMessage::Error(overload_error(message)),
                }
            }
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
        let remote_node = remote_node_id(&connection);
        let client_ip = connection_ip(&connection);
        let Some(_connection_permit) = self.admit_connection(&connection, remote_node, client_ip)
        else {
            return;
        };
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
        let _stream_guard = self.abuse.metrics.begin_stream();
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
            DirectoryMessageV2::SyncRequest(offers) => {
                match self.begin_directory(client_ip, remote_node) {
                    Ok(permit) => {
                        let response = self.directory_v2_response(offers).await;
                        drop(permit);
                        response
                    }
                    Err(message) => DirectoryMessageV2::Error(overload_error(message)),
                }
            }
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
    multiplex: bool,
}

impl std::fmt::Debug for InferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InferHandler")
    }
}

impl ProtocolHandler for InferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        if self.multiplex {
            self.state
                .serve_mux_connection(connection, MuxProtocol::Infer)
                .await;
        } else {
            self.state.handle_infer(connection).await;
        }
        Ok(())
    }
}

struct StreamInferHandler {
    state: Arc<NodeState>,
    multiplex: bool,
}

impl std::fmt::Debug for StreamInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StreamInferHandler")
    }
}

impl ProtocolHandler for StreamInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        if self.multiplex {
            self.state
                .serve_mux_connection(connection, MuxProtocol::InferStream)
                .await;
        } else {
            self.state.handle_infer_stream(connection).await;
        }
        Ok(())
    }
}

struct ShardHandler {
    state: Arc<NodeState>,
}

impl std::fmt::Debug for ShardHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ShardHandler")
    }
}

impl ProtocolHandler for ShardHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.state
            .serve_mux_connection(connection, MuxProtocol::Shard)
            .await;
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
    multiplex: bool,
}

impl std::fmt::Debug for DirectoryV2Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DirectoryV2Handler")
    }
}

impl ProtocolHandler for DirectoryV2Handler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        if self.multiplex {
            self.state
                .serve_mux_connection(connection, MuxProtocol::DirectoryV2)
                .await;
        } else {
            self.state.handle_directory_v2(connection).await;
        }
        Ok(())
    }
}

struct MeshDirectoryHandler {
    state: Arc<NodeState>,
    multiplex: bool,
}

impl std::fmt::Debug for MeshDirectoryHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MeshDirectoryHandler")
    }
}

impl ProtocolHandler for MeshDirectoryHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        if self.multiplex {
            self.state
                .serve_mux_connection(connection, MuxProtocol::DirectoryMesh)
                .await;
        } else {
            self.state.handle_mesh_directory(connection).await;
        }
        Ok(())
    }
}

/// A running iroh server node serving signed manifests and inference.
pub struct IrohNode {
    endpoint: Endpoint,
    router: Router,
    node_id: NodeId,
    directory_cache: DirectoryCacheHandle,
    mesh_cache: Option<MeshCacheHandle>,
    state: Arc<NodeState>,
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
        Self::start_public_impl(secret_key, config, service, manifests, revocations, None).await
    }

    /// Like [`Self::start`], persisting directory freshness/revocation state
    /// in `state` (`directory.snapshot`). The endpoint identity must match any
    /// persisted pinned node id.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::start`], plus [`IrohError::State`]
    /// for state load/persist or identity-mismatch errors and
    /// [`IrohError::Revocation`] when a persisted revocation revokes the node's
    /// own identity.
    pub async fn start_with_state(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        Self::start_public_impl(
            secret_key,
            config,
            service,
            manifests,
            Vec::new(),
            Some(state),
        )
        .await
    }

    /// Like [`Self::start_with_revocations`], additionally persisting directory
    /// state in `state`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::start_with_state`] plus
    /// [`IrohError::Revocation`] for invalid/revoked initial revocations.
    pub async fn start_with_revocations_and_state(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        revocations: Vec<SignedRevocation>,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        Self::start_public_impl(
            secret_key,
            config,
            service,
            manifests,
            revocations,
            Some(state),
        )
        .await
    }

    async fn start_public_impl(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        revocations: Vec<SignedRevocation>,
        state_store: Option<Arc<Store>>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let abuse = AbuseState::new(&config)?;
        let endpoint_id = secret_key.public();
        let node_id = NodeId::new(*endpoint_id.as_bytes());
        let initial = tokio::time::timeout(config.io_timeout, manifests.manifests()).await;
        let initial = match initial {
            Ok(Ok(manifests)) => manifests,
            Ok(Err(err)) => return Err(IrohError::Manifest(err.to_string())),
            Err(_) => {
                return Err(IrohError::Config(
                    "manifest source timed out during startup".to_owned(),
                ));
            }
        };
        let initial = validate_served_manifests(initial, node_id).map_err(|err| {
            IrohError::Config(format!(
                "endpoint identity does not match served manifests: {err}"
            ))
        })?;
        let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
        let cache = load_directory_cache(state_store.as_ref(), now)?;
        if let Some(pinned) = cache.pinned_node()
            && pinned != node_id
        {
            return Err(IrohError::State(
                "directory state belongs to a different node identity".to_owned(),
            ));
        }
        let transport = server_transport_config(config.max_concurrent_streams)?;
        let endpoint = bind_endpoint_with_alpns_and_transport(
            secret_key,
            &config.endpoint,
            PUBLIC_ALPNS,
            Some(transport),
        )
        .await?;
        let cache = match apply_initial_directory_state(cache, initial, revocations, node_id, now) {
            Ok(cache) => cache,
            Err(err) => {
                endpoint.close().await;
                return Err(err);
            }
        };
        let directory_cache = DirectoryCacheHandle::from_arc(Arc::new(Mutex::new(cache)));
        let state = Arc::new(NodeState {
            node_id,
            service,
            manifests,
            directory: directory_cache.clone(),
            mesh: None,
            abuse,
            config,
        });
        let router = Router::builder(endpoint.clone())
            .accept(
                ALPN_INFERENCE_MUX,
                InferHandler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_INFERENCE_STREAM_MUX,
                StreamInferHandler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_DIRECTORY_MUX,
                DirectoryV2Handler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_SHARD_MUX,
                ShardHandler {
                    state: Arc::clone(&state),
                },
            )
            .accept(
                ALPN_INFERENCE,
                InferHandler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .accept(
                ALPN_INFERENCE_STREAM,
                StreamInferHandler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .accept(
                ALPN_DIRECTORY_V2,
                DirectoryV2Handler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .accept(
                ALPN_DIRECTORY,
                DirectoryHandler {
                    state: Arc::clone(&state),
                },
            )
            .spawn();
        Ok(Self {
            endpoint,
            router,
            node_id,
            directory_cache,
            mesh_cache: None,
            state,
        })
    }

    /// Starts a private-mesh node advertising only mesh ALPNs and enforcing
    /// mesh admission on every directory and inference request.
    ///
    /// # Errors
    ///
    /// Returns [`IrohError::Config`] for invalid config, [`IrohError::Mesh`]
    /// for invalid/expired/revoked mesh invite or revocation configuration, or
    /// bind/manifest errors.
    pub async fn start_mesh(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        mesh: MeshServerConfig,
    ) -> Result<Self, IrohError> {
        Self::start_mesh_impl(secret_key, config, service, manifests, mesh, None).await
    }

    /// Like [`Self::start_mesh`], persisting mesh membership/revocation/
    /// tombstone state in `state` (`mesh.snapshot`). The persisted mesh id and
    /// pinned node id must match the invite; a renewed invite nonce for the
    /// same node id rotates the pinned invite while preserving floors.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::start_mesh`], plus
    /// [`IrohError::State`] for state load/persist/identity/mesh mismatch.
    pub async fn start_mesh_with_state(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        mesh: MeshServerConfig,
        state: Arc<Store>,
    ) -> Result<Self, IrohError> {
        Self::start_mesh_impl(secret_key, config, service, manifests, mesh, Some(state)).await
    }

    async fn start_mesh_impl(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
        mesh: MeshServerConfig,
        state_store: Option<Arc<Store>>,
    ) -> Result<Self, IrohError> {
        config.validate()?;
        let abuse = AbuseState::new(&config)?;
        let endpoint_id = secret_key.public();
        let node_id = NodeId::new(*endpoint_id.as_bytes());
        let now = unix_ms_now().map_err(|err| IrohError::Manifest(err.to_string()))?;
        let revocations = validate_mesh_server_config(&mesh, node_id, now)?;
        let initial = load_initial_manifests(&manifests, node_id, config.io_timeout).await?;
        let mesh_id = mesh.invite.mesh_id();
        let cache = load_mesh_cache(state_store.as_ref(), mesh_id, now)?;
        if let Some((pinned_node, _)) = cache.pinned_self()
            && pinned_node != node_id
        {
            return Err(IrohError::State(
                "mesh state belongs to a different node identity".to_owned(),
            ));
        }
        let transport = server_transport_config(config.max_concurrent_streams)?;
        let endpoint = bind_endpoint_with_alpns_and_transport(
            secret_key,
            &config.endpoint,
            MESH_ALPNS,
            Some(transport),
        )
        .await?;
        let cache = match apply_initial_mesh_state(cache, &mesh.invite, revocations, node_id, now) {
            Ok(cache) => cache,
            Err(err) => {
                endpoint.close().await;
                return Err(err);
            }
        };
        let cache = Arc::new(Mutex::new(cache));
        let now = match unix_ms_now() {
            Ok(now) => now,
            Err(err) => {
                endpoint.close().await;
                return Err(IrohError::Manifest(err.to_string()));
            }
        };
        if let Err(err) = observe_own_mesh_members(&cache, &mesh.invite, node_id, initial, now) {
            endpoint.close().await;
            return Err(err);
        }

        let mesh_state = Arc::new(MeshNodeState {
            invite: mesh.invite,
            cache: cache.clone(),
        });
        let directory_cache = DirectoryCacheHandle::new(DirectoryCache::new());
        let state = Arc::new(NodeState {
            node_id,
            service,
            manifests,
            directory: directory_cache.clone(),
            mesh: Some(mesh_state),
            abuse,
            config,
        });
        let router = Router::builder(endpoint.clone())
            .accept(
                ALPN_DIRECTORY_MESH_MUX,
                MeshDirectoryHandler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_INFERENCE_MESH_MUX,
                InferHandler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_INFERENCE_STREAM_MESH_MUX,
                StreamInferHandler {
                    state: Arc::clone(&state),
                    multiplex: true,
                },
            )
            .accept(
                ALPN_INFERENCE_MESH,
                InferHandler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .accept(
                ALPN_INFERENCE_STREAM_MESH,
                StreamInferHandler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .accept(
                ALPN_DIRECTORY_MESH,
                MeshDirectoryHandler {
                    state: Arc::clone(&state),
                    multiplex: false,
                },
            )
            .spawn();
        Ok(Self {
            endpoint,
            router,
            node_id,
            directory_cache,
            mesh_cache: Some(MeshCacheHandle::from_arc(cache)),
            state,
        })
    }

    /// Snapshot of server-side abuse-control and concurrency metrics.
    #[must_use]
    pub fn metrics(&self) -> ServerMetricsSnapshot {
        self.state.metrics()
    }

    /// Shared directory cache handle for this node. Pass it to
    /// [`crate::IrohClient::bind_with_cache_and_state`] so an in-process client
    /// shares freshness/revocation observations and never writes an independent
    /// `directory.snapshot`.
    #[must_use]
    pub fn directory_cache_handle(&self) -> DirectoryCacheHandle {
        self.directory_cache.clone()
    }

    /// Shared mesh cache handle for this node in mesh mode, or `None` for a
    /// public node. Pass it to [`crate::IrohClient::bind_mesh_with_cache`] so
    /// an in-process client shares membership/revocation observations.
    #[must_use]
    pub fn mesh_cache_handle(&self) -> Option<MeshCacheHandle> {
        self.mesh_cache.clone()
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

    fn test_budget(burst: u32) -> Arc<AbortBudget> {
        let bucket = crate::abuse::TokenBucketConfig {
            burst,
            refill_interval: Duration::from_secs(60),
        };
        Arc::new(
            AbortBudget::new(
                crate::abuse::RateLimitConfig {
                    ip: bucket,
                    key: bucket,
                },
                16,
            )
            .expect("abort budget"),
        )
    }

    fn reserve(budget: &Arc<AbortBudget>, node_seed: u8) -> AbortReservation {
        budget
            .try_reserve(
                Some("10.0.0.1".parse().expect("ip")),
                NodeId::new([node_seed; 32]),
                std::time::Instant::now(),
            )
            .expect("reserve abort budget")
    }

    #[test]
    fn inference_accounting_settles_exactly_once_and_consumes_budget_on_abort() {
        // Delivered response: refunds reservation.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 1), Arc::clone(&metrics));
        accounting.settle_response();
        accounting.settle_client_aborted();
        accounting.settle_write_failed();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_responses_total, 1);
        assert_eq!(snapshot.inference_aborted_by_client_total, 0);
        assert_eq!(snapshot.inference_write_failed_total, 0);
        assert!(
            budget
                .try_reserve(None, NodeId::new([1; 32]), std::time::Instant::now())
                .is_ok()
        );

        // Client abort: consumes reservation.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 2), Arc::clone(&metrics));
        accounting.settle_client_aborted();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_aborted_by_client_total, 1);
        assert_eq!(snapshot.inference_responses_total, 0);
        assert!(
            budget
                .try_reserve(
                    Some("10.0.0.1".parse().expect("ip")),
                    NodeId::new([9; 32]),
                    std::time::Instant::now()
                )
                .is_err()
        );

        // Writer failure: consumes reservation.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 3), Arc::clone(&metrics));
        accounting.settle_writer_failed();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_write_failed_total, 1);
        assert_eq!(snapshot.inference_aborted_by_client_total, 0);
        assert!(
            budget
                .try_reserve(
                    Some("10.0.0.1".parse().expect("ip")),
                    NodeId::new([9; 32]),
                    std::time::Instant::now()
                )
                .is_err()
        );

        // Timeout then delivered terminal error: both timed_out and responses,
        // and the reservation stays consumed.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 4), Arc::clone(&metrics));
        accounting.mark_timeout();
        accounting.settle_response();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_timed_out_total, 1);
        assert_eq!(snapshot.inference_responses_total, 1);
        assert_eq!(snapshot.inference_write_failed_total, 0);
        assert!(
            budget
                .try_reserve(
                    Some("10.0.0.1".parse().expect("ip")),
                    NodeId::new([9; 32]),
                    std::time::Instant::now()
                )
                .is_err()
        );

        // Timeout then write failure.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 5), Arc::clone(&metrics));
        accounting.mark_timeout();
        accounting.settle_write_failed();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_timed_out_total, 1);
        assert_eq!(snapshot.inference_write_failed_total, 1);
        assert_eq!(snapshot.inference_responses_total, 0);
    }

    #[test]
    fn inference_accounting_unsettled_drop_classifies_aborted_or_timeout_write_failed() {
        // Unsettled drop (task abort/panic): aborted_by_client and budget consumed.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let accounting = InferenceAccounting::new(reserve(&budget, 10), Arc::clone(&metrics));
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_aborted_by_client_total, 1);
        assert_eq!(snapshot.inference_write_failed_total, 0);
        assert_eq!(snapshot.inference_responses_total, 0);
        assert!(
            budget
                .try_reserve(
                    Some("10.0.0.1".parse().expect("ip")),
                    NodeId::new([9; 32]),
                    std::time::Instant::now()
                )
                .is_err()
        );

        // Timeout latched, then unsettled drop: classified write_failed and consumed.
        let budget = test_budget(1);
        let metrics = Arc::new(ServerMetrics::new());
        let mut accounting = InferenceAccounting::new(reserve(&budget, 11), Arc::clone(&metrics));
        accounting.mark_timeout();
        drop(accounting);
        let snapshot = metrics.snapshot(ActiveGauges::default());
        assert_eq!(snapshot.inference_timed_out_total, 1);
        assert_eq!(snapshot.inference_write_failed_total, 1);
        assert_eq!(snapshot.inference_aborted_by_client_total, 0);
        assert!(
            budget
                .try_reserve(
                    Some("10.0.0.1".parse().expect("ip")),
                    NodeId::new([9; 32]),
                    std::time::Instant::now()
                )
                .is_err()
        );
    }
}
