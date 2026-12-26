//! Integration tests for private-mesh protocol, admission, shared caches,
//! revocation floors and public/mesh isolation over localhost QUIC.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use iroh::endpoint::{Connection, presets};
use iroh::protocol::{AcceptError, ProtocolHandler, Router};
use iroh::{Endpoint, RelayMode};
use tensornet_core::{ChatMessage, DeviceKind, DeviceProfile, NodeId, RequestId};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine, mock_model};
use tensornet_iroh::mesh::{
    MeshAuth, MeshDirectoryMessage, MeshSyncRequest, encode_mesh_directory_frame,
    read_mesh_auth_frame, read_mesh_directory_frame, write_mesh_auth_frame,
    write_mesh_directory_frame,
};
use tensornet_iroh::{
    ALPN_DIRECTORY_MESH, ALPN_DIRECTORY_MESH_MUX, ALPN_DIRECTORY_MUX, ALPN_DIRECTORY_V2,
    ALPN_INFERENCE, ALPN_INFERENCE_MESH, ALPN_INFERENCE_MESH_MUX, ALPN_INFERENCE_MUX,
    ALPN_INFERENCE_STREAM_MESH, ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_INFERENCE_STREAM_MUX,
    ALPN_SHARD_MUX, AbuseConfig, EndpointAddr, EndpointOptions, IrohClient, IrohClientConfig,
    IrohError, IrohNode, IrohServerConfig, MeshClientConfig, MeshServerConfig, RateLimitConfig,
    SecretKey, TokenBucketConfig,
};
use tensornet_ledger::Ledger;
use tensornet_net::shard::{ShardOpen, ShardRequest};
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, DeltaSender, Directory, InferRequest, InferResponse,
    MANIFEST_SCHEMA_V1, MAX_CHUNK_BYTES, MAX_MESH_MEMBERS, MAX_MESH_REVOCATION_TOMBSTONES,
    MAX_MESH_REVOCATIONS, MESH_SCHEMA_V1, ManifestSource, MeshDelegation, MeshDirectoryView,
    MeshId, MeshInvite, MeshMember, MeshRevocation, MeshRevocationSubject, NetError, NodeManifest,
    NodeService, NodeTransport, RemoteError, RemoteErrorCode, RevocationReason,
    STREAM_CHANNEL_CAPACITY, SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest,
    StreamChunk, WireBody, WireFrame, read_frame, split_text_chunks, unix_ms_now, write_frame,
};
use tensornet_node::{ChatRequest, Coordinator, Worker};
use tensornet_trust::AuditSelector;
use tokio::sync::{Notify, mpsc};

fn offline_endpoint_options() -> EndpointOptions {
    EndpointOptions {
        relay_mode: tensornet_iroh::RelayMode::Disabled,
        bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
        use_n0_discovery: false,
        online_timeout: Duration::from_secs(5),
    }
}

fn offline_client_config() -> IrohClientConfig {
    IrohClientConfig {
        endpoint: offline_endpoint_options(),
        connect_timeout: Duration::from_secs(5),
        manifest_timeout: Duration::from_secs(8),
        infer_timeout: Duration::from_secs(15),
        straggler_grace: Duration::from_millis(1_500),
        directory_timeout: Duration::from_secs(15),
        pool: Default::default(),
    }
}

fn offline_server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: offline_endpoint_options(),
        io_timeout: Duration::from_secs(5),
        request_timeout: Duration::from_secs(15),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 8,
        max_in_flight_per_peer: 2,
        abuse: AbuseConfig::default(),
        max_concurrent_streams: 16,
        connection_idle_timeout: Duration::from_secs(30),
    }
}

fn device(memory_mb: u64, reserve_mb: u64) -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb,
        reserve_mb,
    }
}

fn secret(seed: u8) -> SecretKey {
    SecretKey::from_bytes(&[seed; 32])
}

fn node_id_of(seed: u8) -> NodeId {
    Identity::from_seed([seed; 32]).node_id()
}

fn authority_seed(seed: u8) -> Identity {
    Identity::from_seed([seed; 32])
}

fn mesh_id(authority: &Identity) -> MeshId {
    MeshId::from_authority(authority)
}

fn nonce(seed: u8) -> [u8; 16] {
    let mut nonce = [0u8; 16];
    nonce[0] = seed;
    nonce[15] = seed.wrapping_add(1).max(1);
    nonce
}

fn mock_worker(seed: u8, device: DeviceProfile) -> Arc<Worker> {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    Arc::new(Worker::new(identity, engine, device))
}

fn signed_invite(
    authority: &Identity,
    invitee: NodeId,
    issued: u64,
    ttl_ms: u64,
    nonce_seed: u8,
) -> SignedMeshInvite {
    SignedMeshInvite::sign(
        authority,
        MeshInvite {
            schema: MESH_SCHEMA_V1,
            mesh_id: mesh_id(authority),
            invitee,
            issued_unix_ms: issued,
            expires_unix_ms: issued + ttl_ms,
            nonce: nonce(nonce_seed),
        },
    )
    .expect("sign mesh invite")
}

fn signed_revocation(
    authority: &Identity,
    subject: MeshRevocationSubject,
    issued: u64,
) -> SignedMeshRevocation {
    SignedMeshRevocation::sign(
        authority,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: mesh_id(authority),
            subject,
            issued_unix_ms: issued,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("sign mesh revocation")
}

fn signed_manifest_for(seed: u8, issued: u64) -> SignedNodeManifest {
    let identity = Identity::from_seed([seed; 32]);
    SignedNodeManifest::sign(
        &identity,
        NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: device(4_096, 1_024),
            models: vec![mock_model()],
            engine_digest: [9u8; 32],
            issued_unix_ms: issued,
            expires_unix_ms: issued + DEFAULT_MANIFEST_TTL_MS,
        },
    )
    .expect("sign manifest")
}

fn mesh_member(authority: &Identity, seed: u8, issued: u64, nonce_seed: u8) -> MeshMember {
    MeshMember {
        invite: signed_invite(
            authority,
            node_id_of(seed),
            issued,
            DEFAULT_MANIFEST_TTL_MS,
            nonce_seed,
        ),
        manifest: signed_manifest_for(seed, issued),
    }
}

fn delegation_for(invitee_seed: u8, invite: SignedMeshInvite, delegate_seed: u8) -> MeshDelegation {
    MeshDelegation::sign(
        &Identity::from_seed([invitee_seed; 32]),
        invite,
        node_id_of(delegate_seed),
    )
    .expect("sign delegation")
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

fn chat_request(max_tokens: u32) -> ChatRequest {
    ChatRequest {
        model: "mock-tiny".to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 32,
        max_tokens,
    }
}

fn coordinator_for(client: &Arc<IrohClient>, client_seed: u8, starter_credit: u64) -> Coordinator {
    let directory: Arc<dyn Directory> = client.clone();
    let transport: Arc<dyn NodeTransport> = client.clone();
    Coordinator::new(
        Arc::new(Identity::from_seed([client_seed; 32])),
        directory,
        transport,
        Ledger::new(),
        AuditSelector::new(0).expect("audit selector"),
        starter_credit,
    )
    .expect("coordinator")
}

fn collect_channel(capacity: usize) -> (DeltaSender, tokio::task::JoinHandle<Vec<String>>) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(capacity);
    let handle = tokio::spawn(async move {
        let mut deltas = Vec::new();
        while let Some(delta) = rx.recv().await {
            assert!(!delta.is_empty());
            deltas.push(delta);
        }
        deltas
    });
    (tx, handle)
}

fn expect_client_error(result: Result<IrohClient, IrohError>, context: &str) -> IrohError {
    match result {
        Err(error) => error,
        Ok(client) => {
            drop(client);
            panic!("{context}: unexpectedly bound client");
        }
    }
}

fn expect_node_error(result: Result<IrohNode, IrohError>, context: &str) -> IrohError {
    match result {
        Err(error) => error,
        Ok(node) => {
            drop(node);
            panic!("{context}: unexpectedly started node");
        }
    }
}

async fn start_mesh_node(
    seed: u8,
    authority: &Identity,
    issued: u64,
    ttl_ms: u64,
    nonce_seed: u8,
    revocations: Vec<SignedMeshRevocation>,
) -> (IrohNode, Arc<Worker>, SignedMeshInvite) {
    let worker = mock_worker(seed, device(4_096, 1_024));
    let invite = signed_invite(authority, node_id_of(seed), issued, ttl_ms, nonce_seed);
    let node = IrohNode::start_mesh(
        secret(seed),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: revocations,
        },
    )
    .await
    .expect("start mesh node");
    (node, worker, invite)
}

async fn delegated_client(
    delegate_seed: u8,
    invitee_seed: u8,
    invite: SignedMeshInvite,
    bootstraps: Vec<EndpointAddr>,
    revocations: Vec<SignedMeshRevocation>,
) -> IrohClient {
    let delegation = delegation_for(invitee_seed, invite, delegate_seed);
    IrohClient::bind_mesh(
        secret(delegate_seed),
        offline_client_config(),
        bootstraps,
        MeshClientConfig {
            delegation,
            initial_revocations: revocations,
        },
    )
    .await
    .expect("bind mesh client")
}

async fn delegated_client_with_cache(
    delegate_seed: u8,
    invitee_seed: u8,
    invite: SignedMeshInvite,
    bootstraps: Vec<EndpointAddr>,
    revocations: Vec<SignedMeshRevocation>,
    cache: tensornet_iroh::MeshCacheHandle,
) -> IrohClient {
    let delegation = delegation_for(invitee_seed, invite, delegate_seed);
    IrohClient::bind_mesh_with_cache(
        secret(delegate_seed),
        offline_client_config(),
        bootstraps,
        MeshClientConfig {
            delegation,
            initial_revocations: revocations,
        },
        cache,
    )
    .await
    .expect("bind mesh client with cache")
}

async fn raw_endpoint(seed: u8, alpns: Vec<Vec<u8>>) -> Endpoint {
    let builder = Endpoint::builder(presets::Minimal)
        .secret_key(secret(seed))
        .alpns(alpns)
        .relay_mode(RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr(
            "127.0.0.1:0"
                .parse::<std::net::SocketAddr>()
                .expect("loopback bind addr"),
        )
        .expect("valid bind addr");
    builder.bind().await.expect("bind raw endpoint")
}

async fn raw_mesh_directory_request(
    seed: u8,
    addr: EndpointAddr,
    request: &MeshDirectoryMessage,
) -> MeshDirectoryMessage {
    let raw = raw_endpoint(seed, Vec::new()).await;
    let connection = raw
        .connect(addr, ALPN_DIRECTORY_MESH)
        .await
        .expect("connect mesh directory");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_mesh_directory_frame(&mut send, request)
        .await
        .expect("write mesh directory request");
    let _ = send.finish();
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        read_mesh_directory_frame(&mut recv),
    )
    .await
    .expect("reply timeout")
    .expect("frame read")
    .expect("frame");
    connection.close(0u32.into(), b"done");
    raw.close().await;
    response
}

/// Sends a mesh inference request over `ALPN_INFERENCE_MESH` with an auth
/// preamble, returning the raw terminal `WireFrame`.
async fn raw_mesh_infer(
    delegate_seed: u8,
    addr: EndpointAddr,
    delegation: MeshDelegation,
    request: InferRequest,
) -> WireFrame {
    let raw = raw_endpoint(delegate_seed, Vec::new()).await;
    let connection = raw
        .connect(addr, ALPN_INFERENCE_MESH)
        .await
        .expect("connect mesh inference");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    let auth = MeshAuth { delegation };
    write_mesh_auth_frame(&mut send, &auth)
        .await
        .expect("write mesh auth");
    let frame = WireFrame::new(WireBody::Request(request));
    write_frame(&mut send, &frame)
        .await
        .expect("write inference request");
    let _ = send.finish();
    let response = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("frame");
    connection.close(0u32.into(), b"done");
    raw.close().await;
    response
}

struct RawMeshDirectoryHandler {
    response: Arc<dyn Fn() -> MeshDirectoryMessage + Send + Sync>,
}

impl std::fmt::Debug for RawMeshDirectoryHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawMeshDirectoryHandler")
    }
}

impl ProtocolHandler for RawMeshDirectoryHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let _ = read_mesh_directory_frame(&mut recv).await;
        let message = (self.response)();
        if write_mesh_directory_frame(&mut send, &message)
            .await
            .is_ok()
        {
            let _ = send.finish();
        }
        let _ = tokio::time::timeout(Duration::from_millis(200), connection.closed()).await;
        Ok(())
    }
}

async fn start_raw_mesh_directory_server(
    seed: u8,
    response: impl Fn() -> MeshDirectoryMessage + Send + Sync + 'static,
) -> (Router, EndpointAddr) {
    let endpoint = raw_endpoint(seed, vec![ALPN_DIRECTORY_MESH.to_vec()]).await;
    let addr = endpoint.addr();
    let router = Router::builder(endpoint)
        .accept(
            ALPN_DIRECTORY_MESH,
            RawMeshDirectoryHandler {
                response: Arc::new(response),
            },
        )
        .spawn();
    (router, addr)
}

#[tokio::test]
async fn mesh_directory_sync_delegated_client_and_transitive_gossip() {
    let authority = authority_seed(200);
    let now = unix_ms_now().expect("clock");
    let (node_a, _worker_a, invite_a) =
        start_mesh_node(1, &authority, now, DEFAULT_MANIFEST_TTL_MS, 1, Vec::new()).await;
    let (node_b, _worker_b, _invite_b) =
        start_mesh_node(2, &authority, now, DEFAULT_MANIFEST_TTL_MS, 2, Vec::new()).await;
    let id_a = node_a.node_id();
    let id_b = node_b.node_id();

    // Delegated client endpoint (delegate seed 50 != invitee 1) admitted by
    // both mesh servers using node A's invite.
    let client1 = delegated_client(
        50,
        1,
        invite_a.clone(),
        vec![node_a.addr(), node_b.addr()],
        Vec::new(),
    )
    .await;
    let first = client1.directory_view().await.expect("first sync");
    let ids: Vec<NodeId> = first
        .manifests
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert_eq!(ids.len(), 2, "expected A and B: {ids:?}");
    assert!(ids.contains(&id_a) && ids.contains(&id_b));
    assert!(first.revocations.is_empty(), "mesh revocations stay scoped");
    // Second query offers the populated cache to both servers (transitive
    // gossip through A's cache).
    let second = client1.directory_view().await.expect("second sync");
    assert_eq!(second.manifests.len(), 2);

    // A fresh delegated client bootstrapping only A sees B via A's cache.
    let client2 = delegated_client(51, 1, invite_a, vec![node_a.addr()], Vec::new()).await;
    let gossiped = client2.directory_view().await.expect("gossiped view");
    let ids: Vec<NodeId> = gossiped
        .manifests
        .iter()
        .map(|manifest| manifest.manifest.node_id)
        .collect();
    assert!(
        ids.contains(&id_a) && ids.contains(&id_b),
        "expected A+B from one bootstrap: {ids:?}"
    );
    let now = unix_ms_now().expect("clock");
    for manifest in &gossiped.manifests {
        manifest.verify_at(now).expect("gossiped manifest verifies");
    }

    client1.close().await;
    client2.close().await;
    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn mesh_inference_non_stream_and_stream_settle_via_coordinator() {
    let authority = authority_seed(201);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite) =
        start_mesh_node(3, &authority, now, DEFAULT_MANIFEST_TTL_MS, 3, Vec::new()).await;
    let worker_id = node.node_id();
    let client = Arc::new(delegated_client(60, 3, invite, vec![node.addr()], Vec::new()).await);
    let coordinator = coordinator_for(&client, 61, 100_000);

    let outcome = coordinator.chat(chat_request(8)).await.expect("mesh chat");
    assert_eq!(outcome.node, worker_id);
    assert!(!outcome.output.is_empty());
    assert_eq!(outcome.completion_tokens, 8);
    assert_eq!(outcome.cost, 96);
    assert_eq!(outcome.receipt.signer, worker_id);
    assert_eq!(
        coordinator
            .balance(worker_id)
            .expect("worker balance")
            .earned,
        96
    );

    let (tx, collect) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let streamed = coordinator
        .chat_stream(chat_request(24), tx)
        .await
        .expect("mesh stream");
    let deltas = collect.await.expect("collect");
    assert!(deltas.len() > 1, "expected multiple deltas: {deltas:?}");
    assert_eq!(deltas.concat(), streamed.output);
    assert_eq!(streamed.node, worker_id);
    assert_eq!(streamed.completion_tokens, 24);
    assert_eq!(streamed.receipt.signer, worker_id);

    drop(coordinator);
    let client = Arc::try_unwrap(client).ok().expect("sole client");
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_shared_cache_propagates_revocation_and_runtime_fail_closed() {
    let authority = authority_seed(202);
    let now = unix_ms_now().expect("clock");
    let (node_a, _worker_a, invite_a) =
        start_mesh_node(4, &authority, now, DEFAULT_MANIFEST_TTL_MS, 4, Vec::new()).await;
    let (node_b, _worker_b, _invite_b) =
        start_mesh_node(5, &authority, now, DEFAULT_MANIFEST_TTL_MS, 5, Vec::new()).await;
    let shared_a = node_a.mesh_cache_handle().expect("mesh cache handle");
    let id_a = node_a.node_id();

    // Client A shares the node A cache (as the CLI does).
    let client_a = delegated_client_with_cache(
        70,
        4,
        invite_a.clone(),
        vec![node_a.addr(), node_b.addr()],
        Vec::new(),
        shared_a.clone(),
    )
    .await;
    let view = client_a.directory_view().await.expect("warm sync");
    assert!(view.manifests.iter().any(|m| m.manifest.node_id == id_a));

    // Client C seeds member-A revocation and offers it to A and B during sync.
    let revoke_a = signed_revocation(&authority, MeshRevocationSubject::Member(id_a), now);
    let client_c = delegated_client(
        71,
        6,
        signed_invite(&authority, node_id_of(6), now, DEFAULT_MANIFEST_TTL_MS, 6),
        vec![node_a.addr(), node_b.addr()],
        vec![revoke_a.clone()],
    )
    .await;
    let c_view = client_c.directory_view().await.expect("C sync");
    let c_ids: Vec<NodeId> = c_view
        .manifests
        .iter()
        .map(|m| m.manifest.node_id)
        .collect();
    assert!(
        !c_ids.contains(&id_a),
        "A must be dropped from C view: {c_ids:?}"
    );
    assert!(c_ids.contains(&node_b.node_id()));

    // A's shared client immediately fails closed without another offer.
    let error = client_a
        .directory_view()
        .await
        .expect_err("revoked client must fail closed");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("revoked or expired")),
        "got {error:?}"
    );
    let target_error = client_a
        .infer(id_a, infer_request("hi", 4))
        .await
        .expect_err("revoked client must refuse inference");
    assert!(
        matches!(target_error, NetError::Transport(ref message) if message.contains("revoked or expired")),
        "got {target_error:?}"
    );

    // A server rejects inference even from a raw caller whose cache does not
    // know about the revocation (server-side own check).
    let raw_response = raw_mesh_infer(
        72,
        node_a.addr(),
        delegation_for(4, invite_a.clone(), 72),
        infer_request("hi", 4),
    )
    .await;
    match raw_response.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(
                remote.message.contains("revoked or expired"),
                "{}",
                remote.message
            );
        }
        other => panic!("expected revoked server error, got {other:?}"),
    }

    // A directory view from B's client also hides A.
    let client_b = delegated_client(
        73,
        5,
        signed_invite(&authority, node_id_of(5), now, DEFAULT_MANIFEST_TTL_MS, 5),
        vec![node_b.addr()],
        vec![revoke_a],
    )
    .await;
    let b_view = client_b.directory_view().await.expect("B sync");
    assert!(!b_view.manifests.iter().any(|m| m.manifest.node_id == id_a));
    let inactive = client_b
        .infer(id_a, infer_request("hi", 4))
        .await
        .expect_err("revoked target must not be dialed");
    assert!(
        matches!(inactive, NetError::Transport(ref message) if message.contains("not an active member")),
        "got {inactive:?}"
    );

    client_a.close().await;
    client_c.close().await;
    client_b.close().await;
    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

#[tokio::test]
async fn mesh_add_mesh_revocation_shared_fails_closed() {
    let authority = authority_seed(203);
    let now = unix_ms_now().expect("clock");
    let (node_a, _worker_a, invite_a) =
        start_mesh_node(7, &authority, now, DEFAULT_MANIFEST_TTL_MS, 7, Vec::new()).await;
    let shared = node_a.mesh_cache_handle().expect("handle");
    let client = delegated_client_with_cache(
        74,
        7,
        invite_a.clone(),
        vec![node_a.addr()],
        Vec::new(),
        shared,
    )
    .await;
    let id_a = node_a.node_id();
    client.directory_view().await.expect("warm");
    let revoke = signed_revocation(
        &authority,
        MeshRevocationSubject::Invite(invite_a.nonce()),
        now,
    );
    client
        .add_mesh_revocation(revoke)
        .expect("add mesh revocation");
    assert!(matches!(
        client.directory_view().await,
        Err(NetError::Transport(message)) if message.contains("revoked or expired")
    ));
    // Shared node server cache immediately fails closed too.
    let raw_response = raw_mesh_infer(
        75,
        node_a.addr(),
        delegation_for(7, invite_a, 75),
        infer_request("hi", 4),
    )
    .await;
    match raw_response.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(
                remote.message.contains("revoked or expired"),
                "{}",
                remote.message
            );
        }
        other => panic!("expected revoked server error, got {other:?}"),
    }
    let _ = (id_a, client);
    node_a.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_invite_expiry_runtime_fails_closed() {
    let authority = authority_seed(204);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite) = start_mesh_node(8, &authority, now, 4_000, 8, Vec::new()).await;
    let id = node.node_id();
    let client = delegated_client(76, 8, invite.clone(), vec![node.addr()], Vec::new()).await;
    // A second client bound while the invite is still valid must also fail
    // closed locally once it expires.
    let fresh = delegated_client(77, 8, invite.clone(), vec![node.addr()], Vec::new()).await;
    assert!(
        client
            .directory_view()
            .await
            .expect("before expiry")
            .manifests
            .iter()
            .any(|m| m.manifest.node_id == id)
    );
    let remaining = invite
        .expires_unix_ms()
        .saturating_sub(unix_ms_now().expect("clock"));
    tokio::time::sleep(Duration::from_millis(remaining + 200)).await;
    // Client refuses locally because its own invite expired.
    assert!(matches!(
        client.directory_view().await,
        Err(NetError::Transport(message)) if message.contains("revoked or expired")
    ));
    let error = fresh
        .infer(id, infer_request("hi", 4))
        .await
        .expect_err("expired invite must reject");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("revoked or expired")),
        "got {error:?}"
    );
    // Direct raw request reaches the server's own-membership check.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let raw = raw_endpoint(78, Vec::new()).await;
        let connection = raw
            .connect(node.addr(), ALPN_DIRECTORY_MESH)
            .await
            .expect("connect mesh dir");
        let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
        let request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation_for(8, invite.clone(), 78),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: Vec::new(),
                revocations: Vec::new(),
            },
        });
        write_mesh_directory_frame(&mut send, &request)
            .await
            .expect("write request");
        let _ = send.finish();
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            read_mesh_directory_frame(&mut recv),
        )
        .await
        .expect("timeout")
        .expect("read")
        .expect("frame");
        connection.close(0u32.into(), b"done");
        raw.close().await;
        if let MeshDirectoryMessage::Error(remote) = response {
            assert!(
                remote.message.contains("revoked or expired")
                    || remote.message.contains("mesh admission denied"),
                "{}",
                remote.message
            );
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "server did not reject expired invite in time"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    client.close().await;
    fresh.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_admission_denies_wrong_mesh_expired_tampered_and_revoked_callers() {
    let mesh_authority = authority_seed(205);
    let other_authority = authority_seed(206);
    let now = unix_ms_now().expect("clock");
    let revoked_b = signed_revocation(
        &mesh_authority,
        MeshRevocationSubject::Member(node_id_of(9)),
        now,
    );
    let (node, _worker, invite_a) = start_mesh_node(
        10,
        &mesh_authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        10,
        vec![revoked_b],
    )
    .await;
    let addr = node.addr();

    // Foreign-mesh structurally valid request -> InvalidRequest mesh mismatch.
    let foreign_invite = signed_invite(
        &other_authority,
        node_id_of(91),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        91,
    );
    let foreign = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(91, foreign_invite, 92),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&other_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(92, addr.clone(), &foreign).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
            assert_eq!(remote.message, "mesh id mismatch");
        }
        other => panic!("expected mesh id mismatch error, got {other:?}"),
    }

    // Expired invite delegation -> admission denied.
    let expired_invite = signed_invite(&mesh_authority, node_id_of(93), now - 10_000, 5_000, 93);
    let expired_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(93, expired_invite, 94),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(94, addr.clone(), &expired_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denied, got {other:?}"),
    }

    // Tampered proof -> admission denied.
    let mut tampered_delegation = delegation_for(10, invite_a.clone(), 95);
    tampered_delegation.proof[0] ^= 0xff;
    let tampered_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: tampered_delegation,
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(95, addr.clone(), &tampered_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denied, got {other:?}"),
    }

    // Delegate bound to a different endpoint id -> admission denied.
    let wrong_delegate = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(10, invite_a.clone(), 96),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(97, addr.clone(), &wrong_delegate).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denied, got {other:?}"),
    }

    // Revoked caller member -> admission denied.
    let invite_b = signed_invite(
        &mesh_authority,
        node_id_of(9),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        9,
    );
    let revoked_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(9, invite_b.clone(), 98),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(98, addr.clone(), &revoked_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denied, got {other:?}"),
    }

    // Unauthorized caller offering a valid member record: rejected before
    // mutation (tampered proof, offers include valid C member).
    let mut unauthorized = delegation_for(10, invite_a.clone(), 99);
    unauthorized.proof[0] ^= 0xff;
    let member_c = mesh_member(&mesh_authority, 11, now, 11);
    let unauthorized_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: unauthorized,
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: vec![member_c],
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(99, addr.clone(), &unauthorized_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denied, got {other:?}"),
    }
    let valid_client =
        delegated_client(100, 10, invite_a.clone(), vec![addr.clone()], Vec::new()).await;
    let view = valid_client.directory_view().await.expect("view");
    assert!(
        !view
            .manifests
            .iter()
            .any(|m| m.manifest.node_id == node_id_of(11)),
        "unauthorized offers must not mutate cache"
    );

    // Caller offering its own revocation: merged, then caller denied and
    // future requests rejected.
    let self_revoke = signed_revocation(
        &mesh_authority,
        MeshRevocationSubject::Member(node_id_of(12)),
        now,
    );
    let invite_12 = signed_invite(
        &mesh_authority,
        node_id_of(12),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        12,
    );
    let self_offer = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(12, invite_12.clone(), 101),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: vec![mesh_member(&mesh_authority, 12, now, 12)],
            revocations: vec![self_revoke],
        },
    });
    match raw_mesh_directory_request(101, addr.clone(), &self_offer).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected caller denied after own revocation, got {other:?}"),
    }
    let follow_up = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(12, invite_12, 102),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&mesh_authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    match raw_mesh_directory_request(102, addr, &follow_up).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected revoked caller denied, got {other:?}"),
    }
    let view = valid_client.directory_view().await.expect("view");
    assert!(
        !view
            .manifests
            .iter()
            .any(|m| m.manifest.node_id == node_id_of(12))
    );
    valid_client.close().await;
    node.shutdown().await.expect("shutdown node");
}

fn empty_mesh_view(authority: &Identity) -> MeshDirectoryView {
    MeshDirectoryView {
        mesh_id: mesh_id(authority),
        members: Vec::new(),
        revocations: Vec::new(),
    }
}

#[tokio::test]
async fn mesh_pinned_own_member_and_revocation_survive_hostile_full_caches() {
    let authority = authority_seed(207);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite_a) =
        start_mesh_node(20, &authority, now, DEFAULT_MANIFEST_TTL_MS, 20, Vec::new()).await;
    let id_a = node.node_id();
    let addr = node.addr();
    let delegation = delegation_for(20, invite_a.clone(), 110);

    // 1. 64 hostile fresh members cannot evict the pinned own member; own is
    // packed first and wire response stays capped at 64 members.
    let hostile_members: Vec<MeshMember> = (30u8..94)
        .map(|seed| mesh_member(&authority, seed, now, seed))
        .collect();
    assert_eq!(hostile_members.len(), 64);
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: hostile_members,
                revocations: Vec::new(),
            },
        }),
    )
    .await;
    let response_view = match response {
        MeshDirectoryMessage::SyncResponse(view) => view,
        other => panic!("expected sync response, got {other:?}"),
    };
    assert_eq!(response_view.members.len(), MAX_MESH_MEMBERS);
    assert_eq!(response_view.members[0].node_id(), id_a);
    assert_eq!(response_view.members[0].invite_nonce(), invite_a.nonce());

    // 2. Fill 64 stored revocation records (remote).
    let stored_revocations: Vec<SignedMeshRevocation> = (120u8..184)
        .map(|seed| {
            signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node_id_of(seed)),
                now,
            )
        })
        .collect();
    assert_eq!(stored_revocations.len(), MAX_MESH_REVOCATIONS);
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: Vec::new(),
                revocations: stored_revocations,
            },
        }),
    )
    .await;
    assert!(matches!(response, MeshDirectoryMessage::SyncResponse(_)));

    // 3. Fill 64 revocation tombstones with another batch of valid subjects.
    let tombstone_revocations: Vec<SignedMeshRevocation> = (185u8..249)
        .map(|seed| {
            signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node_id_of(seed)),
                now,
            )
        })
        .collect();
    assert_eq!(tombstone_revocations.len(), MAX_MESH_REVOCATION_TOMBSTONES);
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: Vec::new(),
                revocations: tombstone_revocations,
            },
        }),
    )
    .await;
    assert!(matches!(response, MeshDirectoryMessage::SyncResponse(_)));

    // A tombstoned member cannot resurrect on the next merge: offer member 185
    // (tombstoned above) without any revocation.
    let resurrect = mesh_member(&authority, 185, now, 185);
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: vec![resurrect],
                revocations: Vec::new(),
            },
        }),
    )
    .await;
    let view = match response {
        MeshDirectoryMessage::SyncResponse(view) => view,
        other => panic!("expected sync response, got {other:?}"),
    };
    assert!(
        !view
            .members
            .iter()
            .any(|member| member.node_id() == node_id_of(185)),
        "tombstoned member must not resurrect"
    );

    // 4. A different member offers the node's own authority revocation: own
    // membership fails closed even though both caches are full.
    let invite_b = signed_invite(
        &authority,
        node_id_of(112),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        112,
    );
    let delegation_b = delegation_for(112, invite_b, 110);
    let own_revocation = signed_revocation(&authority, MeshRevocationSubject::Member(id_a), now);
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation_b.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: Vec::new(),
                revocations: vec![own_revocation],
            },
        }),
    )
    .await;
    match response {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(
                remote.message.contains("revoked or expired"),
                "{}",
                remote.message
            );
        }
        other => panic!("expected own membership error, got {other:?}"),
    }

    // Subsequent directory and inference requests fail closed even from a
    // valid raw caller.
    let response = raw_mesh_directory_request(
        110,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation_b.clone(),
            offers: empty_mesh_view(&authority),
        }),
    )
    .await;
    assert!(matches!(
        response,
        MeshDirectoryMessage::Error(RemoteError {
            code: RemoteErrorCode::HandlerFailed,
            ..
        })
    ));
    let inference = raw_mesh_infer(110, addr, delegation_b, infer_request("hi", 4)).await;
    match inference.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert!(
                remote.message.contains("revoked or expired"),
                "{}",
                remote.message
            );
        }
        other => panic!("expected revoked inference error, got {other:?}"),
    }
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_cross_mesh_and_public_isolation() {
    let authority = authority_seed(208);
    let other_authority = authority_seed(211);
    let now = unix_ms_now().expect("clock");

    // Public node P.
    let public_worker = mock_worker(130, device(4_096, 1_024));
    let public_node = IrohNode::start(
        secret(130),
        offline_server_config(),
        public_worker.clone(),
        public_worker.clone(),
    )
    .await
    .expect("start public node");

    // Mesh M node A and mesh O node B.
    let (mesh_a, _worker_a, invite_a) =
        start_mesh_node(20, &authority, now, DEFAULT_MANIFEST_TTL_MS, 20, Vec::new()).await;
    let (mesh_b, _worker_b, _invite_b) = start_mesh_node(
        21,
        &other_authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        21,
        Vec::new(),
    )
    .await;

    // Public client bootstrapping mesh A + public P sees only P.
    let public_client = IrohClient::bind(
        secret(131),
        offline_client_config(),
        vec![mesh_a.addr(), public_node.addr()],
    )
    .await
    .expect("public client");
    let view = public_client.directory_view().await.expect("public view");
    assert_eq!(view.manifests.len(), 1);
    assert_eq!(view.manifests[0].manifest.node_id, public_node.node_id());

    // Public directory ALPN is not accepted by a mesh node; mesh directory
    // ALPN is not accepted by a public node.
    let raw_public = raw_endpoint(132, Vec::new()).await;
    assert!(
        tokio::time::timeout(
            Duration::from_secs(5),
            raw_public.connect(mesh_a.addr(), ALPN_DIRECTORY_V2)
        )
        .await
        .expect("timeout")
        .is_err(),
        "mesh node must reject public directory ALPN"
    );
    let raw_mesh = raw_endpoint(133, Vec::new()).await;
    assert!(
        tokio::time::timeout(
            Duration::from_secs(5),
            raw_mesh.connect(public_node.addr(), ALPN_DIRECTORY_MESH)
        )
        .await
        .expect("timeout")
        .is_err(),
        "public node must reject mesh directory ALPN"
    );
    // Public inference ALPNs are also rejected by the mesh node.
    assert!(
        tokio::time::timeout(
            Duration::from_secs(5),
            raw_public.connect(mesh_a.addr(), ALPN_INFERENCE)
        )
        .await
        .expect("timeout")
        .is_err()
    );
    // Mux ALPNs preserve the public/mesh isolation.
    for alpn in [
        ALPN_DIRECTORY_MUX,
        ALPN_INFERENCE_MUX,
        ALPN_INFERENCE_STREAM_MUX,
        ALPN_SHARD_MUX,
    ] {
        assert!(
            tokio::time::timeout(
                Duration::from_secs(5),
                raw_public.connect(mesh_a.addr(), alpn)
            )
            .await
            .expect("timeout")
            .is_err(),
            "mesh node must reject public mux ALPN {alpn:?}"
        );
    }
    for alpn in [
        ALPN_DIRECTORY_MESH_MUX,
        ALPN_INFERENCE_MESH_MUX,
        ALPN_INFERENCE_STREAM_MESH_MUX,
    ] {
        assert!(
            tokio::time::timeout(
                Duration::from_secs(5),
                raw_mesh.connect(public_node.addr(), alpn)
            )
            .await
            .expect("timeout")
            .is_err(),
            "public node must reject mesh mux ALPN {alpn:?}"
        );
    }
    assert!(
        tokio::time::timeout(
            Duration::from_secs(5),
            raw_mesh.connect(mesh_a.addr(), ALPN_INFERENCE_STREAM_MESH)
        )
        .await
        .is_ok(),
        "mesh node should accept mesh stream ALPN"
    );

    // Mesh client cannot use a public server.
    let public_only_mesh_client = delegated_client(
        134,
        20,
        invite_a.clone(),
        vec![public_node.addr()],
        Vec::new(),
    )
    .await;
    assert!(matches!(
        public_only_mesh_client.directory_view().await,
        Err(NetError::Transport(message)) if message.contains("all mesh bootstrap peers failed")
    ));

    // Mesh M client against mesh O node B is rejected (mesh mismatch).
    let cross_mesh_client =
        delegated_client(135, 20, invite_a, vec![mesh_b.addr()], Vec::new()).await;
    let error = cross_mesh_client
        .directory_view()
        .await
        .expect_err("cross-mesh query must fail");
    assert!(
        matches!(error, NetError::Transport(ref message) if message.contains("mesh id mismatch")),
        "got {error:?}"
    );

    // Starting a mesh node with a revocation from another mesh fails.
    let foreign_revocation = signed_revocation(
        &other_authority,
        MeshRevocationSubject::Member(node_id_of(22)),
        now,
    );
    let worker_22 = mock_worker(22, device(4_096, 1_024));
    let invite_22 = signed_invite(&authority, node_id_of(22), now, DEFAULT_MANIFEST_TTL_MS, 22);
    let error = expect_node_error(
        IrohNode::start_mesh(
            secret(22),
            offline_server_config(),
            worker_22.clone(),
            worker_22,
            MeshServerConfig {
                invite: invite_22,
                initial_revocations: vec![foreign_revocation],
            },
        )
        .await,
        "foreign revocation must fail startup",
    );
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("mesh")),
        "got {error:?}"
    );

    public_client.close().await;
    raw_public.close().await;
    raw_mesh.close().await;
    public_only_mesh_client.close().await;
    cross_mesh_client.close().await;
    public_node.shutdown().await.expect("shutdown public");
    mesh_a.shutdown().await.expect("shutdown mesh a");
    mesh_b.shutdown().await.expect("shutdown mesh b");
}

#[tokio::test]
async fn mesh_client_rejects_hostile_raw_directory_responses() {
    let authority = authority_seed(212);
    let other = authority_seed(213);
    let now = unix_ms_now().expect("clock");
    let invite = signed_invite(&authority, node_id_of(23), now, DEFAULT_MANIFEST_TTL_MS, 23);

    // Raw server seed must match the response's own member node id when a
    // valid response is expected; for failure cases the raw server simply
    // returns malformed/foreign responses.
    let cases: Vec<(u8, MeshDirectoryMessage)> = vec![
        (
            140,
            MeshDirectoryMessage::SyncResponse(empty_mesh_view(&authority)),
        ),
        (
            141,
            MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
                delegation: delegation_for(23, invite.clone(), 141),
                offers: empty_mesh_view(&authority),
            }),
        ),
        (
            142,
            MeshDirectoryMessage::Error(RemoteError::new(
                None,
                RemoteErrorCode::HandlerFailed,
                "mesh admission denied",
            )),
        ),
        (
            143,
            MeshDirectoryMessage::SyncResponse(MeshDirectoryView {
                mesh_id: mesh_id(&other),
                members: Vec::new(),
                revocations: Vec::new(),
            }),
        ),
    ];
    for (seed, response) in cases {
        let response_for_server = response.clone();
        let (router, addr) =
            start_raw_mesh_directory_server(seed, move || response_for_server.clone()).await;
        // The client's own identity/invite is for node 23; raw server's
        // response must be rejected regardless of which defect it carries.
        let client = delegated_client(seed + 1, 23, invite.clone(), vec![addr], Vec::new()).await;
        assert!(
            client.directory_view().await.is_err(),
            "hostile raw response case seed {seed} must fail: {response:?}"
        );
        client.close().await;
        router.shutdown().await.expect("shutdown raw server");
    }
}

#[tokio::test]
async fn mesh_server_ignores_invalid_offered_records() {
    let authority = authority_seed(214);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite_a) =
        start_mesh_node(23, &authority, now, DEFAULT_MANIFEST_TTL_MS, 23, Vec::new()).await;
    let id_a = node.node_id();
    let addr = node.addr();
    let delegation = delegation_for(23, invite_a.clone(), 150);

    let valid_c = mesh_member(&authority, 24, now, 24);
    let mut tampered_member = mesh_member(&authority, 25, now, 25);
    tampered_member.invite.signature[0] ^= 0xff;
    let mut tampered_revocation = signed_revocation(
        &authority,
        MeshRevocationSubject::Member(node_id_of(26)),
        now,
    );
    tampered_revocation.signature[0] ^= 0xff;
    let future_revocation = signed_revocation(
        &authority,
        MeshRevocationSubject::Member(node_id_of(27)),
        now + 10_000_000,
    );
    let response = raw_mesh_directory_request(
        150,
        addr.clone(),
        &MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members: vec![valid_c, tampered_member],
                revocations: vec![tampered_revocation, future_revocation],
            },
        }),
    )
    .await;
    let view = match response {
        MeshDirectoryMessage::SyncResponse(view) => view,
        other => panic!("expected sync response, got {other:?}"),
    };
    let ids: Vec<NodeId> = view.members.iter().map(MeshMember::node_id).collect();
    assert!(ids.contains(&id_a));
    assert!(ids.contains(&node_id_of(24)));
    assert!(!ids.contains(&node_id_of(25)));
    assert!(!ids.contains(&node_id_of(26)));
    assert!(!ids.contains(&node_id_of(27)));
    assert!(view.revocations.is_empty());

    // Server still works for inference with the same invite delegation.
    let response = raw_mesh_infer(150, addr, delegation, infer_request("hi", 4)).await;
    assert!(
        matches!(response.body, WireBody::Response(_)),
        "expected inference response, got {:?}",
        response.body
    );
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_client_startup_validation_and_caps() {
    let authority = authority_seed(215);
    let other = authority_seed(216);
    let now = unix_ms_now().expect("clock");
    let invite_a = signed_invite(&authority, node_id_of(28), now, DEFAULT_MANIFEST_TTL_MS, 28);
    let worker_a = mock_worker(28, device(4_096, 1_024));
    let node_a = IrohNode::start_mesh(
        secret(28),
        offline_server_config(),
        worker_a.clone(),
        worker_a.clone(),
        MeshServerConfig {
            invite: invite_a.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start node a");
    let handle_a = node_a.mesh_cache_handle().expect("handle a");

    // Wrong delegate binding.
    let wrong_delegate = MeshDelegation::sign(
        &Identity::from_seed([28u8; 32]),
        invite_a.clone(),
        node_id_of(99),
    )
    .expect("sign delegation");
    let error = expect_client_error(
        IrohClient::bind_mesh(
            secret(160),
            offline_client_config(),
            vec![node_a.addr()],
            MeshClientConfig {
                delegation: wrong_delegate,
                initial_revocations: Vec::new(),
            },
        )
        .await,
        "wrong delegate must fail",
    );
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("delegate")),
        "got {error:?}"
    );

    // Expired invite/delegation.
    let expired_invite = signed_invite(&authority, node_id_of(28), now - 10_000, 5_000, 29);
    let expired_delegation = MeshDelegation::sign(
        &Identity::from_seed([28u8; 32]),
        expired_invite,
        node_id_of(160),
    )
    .expect("sign expired delegation");
    let error = expect_client_error(
        IrohClient::bind_mesh(
            secret(160),
            offline_client_config(),
            vec![node_a.addr()],
            MeshClientConfig {
                delegation: expired_delegation,
                initial_revocations: Vec::new(),
            },
        )
        .await,
        "expired delegation must fail",
    );
    assert!(matches!(error, IrohError::Mesh(_)), "got {error:?}");

    // Own revocation in initial list (member and invite).
    let member_revocation = signed_revocation(
        &authority,
        MeshRevocationSubject::Member(node_id_of(28)),
        now,
    );
    let invite_revocation = signed_revocation(
        &authority,
        MeshRevocationSubject::Invite(invite_a.nonce()),
        now,
    );
    for revocation in [member_revocation, invite_revocation] {
        let error = expect_client_error(
            IrohClient::bind_mesh(
                secret(160),
                offline_client_config(),
                vec![node_a.addr()],
                MeshClientConfig {
                    delegation: delegation_for(28, invite_a.clone(), 160),
                    initial_revocations: vec![revocation],
                },
            )
            .await,
            "own revocation must fail",
        );
        assert!(matches!(error, IrohError::Mesh(_)), "got {error:?}");
    }

    // Wrong-mesh initial revocation.
    let wrong_mesh_revocation =
        signed_revocation(&other, MeshRevocationSubject::Member(node_id_of(30)), now);
    let error = expect_client_error(
        delegated_client_result(
            160,
            28,
            invite_a.clone(),
            vec![node_a.addr()],
            vec![wrong_mesh_revocation],
        )
        .await,
        "wrong mesh revocation must fail",
    );
    assert!(matches!(error, IrohError::Mesh(_)), "got {error:?}");

    // Over-capacity initial revocation list (>64 distinct).
    let too_many: Vec<SignedMeshRevocation> = (0u8..65)
        .map(|index| {
            let mut seed = [0u8; 32];
            seed[0] = index;
            signed_revocation(
                &authority,
                MeshRevocationSubject::Member(Identity::from_seed(seed).node_id()),
                now,
            )
        })
        .collect();
    let error = expect_client_error(
        delegated_client_result(160, 28, invite_a.clone(), vec![node_a.addr()], too_many).await,
        "over-capacity revocations must fail",
    );
    assert!(matches!(error, IrohError::Mesh(_)), "got {error:?}");

    // Duplicates + canonical losers are accepted (64 distinct + duplicate).
    let mut accepted = Vec::new();
    for index in 0u8..64 {
        let mut seed = [0u8; 32];
        seed[0] = index;
        accepted.push(signed_revocation(
            &authority,
            MeshRevocationSubject::Member(Identity::from_seed(seed).node_id()),
            now,
        ));
    }
    accepted.push(accepted[0].clone());
    let client = delegated_client_result(160, 28, invite_a.clone(), vec![node_a.addr()], accepted)
        .await
        .expect("duplicates within distinct cap are accepted");
    client.close().await;

    // Cache handle mismatches: pin/mesh of node A used for node B config.
    let invite_b = signed_invite(&authority, node_id_of(31), now, DEFAULT_MANIFEST_TTL_MS, 31);
    let worker_b = mock_worker(31, device(4_096, 1_024));
    let node_b = IrohNode::start_mesh(
        secret(31),
        offline_server_config(),
        worker_b.clone(),
        worker_b.clone(),
        MeshServerConfig {
            invite: invite_b.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start node b");
    let error = expect_client_error(
        IrohClient::bind_mesh_with_cache(
            secret(160),
            offline_client_config(),
            vec![node_b.addr()],
            MeshClientConfig {
                delegation: delegation_for(31, invite_b, 160),
                initial_revocations: Vec::new(),
            },
            handle_a.clone(),
        )
        .await,
        "pin mismatch must fail",
    );
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("pinned")),
        "got {error:?}"
    );

    // Cross-authority cache handle mismatch (mesh id differs).
    let other_authority = authority_seed(219);
    let other_invite = signed_invite(
        &other_authority,
        node_id_of(35),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        35,
    );
    let error = expect_client_error(
        IrohClient::bind_mesh_with_cache(
            secret(160),
            offline_client_config(),
            Vec::new(),
            MeshClientConfig {
                delegation: delegation_for(35, other_invite, 160),
                initial_revocations: Vec::new(),
            },
            handle_a.clone(),
        )
        .await,
        "cross-authority cache mismatch must fail",
    );
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("cache does not match")),
        "got {error:?}"
    );

    // add_mesh_revocation wrong mesh and capacity errors.
    let revoke_client =
        delegated_client(162, 28, invite_a.clone(), vec![node_a.addr()], Vec::new()).await;
    let wrong_mesh_revocation = signed_revocation(
        &other_authority,
        MeshRevocationSubject::Member(node_id_of(36)),
        now,
    );
    let error = revoke_client
        .add_mesh_revocation(wrong_mesh_revocation)
        .expect_err("wrong mesh revocation");
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("does not match")),
        "got {error:?}"
    );
    for index in 0u8..64 {
        let mut seed = [0u8; 32];
        seed[0] = index;
        seed[1] = 0x5a;
        let revocation = signed_revocation(
            &authority,
            MeshRevocationSubject::Member(NodeId::new(seed)),
            now,
        );
        revoke_client
            .add_mesh_revocation(revocation)
            .expect("fill client mesh revocation cache");
    }
    let mut extra_seed = [0u8; 32];
    extra_seed[0] = 0xff;
    extra_seed[1] = 0x5a;
    let error = revoke_client
        .add_mesh_revocation(signed_revocation(
            &authority,
            MeshRevocationSubject::Member(NodeId::new(extra_seed)),
            now,
        ))
        .expect_err("mesh revocation cache full");
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("full")),
        "got {error:?}"
    );
    revoke_client.close().await;

    // add_mesh_revocation in public mode errors.
    let public_client = IrohClient::bind(secret(161), offline_client_config(), vec![node_a.addr()])
        .await
        .expect("public client");
    let error = public_client
        .add_mesh_revocation(signed_revocation(
            &authority,
            MeshRevocationSubject::Member(node_id_of(30)),
            now,
        ))
        .expect_err("public client has no mesh");
    assert!(
        matches!(error, IrohError::Mesh(ref message) if message.contains("not configured")),
        "got {error:?}"
    );
    public_client.close().await;

    // Node startup rejections.
    for (seed, invite, revocations, needle) in [
        (
            34,
            signed_invite(&authority, node_id_of(35), now, DEFAULT_MANIFEST_TTL_MS, 35),
            Vec::new(),
            "invitee",
        ),
        (
            34,
            signed_invite(&authority, node_id_of(34), now - 10_000, 5_000, 36),
            Vec::new(),
            "invite",
        ),
        (
            34,
            signed_invite(&authority, node_id_of(34), now, DEFAULT_MANIFEST_TTL_MS, 37),
            vec![signed_revocation(
                &other,
                MeshRevocationSubject::Member(node_id_of(36)),
                now,
            )],
            "mesh",
        ),
        (
            34,
            signed_invite(&authority, node_id_of(34), now, DEFAULT_MANIFEST_TTL_MS, 38),
            vec![signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node_id_of(34)),
                now,
            )],
            "revoked",
        ),
        (
            34,
            signed_invite(&authority, node_id_of(34), now, DEFAULT_MANIFEST_TTL_MS, 38),
            vec![signed_revocation(
                &authority,
                MeshRevocationSubject::Invite(nonce(38)),
                now,
            )],
            "revoked",
        ),
        (
            34,
            signed_invite(&authority, node_id_of(34), now, DEFAULT_MANIFEST_TTL_MS, 39),
            (0u8..65)
                .map(|index| {
                    let mut seed = [0u8; 32];
                    seed[0] = index;
                    seed[1] = 0x66;
                    signed_revocation(
                        &authority,
                        MeshRevocationSubject::Member(NodeId::new(seed)),
                        now,
                    )
                })
                .collect(),
            "too many distinct mesh revocations",
        ),
    ] {
        let worker = mock_worker(seed, device(4_096, 1_024));
        let error = expect_node_error(
            IrohNode::start_mesh(
                secret(seed),
                offline_server_config(),
                worker.clone(),
                worker,
                MeshServerConfig {
                    invite,
                    initial_revocations: revocations,
                },
            )
            .await,
            "invalid mesh node startup must fail",
        );
        assert!(
            matches!(error, IrohError::Mesh(ref message) if message.contains(needle)),
            "expected {needle:?}, got {error:?}"
        );
    }

    node_a.shutdown().await.expect("shutdown a");
    node_b.shutdown().await.expect("shutdown b");
}

async fn delegated_client_result(
    delegate_seed: u8,
    invitee_seed: u8,
    invite: SignedMeshInvite,
    bootstraps: Vec<EndpointAddr>,
    revocations: Vec<SignedMeshRevocation>,
) -> Result<IrohClient, IrohError> {
    let delegation = delegation_for(invitee_seed, invite, delegate_seed);
    IrohClient::bind_mesh(
        secret(delegate_seed),
        offline_client_config(),
        bootstraps,
        MeshClientConfig {
            delegation,
            initial_revocations: revocations,
        },
    )
    .await
}

#[tokio::test]
async fn mesh_server_rejects_wrong_directory_kind_and_closes_on_malformed_frames() {
    let authority = authority_seed(220);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite) =
        start_mesh_node(45, &authority, now, DEFAULT_MANIFEST_TTL_MS, 45, Vec::new()).await;
    let addr = node.addr();

    // Wrong directory message kinds -> InvalidRequest error response.
    for wrong in [
        MeshDirectoryMessage::SyncResponse(empty_mesh_view(&authority)),
        MeshDirectoryMessage::Error(RemoteError::new(
            None,
            RemoteErrorCode::Internal,
            "not a request",
        )),
    ] {
        match raw_mesh_directory_request(190, addr.clone(), &wrong).await {
            MeshDirectoryMessage::Error(remote) => {
                assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
                assert_eq!(remote.message, "expected a mesh directory sync request");
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    // Malformed/truncated mesh auth frame closes without a terminal frame.
    let raw = raw_endpoint(191, Vec::new()).await;
    let connection = raw
        .connect(addr.clone(), ALPN_INFERENCE_MESH)
        .await
        .expect("connect mesh inference");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    send.write_all(&[0, 0, 0, 10, 0, 1])
        .await
        .expect("partial auth");
    let _ = send.finish();
    let result = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("timeout");
    assert!(
        matches!(result, Ok(None) | Err(_)),
        "malformed auth must close without terminal frame: {result:?}"
    );
    connection.close(0u32.into(), b"done");
    raw.close().await;

    // Valid auth followed by a malformed/truncated wire request frame closes
    // without a terminal frame (mirrors public path).
    let raw = raw_endpoint(192, Vec::new()).await;
    let connection = raw
        .connect(addr.clone(), ALPN_INFERENCE_MESH)
        .await
        .expect("connect mesh inference");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_mesh_auth_frame(
        &mut send,
        &MeshAuth {
            delegation: delegation_for(45, invite.clone(), 192),
        },
    )
    .await
    .expect("write auth");
    send.write_all(&[0, 0, 0, 1, 0])
        .await
        .expect("truncated wire frame");
    let _ = send.finish();
    let result = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("timeout");
    assert!(
        matches!(result, Ok(None) | Err(_)),
        "malformed request must close without terminal frame: {result:?}"
    );
    connection.close(0u32.into(), b"done");
    raw.close().await;

    // Missing auth preamble (direct wire frame) closes without a terminal.
    let raw = raw_endpoint(193, Vec::new()).await;
    let connection = raw
        .connect(addr, ALPN_INFERENCE_MESH)
        .await
        .expect("connect mesh inference");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_frame(
        &mut send,
        &WireFrame::new(WireBody::Request(infer_request("hi", 4))),
    )
    .await
    .expect("wire request without auth");
    let _ = send.finish();
    let result = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("timeout");
    assert!(
        matches!(result, Ok(None) | Err(_)),
        "missing auth must close without terminal frame: {result:?}"
    );
    connection.close(0u32.into(), b"done");
    raw.close().await;

    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_invite_rotation_over_quic_revokes_old_invite_and_readmits_new_one() {
    let authority = authority_seed(221);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite_a) =
        start_mesh_node(46, &authority, now, DEFAULT_MANIFEST_TTL_MS, 46, Vec::new()).await;
    let addr = node.addr();
    let delegation = delegation_for(46, invite_a, 200);
    let id_c = node_id_of(47);

    let offer = |members: Vec<MeshMember>, revocations: Vec<SignedMeshRevocation>| {
        MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
            delegation: delegation.clone(),
            offers: MeshDirectoryView {
                mesh_id: mesh_id(&authority),
                members,
                revocations,
            },
        })
    };
    let response_member_ids = |response: MeshDirectoryMessage| -> Vec<NodeId> {
        match response {
            MeshDirectoryMessage::SyncResponse(view) => {
                view.members.iter().map(MeshMember::node_id).collect()
            }
            other => panic!("expected sync response, got {other:?}"),
        }
    };

    let old_member = mesh_member(&authority, 47, now, 47);
    let ids = response_member_ids(
        raw_mesh_directory_request(200, addr.clone(), &offer(vec![old_member], Vec::new())).await,
    );
    assert!(ids.contains(&id_c), "old invite member should be admitted");

    let revoke_old = signed_revocation(&authority, MeshRevocationSubject::Invite(nonce(47)), now);
    let ids = response_member_ids(
        raw_mesh_directory_request(200, addr.clone(), &offer(Vec::new(), vec![revoke_old])).await,
    );
    assert!(
        !ids.contains(&id_c),
        "revoked invite member must be removed from view"
    );

    let new_member = MeshMember {
        invite: signed_invite(&authority, id_c, now, DEFAULT_MANIFEST_TTL_MS, 48),
        manifest: signed_manifest_for(47, now),
    };
    let ids = response_member_ids(
        raw_mesh_directory_request(200, addr, &offer(vec![new_member], Vec::new())).await,
    );
    assert!(
        ids.contains(&id_c),
        "re-invited member with a fresh nonce should be readmitted"
    );
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_stream_per_invitee_limiter_is_shared_across_distinct_delegates() {
    let authority = authority_seed(222);
    let now = unix_ms_now().expect("clock");
    let seed = 48u8;
    let worker = mock_worker(seed, device(4_096, 1_024));
    let invite = signed_invite(
        &authority,
        node_id_of(seed),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        48,
    );
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let service: Arc<dyn NodeService> = Arc::new(BlockingService {
        entered: entered.clone(),
        release: release.clone(),
    });
    let mut config = offline_server_config();
    config.max_in_flight_per_peer = 1;
    let node = IrohNode::start_mesh(
        secret(seed),
        config,
        service,
        worker.clone(),
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start blocking mesh node");
    let node_id = node.node_id();
    let client1 =
        Arc::new(delegated_client(210, seed, invite.clone(), vec![node.addr()], Vec::new()).await);
    let client2 =
        Arc::new(delegated_client(211, seed, invite, vec![node.addr()], Vec::new()).await);
    client1.directory_view().await.expect("client1 sync");
    client2.directory_view().await.expect("client2 sync");

    let (tx1, collect1) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let first = tokio::spawn({
        let client1 = client1.clone();
        async move {
            client1
                .infer_stream(node_id, infer_request("first", 4), tx1)
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .expect("first stream entered service");

    let (tx2, collect2) = collect_channel(STREAM_CHANNEL_CAPACITY);
    let second_error = client2
        .infer_stream(node_id, infer_request("second", 4), tx2)
        .await
        .expect_err("second delegate stream must hit per-peer cap");
    match second_error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "too many in-flight requests");
        }
        other => panic!("expected overloaded remote error, got {other:?}"),
    }
    assert!(
        collect2.await.expect("collect2").is_empty(),
        "overloaded stream emits no chunks"
    );

    release.notify_one();
    let first_result = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("first stream completes")
        .expect("join");
    match first_result {
        Err(NetError::Remote(remote)) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "released");
        }
        other => panic!("expected released handler error, got {other:?}"),
    }
    assert!(
        collect1.await.expect("collect1").is_empty(),
        "failed blocking service emits no chunks"
    );
    client1.close().await;
    client2.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_stream_admission_rejection_emits_terminal_error_without_chunks() {
    let authority = authority_seed(218);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite) =
        start_mesh_node(44, &authority, now, DEFAULT_MANIFEST_TTL_MS, 44, Vec::new()).await;
    let mut delegation = delegation_for(44, invite, 180);
    delegation.proof[0] ^= 0xff;
    let request = infer_request("hi", 4);
    let request_id = request.request_id.clone();

    let raw = raw_endpoint(180, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_STREAM_MESH)
        .await
        .expect("connect mesh stream");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    write_mesh_auth_frame(&mut send, &MeshAuth { delegation })
        .await
        .expect("write auth");
    write_frame(&mut send, &WireFrame::new(WireBody::Request(request)))
        .await
        .expect("write request");
    let _ = send.finish();
    let frame = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("frame read")
        .expect("terminal frame");
    match frame.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.request_id, Some(request_id));
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected terminal admission error, got {other:?}"),
    }
    // No further stream chunks are emitted.
    assert!(
        tokio::time::timeout(Duration::from_secs(2), read_frame(&mut recv))
            .await
            .map(|result| matches!(result, Ok(None)))
            .unwrap_or(false),
        "connection should close after terminal error"
    );
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

struct BlockingService {
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl NodeService for BlockingService {
    async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
        self.entered.notify_one();
        self.release.notified().await;
        Err(NetError::Handler("released".to_owned()))
    }
}

#[tokio::test]
async fn mesh_per_invitee_limiter_is_shared_across_distinct_delegates() {
    let authority = authority_seed(217);
    let now = unix_ms_now().expect("clock");
    let seed = 33u8;
    let worker = mock_worker(seed, device(4_096, 1_024));
    let invite = signed_invite(
        &authority,
        node_id_of(seed),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        33,
    );
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let service: Arc<dyn NodeService> = Arc::new(BlockingService {
        entered: entered.clone(),
        release: release.clone(),
    });
    let mut config = offline_server_config();
    config.max_in_flight_per_peer = 1;
    config.max_in_flight_requests = 8;
    let node = IrohNode::start_mesh(
        secret(seed),
        config,
        service,
        worker.clone(),
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start blocking mesh node");
    let node_id = node.node_id();

    let client1 =
        Arc::new(delegated_client(170, seed, invite.clone(), vec![node.addr()], Vec::new()).await);
    let client2 =
        Arc::new(delegated_client(171, seed, invite, vec![node.addr()], Vec::new()).await);
    // Populate active member caches before dialing.
    client1.directory_view().await.expect("client1 sync");
    client2.directory_view().await.expect("client2 sync");

    let first = tokio::spawn({
        let client1 = client1.clone();
        async move { client1.infer(node_id, infer_request("first", 4)).await }
    });
    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .expect("first request entered service");

    // A second ephemeral delegate for the same invitee must share the
    // per-peer limiter slot and be rejected as overloaded.
    let second_error = client2
        .infer(node_id, infer_request("second", 4))
        .await
        .expect_err("second delegate must hit per-peer cap");
    match second_error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "too many in-flight requests");
        }
        other => panic!("expected overloaded remote error, got {other:?}"),
    }

    release.notify_one();
    let first_result = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("first completes")
        .expect("join");
    match first_result {
        Err(NetError::Remote(remote)) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "released");
        }
        other => panic!("expected released handler error, got {other:?}"),
    }

    client1.close().await;
    client2.close().await;
    node.shutdown().await.expect("shutdown node");
}

fn bucket(burst: u32, refill_ms: u64) -> TokenBucketConfig {
    TokenBucketConfig {
        burst,
        refill_interval: Duration::from_millis(refill_ms),
    }
}

fn rate_limit(ip: TokenBucketConfig, key: TokenBucketConfig) -> RateLimitConfig {
    RateLimitConfig { ip, key }
}

fn high_rate() -> RateLimitConfig {
    rate_limit(bucket(64, 60_000), bucket(64, 60_000))
}

async fn start_mesh_node_with_config(
    seed: u8,
    authority: &Identity,
    issued: u64,
    config: IrohServerConfig,
) -> (IrohNode, Arc<Worker>, SignedMeshInvite) {
    let worker = mock_worker(seed, device(4_096, 1_024));
    let invite = signed_invite(
        authority,
        node_id_of(seed),
        issued,
        DEFAULT_MANIFEST_TTL_MS,
        seed,
    );
    let node = IrohNode::start_mesh(
        secret(seed),
        config,
        worker.clone(),
        worker.clone(),
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start mesh node with config");
    let node_worker = worker;
    (node, node_worker, invite)
}

#[tokio::test]
async fn mesh_auth_rate_limit_rejects_before_auth_and_recovers() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(240);
    let seed = 141u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = rate_limit(bucket(16, 60_000), bucket(1, 60_000));
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let client = delegated_client(241, seed, invite, vec![node.addr()], Vec::new()).await;
    client.directory_view().await.expect("first mesh sync");
    let error = client
        .directory_view()
        .await
        .expect_err("second mesh auth stream must be rate limited");
    match error {
        NetError::Transport(message) => {
            assert!(
                message.contains("mesh auth rate limit exceeded"),
                "structured pre-auth denial must surface in the directory error: {message}"
            );
        }
        other => panic!("expected directory transport error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 1);
    assert_eq!(snapshot.mesh_auth_overloaded_total, 0);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    assert_eq!(snapshot.mesh_auth_active, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown node");

    // Recovery is timing-safe: sleep past the short refill interval, then
    // assert only that the next sync succeeds (no tight deny window).
    let authority = authority_seed(248);
    let seed = 142u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = rate_limit(bucket(16, 60_000), bucket(1, 150));
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let client = delegated_client(249, seed, invite, vec![node.addr()], Vec::new()).await;
    client
        .directory_view()
        .await
        .expect("first sync on refill node");
    tokio::time::sleep(Duration::from_millis(300)).await;
    client
        .directory_view()
        .await
        .expect("mesh auth rate bucket refilled");
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 0);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_auth_concurrency_per_ip_blocks_rotating_keys() {
    let authority = authority_seed(242);
    let now = unix_ms_now().expect("clock");
    let seed = 143u8;
    let mut config = offline_server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_mesh_auth_in_flight = 2;
    config.abuse.max_mesh_auth_per_ip = 1;
    config.abuse.max_mesh_auth_per_peer = 1;
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(143, &authority, now, config).await;
    let addr = node.addr();

    let raw1 = raw_endpoint(245, Vec::new()).await;
    let conn1 = raw1
        .connect(addr.clone(), ALPN_INFERENCE_MESH)
        .await
        .expect("holder connect");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let snapshot = node.metrics();
        if snapshot.mesh_auth_active == 1 && snapshot.mesh_auth_attempts_total == 1 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "holder never acquired mesh auth permit: {snapshot:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    // A different endpoint key from the same IP must be rejected even though
    // the global mesh-auth cap still has one free slot.
    let raw2 = raw_endpoint(246, Vec::new()).await;
    let _ = raw2.connect(addr.clone(), ALPN_INFERENCE_MESH).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let snapshot = node.metrics();
        if snapshot.mesh_auth_attempts_total == 2
            && snapshot.mesh_auth_overloaded_total == 1
            && snapshot.mesh_auth_active == 1
        {
            assert_eq!(snapshot.mesh_auth_rate_limited_total, 0);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "rotating-key second connection not rejected: {snapshot:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    raw2.close().await;

    conn1.close(0u32.into(), b"done");
    raw1.close().await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if node.metrics().mesh_auth_active == 0 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "holder permit not released"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let client = delegated_client(247, seed, invite, vec![addr], Vec::new()).await;
    client
        .directory_view()
        .await
        .expect("valid peer admitted after holder closed");
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_overloaded_total, 1);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    assert_eq!(snapshot.mesh_auth_active, 0);
    client.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_inference_rate_uses_invitee_key_across_delegates() {
    let authority = authority_seed(243);
    let now = unix_ms_now().expect("clock");
    let seed = 144u8;
    let mut config = offline_server_config();
    config.abuse.inference_rate = rate_limit(bucket(16, 60_000), bucket(1, 60_000));
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let node_id = node.node_id();
    let client_a = delegated_client(248, seed, invite.clone(), vec![node.addr()], Vec::new()).await;
    let client_b = delegated_client(249, seed, invite, vec![node.addr()], Vec::new()).await;
    client_a.directory_view().await.expect("client_a sync");
    client_b.directory_view().await.expect("client_b sync");
    client_a
        .infer(node_id, infer_request("first", 4))
        .await
        .expect("first delegate inference");
    let error = client_b
        .infer(node_id, infer_request("second", 4))
        .await
        .expect_err("second delegate shares invitee rate bucket");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "inference rate limit exceeded");
        }
        other => panic!("expected invitee rate-limit error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.inference_responses_total, 1);
    assert_eq!(snapshot.inference_rate_limited_total, 1);
    assert_eq!(snapshot.inference_overloaded_total, 0);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    client_a.close().await;
    client_b.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_auth_denied_metric_counts_admission_and_offered_revocation_once() {
    let authority = authority_seed(244);
    let now = unix_ms_now().expect("clock");
    let seed = 145u8;
    let (node, _worker, invite) = start_mesh_node(
        seed,
        &authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        145,
        Vec::new(),
    )
    .await;
    let addr = node.addr();

    // Wrong frame kind is rejected before mesh admission: no denial metric.
    let raw = raw_endpoint(253, Vec::new()).await;
    let connection = raw
        .connect(addr.clone(), ALPN_INFERENCE_MESH)
        .await
        .expect("connect wrong frame");
    let (mut send, mut recv) = connection.open_bi().await.expect("open bi");
    let mut bad_wrong = delegation_for(seed, invite.clone(), 253);
    bad_wrong.proof[0] ^= 0xff;
    write_mesh_auth_frame(
        &mut send,
        &MeshAuth {
            delegation: bad_wrong,
        },
    )
    .await
    .expect("write wrong auth");
    let wrong_frame = WireFrame::new(WireBody::Error(RemoteError::new(
        None,
        RemoteErrorCode::Internal,
        "wrong kind",
    )));
    write_frame(&mut send, &wrong_frame)
        .await
        .expect("write wrong frame");
    let _ = send.finish();
    let reply = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut recv))
        .await
        .expect("reply timeout")
        .expect("read")
        .expect("frame");
    match reply.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::InvalidRequest);
            assert_eq!(remote.message, "expected an inference request frame");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected invalid-request error, got {other:?}"),
    }
    connection.close(0u32.into(), b"done");
    raw.close().await;
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    assert_eq!(snapshot.mesh_auth_attempts_total, 1);

    // Tampered inference delegation -> admission denied once.
    let mut bad = delegation_for(seed, invite, 250);
    bad.proof[0] ^= 0xff;
    let response = raw_mesh_infer(250, addr.clone(), bad, infer_request("hi", 4)).await;
    match response.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected admission denial, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_denied_total, 1);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);

    // Offered revocation of the caller in mesh directory sync -> denied once.
    let caller_invite = signed_invite(
        &authority,
        node_id_of(146),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        146,
    );
    let request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(146, caller_invite, 251),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&authority),
            members: Vec::new(),
            revocations: vec![signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node_id_of(146)),
                now,
            )],
        },
    });
    match raw_mesh_directory_request(251, addr, &request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected caller revocation denial, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_denied_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 3);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 0);
    node.shutdown().await.expect("shutdown node");

    // Offered revocation of the server's own membership -> membership invalid denial once.
    let authority_b = authority_seed(246);
    let seed_b = 147u8;
    let (node_b, _worker_b, _invite_b) = start_mesh_node(
        seed_b,
        &authority_b,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        147,
        Vec::new(),
    )
    .await;
    let caller_invite_b = signed_invite(
        &authority_b,
        node_id_of(148),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        148,
    );
    let request_b = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(148, caller_invite_b, 252),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&authority_b),
            members: Vec::new(),
            revocations: vec![signed_revocation(
                &authority_b,
                MeshRevocationSubject::Member(node_id_of(seed_b)),
                now,
            )],
        },
    });
    match raw_mesh_directory_request(252, node_b.addr(), &request_b).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh membership is revoked or expired");
        }
        other => panic!("expected own membership denial, got {other:?}"),
    }
    let snapshot = node_b.metrics();
    assert_eq!(snapshot.mesh_auth_denied_total, 1);
    assert_eq!(snapshot.mesh_auth_attempts_total, 1);
    node_b.shutdown().await.expect("shutdown node b");
}

struct BlockingMeshManifestSource {
    inner: Arc<Worker>,
    block_next: Arc<AtomicBool>,
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ManifestSource for BlockingMeshManifestSource {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        if self.block_next.swap(false, Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
        self.inner.manifests().await
    }
}

#[tokio::test]
async fn mesh_directory_overload_precedes_offered_revocation_denial() {
    let authority = authority_seed(247);
    let now = unix_ms_now().expect("clock");
    let seed = 150u8;
    let worker = mock_worker(seed, device(4_096, 1_024));
    let invite = signed_invite(
        &authority,
        node_id_of(seed),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        150,
    );
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let block_next = Arc::new(AtomicBool::new(false));
    let source = Arc::new(BlockingMeshManifestSource {
        inner: Arc::clone(&worker),
        block_next: Arc::clone(&block_next),
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let mut config = offline_server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_directory_in_flight = 1;
    config.abuse.max_directory_per_ip = 4;
    config.abuse.max_directory_per_peer = 4;
    config.abuse.directory_rate = high_rate();
    config.abuse.mesh_auth_rate = high_rate();
    let node = IrohNode::start_mesh(
        secret(seed),
        config,
        worker.clone(),
        source,
        MeshServerConfig {
            invite,
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("start mesh node");
    let addr = node.addr();
    block_next.store(true, Ordering::SeqCst);

    let caller_invite = signed_invite(
        &authority,
        node_id_of(151),
        now,
        DEFAULT_MANIFEST_TTL_MS,
        151,
    );
    let first_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(151, caller_invite.clone(), 180),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    });
    let first_addr = addr.clone();
    let first =
        tokio::spawn(
            async move { raw_mesh_directory_request(180, first_addr, &first_request).await },
        );
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("manifest source entered");

    let revoke_request = MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(151, caller_invite, 181),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(&authority),
            members: Vec::new(),
            revocations: vec![signed_revocation(
                &authority,
                MeshRevocationSubject::Member(node_id_of(151)),
                now,
            )],
        },
    });
    match raw_mesh_directory_request(181, addr.clone(), &revoke_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "too many in-flight directory requests");
        }
        other => panic!("expected directory overload, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.directory_overloaded_total, 1);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);

    release.notify_one();
    let first_response = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("first directory request completes")
        .expect("join");
    assert!(matches!(
        first_response,
        MeshDirectoryMessage::SyncResponse(_)
    ));
    match raw_mesh_directory_request(181, addr, &revoke_request).await {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::HandlerFailed);
            assert_eq!(remote.message, "mesh admission denied");
        }
        other => panic!("expected offered-revocation denial after release, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(snapshot.mesh_auth_denied_total, 1);
    assert_eq!(snapshot.directory_active, 0);
    node.shutdown().await.expect("shutdown node");
}

async fn wait_mesh_metrics(
    node: &IrohNode,
    label: &str,
    predicate: impl Fn(&tensornet_iroh::ServerMetricsSnapshot) -> bool,
) -> tensornet_iroh::ServerMetricsSnapshot {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    loop {
        let snapshot = node.metrics();
        if predicate(&snapshot) {
            return snapshot;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for mesh metrics ({label}): {snapshot:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn read_mux_mesh_stream_response(mut recv: iroh::endpoint::RecvStream) -> InferResponse {
    let mut assembled = String::new();
    loop {
        let frame = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv))
            .await
            .expect("stream timeout")
            .expect("frame read")
            .expect("frame");
        match frame.body {
            WireBody::StreamChunk(chunk) => assembled.push_str(&chunk.delta),
            WireBody::Response(response) => {
                assert_eq!(assembled, response.output);
                assert!(!response.output.is_empty());
                return *response;
            }
            WireBody::Error(remote) => panic!("stream failed: {remote:?}"),
            other => panic!("unexpected streaming frame {other:?}"),
        }
    }
}

async fn write_mux_mesh_request(
    connection: &Connection,
    delegation: &MeshDelegation,
    request: InferRequest,
) -> iroh::endpoint::RecvStream {
    let (mut send, recv) = connection.open_bi().await.expect("open mux bi");
    write_mesh_auth_frame(
        &mut send,
        &MeshAuth {
            delegation: delegation.clone(),
        },
    )
    .await
    .expect("write mesh auth");
    write_frame(&mut send, &WireFrame::new(WireBody::Request(request)))
        .await
        .expect("write request");
    let _ = send.finish();
    recv
}

#[tokio::test]
async fn mesh_mux_inference_streams_share_connection_with_auth_per_stream() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(250);
    let seed = 145u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(250, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_MESH_MUX)
        .await
        .expect("connect mesh mux inference");
    let delegation = delegation_for(seed, invite, 250);
    let mut streams = Vec::new();
    for prompt in ["mesh-one", "mesh-two"] {
        streams
            .push(write_mux_mesh_request(&connection, &delegation, infer_request(prompt, 4)).await);
    }
    for mut recv in streams {
        let frame = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv))
            .await
            .expect("reply timeout")
            .expect("frame read")
            .expect("frame");
        match frame.body {
            WireBody::Response(response) => assert!(!response.output.is_empty()),
            other => panic!("expected response, got {other:?}"),
        }
    }
    let snapshot = wait_mesh_metrics(&node, "mesh mux responses", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_active, 0);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_mux_streaming_inference_shares_connection() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(254);
    let seed = 147u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(254, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_STREAM_MESH_MUX)
        .await
        .expect("connect mesh mux stream");
    let delegation = delegation_for(seed, invite, 254);
    let mut streams = Vec::new();
    for prompt in ["mesh-stream-one", "mesh-stream-two"] {
        streams
            .push(write_mux_mesh_request(&connection, &delegation, infer_request(prompt, 4)).await);
    }
    for mut recv in streams {
        let mut assembled = String::new();
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(10), read_frame(&mut recv))
                .await
                .expect("stream timeout")
                .expect("frame read")
                .expect("frame");
            match frame.body {
                WireBody::StreamChunk(chunk) => assembled.push_str(&chunk.delta),
                WireBody::Response(response) => {
                    assert_eq!(assembled, response.output);
                    assert!(!response.output.is_empty());
                    break;
                }
                other => panic!("unexpected streaming frame {other:?}"),
            }
        }
    }
    let snapshot = wait_mesh_metrics(&node, "mesh mux stream responses", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_mux_pre_auth_overload_is_stream_scoped_and_connection_survives() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(252);
    let seed = 146u8;
    let mut config = offline_server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_mesh_auth_in_flight = 16;
    config.abuse.max_mesh_auth_per_ip = 8;
    config.abuse.max_mesh_auth_per_peer = 1;
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(252, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_MESH_MUX)
        .await
        .expect("connect mesh mux inference");
    let delegation = delegation_for(seed, invite, 252);
    // Holder stream sends a valid auth preamble and then stalls before the
    // request frame, keeping the single per-peer mesh-auth permit held.
    let (mut holder_send, mut holder_recv) = connection.open_bi().await.expect("holder open");
    write_mesh_auth_frame(
        &mut holder_send,
        &MeshAuth {
            delegation: delegation.clone(),
        },
    )
    .await
    .expect("holder auth");
    let snapshot = wait_mesh_metrics(&node, "holder mesh auth permit", |m| {
        m.mesh_auth_active == 1 && m.mesh_auth_attempts_total == 1
    })
    .await;
    assert_eq!(snapshot.connections_active, 1);

    // A second stream on the same connection is denied at the per-stream gate
    // with a structured Overloaded terminal; the connection stays open.
    let mut denied_recv = write_mux_mesh_request(
        &connection,
        &delegation,
        infer_request("denied-by-overload", 4),
    )
    .await;
    let denied = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut denied_recv))
        .await
        .expect("denied timeout")
        .expect("denied read")
        .expect("denied frame");
    match denied.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "too many in-flight mesh auth requests");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected structured overloaded error, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "pre-auth denial metrics", |m| {
        m.mesh_auth_attempts_total == 2 && m.mesh_auth_overloaded_total == 1
    })
    .await;
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.mesh_auth_active, 1);
    assert_eq!(snapshot.inference_started_total, 0);

    // The holder now sends its request and completes on the same connection;
    // the denied stream never consumed inference budget.
    write_frame(
        &mut holder_send,
        &WireFrame::new(WireBody::Request(infer_request("holder", 4))),
    )
    .await
    .expect("holder request");
    let _ = holder_send.finish();
    let holder = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut holder_recv))
        .await
        .expect("holder timeout")
        .expect("holder read")
        .expect("holder frame");
    match holder.body {
        WireBody::Response(response) => assert!(!response.output.is_empty()),
        other => panic!("expected holder response, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "holder completed", |m| {
        m.inference_responses_total == 1 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_overloaded_total, 1);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 0);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    assert_eq!(snapshot.inference_started_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_mux_pre_auth_rate_denial_is_stream_scoped() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(230);
    let seed = 150u8;
    let mut config = offline_server_config();
    // Long refill interval makes the immediate second request deterministically
    // hit the exhausted key bucket even on a loaded CI runner; the 2.3 s sleep
    // is comfortably more than one refill interval before recovery.
    config.abuse.mesh_auth_rate = rate_limit(bucket(64, 60_000), bucket(1, 2_000));
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(231, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_INFERENCE_STREAM_MESH_MUX)
        .await
        .expect("connect mesh mux streaming inference");
    let delegation = delegation_for(150, invite, 231);

    let first = write_mux_mesh_request(&connection, &delegation, infer_request("first", 4)).await;
    let first_response = read_mux_mesh_stream_response(first).await;
    assert!(!first_response.output.is_empty());

    // Immediate second streaming stream hits the key bucket and is denied with
    // a structured Overloaded terminal on that stream only.
    let mut denied =
        write_mux_mesh_request(&connection, &delegation, infer_request("second", 4)).await;
    let denied_frame = tokio::time::timeout(Duration::from_secs(5), read_frame(&mut denied))
        .await
        .expect("denied timeout")
        .expect("denied read")
        .expect("denied frame");
    match denied_frame.body {
        WireBody::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "mesh auth rate limit exceeded");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected structured rate-limit error, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "rate denial metrics", |m| {
        m.mesh_auth_attempts_total == 2
            && m.mesh_auth_rate_limited_total == 1
            && m.inference_responses_total == 1
    })
    .await;
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.mesh_auth_overloaded_total, 0);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    assert_eq!(snapshot.inference_started_total, 1);

    // Timing-safe recovery: wait past the refill interval, then a fresh
    // streaming stream on the same connection succeeds.
    tokio::time::sleep(Duration::from_millis(2_300)).await;
    let third = write_mux_mesh_request(&connection, &delegation, infer_request("third", 4)).await;
    let third_response = read_mux_mesh_stream_response(third).await;
    assert!(!third_response.output.is_empty());
    let snapshot = wait_mesh_metrics(&node, "recovered stream", |m| {
        m.inference_responses_total == 2 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.streams_accepted_total, 3);
    assert_eq!(snapshot.mesh_auth_attempts_total, 3);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 1);
    assert_eq!(snapshot.inference_started_total, 2);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

fn mesh_directory_mux_request(
    authority: &Identity,
    invitee_seed: u8,
    invite: SignedMeshInvite,
    delegate_seed: u8,
) -> MeshDirectoryMessage {
    MeshDirectoryMessage::SyncRequest(MeshSyncRequest {
        delegation: delegation_for(invitee_seed, invite, delegate_seed),
        offers: MeshDirectoryView {
            mesh_id: mesh_id(authority),
            members: Vec::new(),
            revocations: Vec::new(),
        },
    })
}

#[tokio::test]
async fn mesh_mux_directory_sync_shares_connection() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(234);
    let seed = 152u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(235, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_DIRECTORY_MESH_MUX)
        .await
        .expect("connect mesh mux directory");
    let request = mesh_directory_mux_request(&authority, seed, invite, 235);
    let mut recvs = Vec::new();
    for _ in 0..2 {
        let (mut send, recv) = connection.open_bi().await.expect("open dir mux bi");
        write_mesh_directory_frame(&mut send, &request)
            .await
            .expect("write mesh directory request");
        let _ = send.finish();
        recvs.push(recv);
    }
    for mut recv in recvs {
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            read_mesh_directory_frame(&mut recv),
        )
        .await
        .expect("mesh dir timeout")
        .expect("mesh dir read")
        .expect("mesh dir frame");
        match response {
            MeshDirectoryMessage::SyncResponse(view) => {
                assert!(
                    view.members
                        .iter()
                        .any(|member| member.node_id() == node.node_id())
                );
            }
            other => panic!("expected mesh directory sync response, got {other:?}"),
        }
    }
    let snapshot = wait_mesh_metrics(&node, "mesh mux directory metrics", |m| {
        m.directory_started_total == 2 && m.directory_active == 0 && m.streams_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_active, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_mux_directory_pre_auth_overload_is_stream_scoped() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(236);
    let seed = 154u8;
    let mut config = offline_server_config();
    config.io_timeout = Duration::from_secs(20);
    config.request_timeout = Duration::from_secs(20);
    config.abuse.max_mesh_auth_in_flight = 16;
    config.abuse.max_mesh_auth_per_ip = 8;
    config.abuse.max_mesh_auth_per_peer = 1;
    config.abuse.mesh_auth_rate = high_rate();
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let raw = raw_endpoint(237, Vec::new()).await;
    let connection = raw
        .connect(node.addr(), ALPN_DIRECTORY_MESH_MUX)
        .await
        .expect("connect mesh mux directory");
    let request = mesh_directory_mux_request(&authority, seed, invite, 237);
    let encoded = encode_mesh_directory_frame(&request).expect("encode mesh dir request");

    // Holder stream writes all but the last encoded byte, acquiring the single
    // per-peer mesh-auth permit and then stalling while reading the frame.
    let (mut holder_send, mut holder_recv) = connection.open_bi().await.expect("holder open");
    holder_send
        .write_all(&encoded[..encoded.len() - 1])
        .await
        .expect("holder partial directory frame");
    wait_mesh_metrics(&node, "directory holder permit", |m| {
        m.mesh_auth_active == 1 && m.mesh_auth_attempts_total == 1 && m.streams_active == 1
    })
    .await;

    // Second stream is denied at the per-stream pre-auth gate with a structured
    // MeshDirectoryMessage::Error on that stream only.
    let (mut denied_send, mut denied_recv) = connection.open_bi().await.expect("denied open");
    denied_send
        .write_all(&encoded)
        .await
        .expect("denied directory frame");
    let _ = denied_send.finish();
    let denied = tokio::time::timeout(
        Duration::from_secs(5),
        read_mesh_directory_frame(&mut denied_recv),
    )
    .await
    .expect("denied timeout")
    .expect("denied read")
    .expect("denied frame");
    match denied {
        MeshDirectoryMessage::Error(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "too many in-flight mesh auth requests");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected structured mesh directory overload error, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "directory denial metrics", |m| {
        m.mesh_auth_attempts_total == 2 && m.mesh_auth_overloaded_total == 1
    })
    .await;
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.directory_started_total, 0);
    assert_eq!(snapshot.mesh_auth_active, 1);

    // The holder finishes its frame and completes on the same connection.
    holder_send
        .write_all(&encoded[encoded.len() - 1..])
        .await
        .expect("holder final byte");
    let _ = holder_send.finish();
    let holder = tokio::time::timeout(
        Duration::from_secs(10),
        read_mesh_directory_frame(&mut holder_recv),
    )
    .await
    .expect("holder timeout")
    .expect("holder read")
    .expect("holder frame");
    match holder {
        MeshDirectoryMessage::SyncResponse(view) => {
            assert!(
                view.members
                    .iter()
                    .any(|member| member.node_id() == node.node_id())
            );
        }
        other => panic!("expected holder sync response, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "directory holder completed", |m| {
        m.directory_started_total == 1 && m.streams_active == 0 && m.mesh_auth_active == 0
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 1);
    assert_eq!(snapshot.connections_active, 1);
    assert_eq!(snapshot.streams_accepted_total, 2);
    assert_eq!(snapshot.mesh_auth_attempts_total, 2);
    assert_eq!(snapshot.mesh_auth_overloaded_total, 1);
    assert_eq!(snapshot.mesh_auth_rate_limited_total, 0);
    assert_eq!(snapshot.mesh_auth_denied_total, 0);
    connection.close(0u32.into(), b"done");
    raw.close().await;
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_client_mux_pre_auth_rate_denial_is_structured_remote_error() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(233);
    let seed = 156u8;
    let mut config = offline_server_config();
    config.abuse.mesh_auth_rate = rate_limit(bucket(64, 60_000), bucket(1, 2_000));
    let (node, _worker, invite) = start_mesh_node_with_config(seed, &authority, now, config).await;
    let node_id = node.node_id();
    let client = delegated_client(157, seed, invite, vec![node.addr()], Vec::new()).await;
    client
        .directory_view()
        .await
        .expect("mesh directory sync consumes the single auth token");

    // Inference uses a second pooled mux connection; its per-stream pre-auth
    // gate hits the exhausted key bucket and returns a structured Overloaded
    // error with no request id instead of closing the connection.
    let error = client
        .infer(node_id, infer_request("rate-limited", 4))
        .await
        .expect_err("mesh auth rate limit must reject the inference stream");
    match error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "mesh auth rate limit exceeded");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected structured remote overload error, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "structured pre-auth denial", |m| {
        m.mesh_auth_attempts_total == 2 && m.mesh_auth_rate_limited_total == 1
    })
    .await;
    assert_eq!(snapshot.inference_started_total, 0);
    assert_eq!(snapshot.inference_abort_budget_rejected_total, 0);
    assert_eq!(snapshot.connections_accepted_total, 2);
    assert_eq!(snapshot.connections_active, 2);

    // A second inference attempt reuses the same pooled connection (no new
    // connection, no close) and is again denied per stream.
    let second_error = client
        .infer(node_id, infer_request("rate-limited-again", 4))
        .await
        .expect_err("mesh auth rate limit still exhausted");
    match second_error {
        NetError::Remote(remote) => {
            assert_eq!(remote.code, RemoteErrorCode::Overloaded);
            assert_eq!(remote.message, "mesh auth rate limit exceeded");
            assert_eq!(remote.request_id, None);
        }
        other => panic!("expected structured remote overload error, got {other:?}"),
    }
    let snapshot = wait_mesh_metrics(&node, "second structured denial", |m| {
        m.mesh_auth_attempts_total == 3 && m.mesh_auth_rate_limited_total == 2
    })
    .await;
    assert_eq!(snapshot.connections_accepted_total, 2);
    assert_eq!(snapshot.connections_active, 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 2);
    assert_eq!(stats.connections_reused_total, 1);
    assert_eq!(stats.connections_open, 2);
    client.close().await;
    wait_mesh_metrics(&node, "mesh client connections closed", |m| {
        m.connections_active == 0
    })
    .await;
    node.shutdown().await.expect("shutdown node");
}

struct RawLegacyMeshInferHandler {
    worker: Arc<Worker>,
    connections: Arc<AtomicUsize>,
    streaming: bool,
}

impl std::fmt::Debug for RawLegacyMeshInferHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RawLegacyMeshInferHandler")
    }
}

impl ProtocolHandler for RawLegacyMeshInferHandler {
    async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
        self.connections.fetch_add(1, Ordering::SeqCst);
        let Ok((mut send, mut recv)) = connection.accept_bi().await else {
            return Ok(());
        };
        let Ok(Some(_auth)) = read_mesh_auth_frame(&mut recv).await else {
            return Ok(());
        };
        let Ok(Some(frame)) = read_frame(&mut recv).await else {
            return Ok(());
        };
        let WireBody::Request(request) = frame.body else {
            return Ok(());
        };
        let request_id = request.request_id.clone();
        if self.streaming {
            let (delta_tx, mut delta_rx) = mpsc::channel::<String>(64);
            let worker = Arc::clone(&self.worker);
            let service =
                tokio::spawn(async move { worker.handle_infer_stream(request, delta_tx).await });
            while let Some(delta) = delta_rx.recv().await {
                if delta.is_empty() {
                    continue;
                }
                for piece in split_text_chunks(&delta, MAX_CHUNK_BYTES) {
                    let chunk = WireFrame::new(WireBody::StreamChunk(StreamChunk {
                        request_id: request_id.clone(),
                        delta: piece.to_owned(),
                    }));
                    if write_frame(&mut send, &chunk).await.is_err() {
                        return Ok(());
                    }
                }
            }
            let result = service.await.expect("raw legacy mesh streaming task");
            let terminal = match result {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(error) => {
                    let (code, message) = match error {
                        NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                        other => (RemoteErrorCode::Internal, other.to_string()),
                    };
                    WireFrame::new(WireBody::Error(RemoteError::new(
                        Some(request_id),
                        code,
                        message,
                    )))
                }
            };
            let _ = write_frame(&mut send, &terminal).await;
        } else {
            let terminal = match self.worker.handle_infer(request).await {
                Ok(response) => WireFrame::new(WireBody::Response(Box::new(response))),
                Err(error) => {
                    let (code, message) = match error {
                        NetError::Handler(message) => (RemoteErrorCode::HandlerFailed, message),
                        other => (RemoteErrorCode::Internal, other.to_string()),
                    };
                    WireFrame::new(WireBody::Error(RemoteError::new(
                        Some(request_id),
                        code,
                        message,
                    )))
                }
            };
            let _ = write_frame(&mut send, &terminal).await;
        }
        let _ = send.finish();
        let _ = tokio::time::timeout(Duration::from_millis(150), connection.closed()).await;
        Ok(())
    }
}

#[tokio::test]
async fn mesh_client_falls_back_to_legacy_mesh_inference_alpns() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(246);

    // Non-streaming legacy mesh ALPN fallback (mux ALPN rejected at handshake).
    let (node, worker, invite) = start_mesh_node(
        158,
        &authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        158,
        Vec::new(),
    )
    .await;
    let cache = node.mesh_cache_handle().expect("mesh cache handle");
    node.shutdown().await.expect("shutdown mesh node");
    let endpoint = raw_endpoint(158, vec![ALPN_INFERENCE_MESH.to_vec()]).await;
    let addr = endpoint.addr();
    let connections = Arc::new(AtomicUsize::new(0));
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE_MESH,
            RawLegacyMeshInferHandler {
                worker: Arc::clone(&worker),
                connections: Arc::clone(&connections),
                streaming: false,
            },
        )
        .spawn();
    let client = delegated_client_with_cache(225, 158, invite, vec![addr], Vec::new(), cache).await;
    let node_id = node_id_of(158);
    for prompt in ["mesh-legacy-one", "mesh-legacy-two"] {
        let response = client
            .infer(node_id, infer_request(prompt, 4))
            .await
            .expect("legacy mesh inference fallback");
        assert!(!response.output.is_empty());
    }
    assert_eq!(connections.load(Ordering::SeqCst), 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);
    client.close().await;
    router
        .shutdown()
        .await
        .expect("shutdown legacy mesh router");

    // Streaming legacy mesh ALPN fallback.
    let (node, worker, invite) = start_mesh_node(
        159,
        &authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        159,
        Vec::new(),
    )
    .await;
    let cache = node.mesh_cache_handle().expect("mesh cache handle");
    node.shutdown().await.expect("shutdown mesh node");
    let endpoint = raw_endpoint(159, vec![ALPN_INFERENCE_STREAM_MESH.to_vec()]).await;
    let addr = endpoint.addr();
    let connections = Arc::new(AtomicUsize::new(0));
    let router = Router::builder(endpoint)
        .accept(
            ALPN_INFERENCE_STREAM_MESH,
            RawLegacyMeshInferHandler {
                worker: Arc::clone(&worker),
                connections: Arc::clone(&connections),
                streaming: true,
            },
        )
        .spawn();
    let client = delegated_client_with_cache(226, 159, invite, vec![addr], Vec::new(), cache).await;
    let node_id = node_id_of(159);
    for prompt in ["mesh-legacy-stream-one", "mesh-legacy-stream-two"] {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<String>(64);
        let drain = tokio::spawn(async move {
            let mut output = String::new();
            while let Some(piece) = rx.recv().await {
                output.push_str(&piece);
            }
            output
        });
        let response = client
            .infer_stream(node_id, infer_request(prompt, 4), tx)
            .await
            .expect("legacy mesh streaming fallback");
        let output = drain.await.expect("drain join");
        assert_eq!(response.output, output);
        assert!(!output.is_empty());
    }
    assert_eq!(connections.load(Ordering::SeqCst), 2);
    let stats = client.pool_stats();
    assert_eq!(stats.connections_opened_total, 0);
    assert_eq!(stats.connections_open, 0);
    client.close().await;
    router
        .shutdown()
        .await
        .expect("shutdown legacy mesh streaming router");
}

#[tokio::test]
async fn mesh_closed_pool_directory_does_not_probe_legacy() {
    let now = unix_ms_now().expect("clock");
    let authority = authority_seed(247);
    let seed = 160u8;
    let (node, _worker, invite) = start_mesh_node(
        seed,
        &authority,
        now,
        DEFAULT_MANIFEST_TTL_MS,
        seed,
        Vec::new(),
    )
    .await;
    let client = delegated_client(227, seed, invite, vec![node.addr()], Vec::new()).await;
    client.close().await;
    let error = client
        .directory_view()
        .await
        .expect_err("closed pool must fail mesh directory acquire");
    match error {
        NetError::Transport(message) => {
            assert!(message.contains("connection pool is closed"), "{message}");
        }
        other => panic!("expected closed pool transport error, got {other:?}"),
    }
    let snapshot = node.metrics();
    assert_eq!(
        snapshot.connections_accepted_total, 0,
        "closed pool must not probe legacy mesh directory ALPN"
    );
    node.shutdown().await.expect("shutdown node");
}

#[tokio::test]
async fn mesh_client_shard_is_unavailable_in_mesh_mode() {
    let authority = authority_seed(231);
    let now = unix_ms_now().expect("clock");
    let (node, _worker, invite) =
        start_mesh_node(60, &authority, now, DEFAULT_MANIFEST_TTL_MS, 60, Vec::new()).await;
    let client = delegated_client(61, 60, invite, vec![node.addr()], Vec::new()).await;
    let request_id = RequestId::parse("req-mesh-shard").expect("id");
    let error = client
        .shard(
            node_id_of(60),
            ShardRequest::Open(ShardOpen {
                request_id,
                chunk: 0,
                model: "shard-ref-tiny".to_owned(),
                layer_lo: 0,
                layer_hi: 1,
                context_tokens: 8,
            }),
        )
        .await
        .expect_err("mesh shard must be unavailable");
    match error {
        NetError::Transport(message) => {
            assert_eq!(message, "shard RPC is unavailable in mesh mode");
        }
        other => panic!("expected mesh-mode transport error, got {other:?}"),
    }
    assert_eq!(node.metrics().connections_accepted_total, 0);
    assert_eq!(client.pool_stats().connections_opened_total, 0);
    node.shutdown().await.expect("shutdown");
}
