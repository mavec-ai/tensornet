//! Integration tests for persisted directory/mesh state over localhost QUIC.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tensornet_core::{DeviceKind, DeviceProfile, NodeId, codec};
use tensornet_crypto::Identity;
use tensornet_engine::{Engine, MockEngine, mock_model};
use tensornet_iroh::{
    AbuseConfig, EndpointOptions, IrohClient, IrohClientConfig, IrohError, IrohNode,
    IrohServerConfig, MeshClientConfig, MeshServerConfig, SecretKey,
};
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, Directory, DirectoryCache, MANIFEST_SCHEMA_V1, MAX_MESH_CLOCK_SKEW_MS,
    MAX_MESH_REVOCATIONS, MESH_CACHE_SCHEMA_V1, MESH_SCHEMA_V1, ManifestSource, MeshDelegation,
    MeshDirectoryCache, MeshDirectoryCacheState, MeshId, MeshInvite, MeshMember, MeshRevocation,
    MeshRevocationSubject, NetError, NodeManifest, REVOCATION_SCHEMA_V1, Revocation,
    RevocationReason, SignedMeshInvite, SignedMeshRevocation, SignedNodeManifest, SignedRevocation,
    unix_ms_now,
};
use tensornet_node::Worker;
use tensornet_store::Store;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "tensornet-iroh-state-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod");
        Self { path }
    }

    fn state(&self) -> PathBuf {
        self.path.join("state")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn open_store(path: &Path) -> Arc<Store> {
    Arc::new(Store::open(path).expect("open store"))
}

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
        connect_timeout: Duration::from_secs(3),
        manifest_timeout: Duration::from_secs(5),
        infer_timeout: Duration::from_secs(8),
        straggler_grace: Duration::from_millis(1_500),
        directory_timeout: Duration::from_secs(8),
        pool: Default::default(),
    }
}

fn offline_server_config() -> IrohServerConfig {
    IrohServerConfig {
        endpoint: offline_endpoint_options(),
        io_timeout: Duration::from_secs(3),
        request_timeout: Duration::from_secs(8),
        close_grace: Duration::from_millis(200),
        max_in_flight_requests: 8,
        max_in_flight_per_peer: 2,
        abuse: AbuseConfig::default(),
        max_concurrent_streams: 16,
        connection_idle_timeout: Duration::from_secs(30),
    }
}

fn device() -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb: 4_096,
        reserve_mb: 1_024,
    }
}

fn secret(seed: u8) -> SecretKey {
    SecretKey::from_bytes(&[seed; 32])
}

fn node_id_of(seed: u8) -> NodeId {
    Identity::from_seed([seed; 32]).node_id()
}

fn mock_worker(seed: u8) -> Arc<Worker> {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    Arc::new(Worker::new(identity, engine, device()))
}

fn signed_revocation(seed: u8, issued: u64) -> SignedRevocation {
    let identity = Identity::from_seed([seed; 32]);
    SignedRevocation::sign(
        &identity,
        Revocation {
            schema: REVOCATION_SCHEMA_V1,
            node_id: identity.node_id(),
            issued_unix_ms: issued,
            reason: RevocationReason::Retired,
        },
    )
    .expect("sign revocation")
}

fn nonce(seed: u8) -> [u8; 16] {
    let mut nonce = [0u8; 16];
    nonce[0] = seed;
    nonce[15] = seed.wrapping_add(1).max(1);
    nonce
}

fn mesh_id_of(seed: u8) -> MeshId {
    MeshId::from_authority(&Identity::from_seed([seed; 32]))
}

fn signed_invite(
    authority_seed: u8,
    invitee: NodeId,
    issued: u64,
    ttl: u64,
    nonce_seed: u8,
) -> SignedMeshInvite {
    let authority = Identity::from_seed([authority_seed; 32]);
    SignedMeshInvite::sign(
        &authority,
        MeshInvite {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority),
            invitee,
            issued_unix_ms: issued,
            expires_unix_ms: issued + ttl,
            nonce: nonce(nonce_seed),
        },
    )
    .expect("sign invite")
}

fn signed_mesh_revocation(
    authority_seed: u8,
    subject: MeshRevocationSubject,
    issued: u64,
) -> SignedMeshRevocation {
    let authority = Identity::from_seed([authority_seed; 32]);
    SignedMeshRevocation::sign(
        &authority,
        MeshRevocation {
            schema: MESH_SCHEMA_V1,
            mesh_id: MeshId::from_authority(&authority),
            subject,
            issued_unix_ms: issued,
            reason: RevocationReason::Compromised,
        },
    )
    .expect("sign mesh revocation")
}

fn signed_manifest_for(identity: &Identity, issued: u64, engine: u8) -> SignedNodeManifest {
    SignedNodeManifest::sign(
        identity,
        NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: device(),
            models: vec![mock_model()],
            engine_digest: [engine; 32],
            issued_unix_ms: issued,
            expires_unix_ms: issued + DEFAULT_MANIFEST_TTL_MS,
        },
    )
    .expect("sign manifest")
}

struct ChangingSource {
    identity: Identity,
    calls: AtomicUsize,
}

#[async_trait::async_trait]
impl ManifestSource for ChangingSource {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let engine = u8::try_from(call % 250 + 1).expect("fits u8");
        let now = unix_ms_now().expect("clock");
        Ok(vec![signed_manifest_for(&self.identity, now, engine)])
    }
}

fn indexed_identity(index: u32) -> Identity {
    let mut seed = [0u8; 32];
    seed[0..4].copy_from_slice(&index.to_be_bytes());
    Identity::from_seed(seed)
}

fn sabotage_snapshot(state: &Path, name: &str) {
    fs::remove_file(state.join(name)).expect("remove snapshot");
    fs::create_dir(state.join(name)).expect("block snapshot path");
}

fn expect_state_err<T>(result: Result<T, IrohError>, context: &str) -> IrohError {
    match result {
        Err(error) => {
            assert!(matches!(error, IrohError::State(_)), "{context}: {error:?}");
            error
        }
        Ok(_) => panic!("{context}: expected IrohError::State"),
    }
}

fn assert_sanitized_remote(error: NetError, expected: &str, state: &Path) {
    let message = error.to_string();
    assert!(
        message.contains(&format!("remote error: internal_error: {expected}")),
        "{message}"
    );
    assert!(
        !message.contains(state.to_str().expect("utf8 state path")),
        "local path leaked: {message}"
    );
}

#[tokio::test]
async fn client_directory_revocation_survives_restart() {
    let temp = TempDir::new();
    let state = temp.state();
    let now = unix_ms_now().expect("clock");
    let worker = mock_worker(30);
    let node = IrohNode::start(
        secret(30),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
    )
    .await
    .expect("start node");
    let node_addr = node.addr();

    let store = open_store(&state);
    let client = IrohClient::bind_with_state(
        secret(31),
        offline_client_config(),
        vec![node_addr.clone()],
        Arc::clone(&store),
    )
    .await
    .expect("bind client");
    let revocation = signed_revocation(30, now);
    client
        .add_revocation(revocation.clone())
        .expect("add revocation");
    drop(client);
    drop(store);

    let store = open_store(&state);
    let client = IrohClient::bind_with_state(
        secret(31),
        offline_client_config(),
        vec![node_addr],
        Arc::clone(&store),
    )
    .await
    .expect("rebind client");
    let view = client.directory_view().await.expect("directory view");
    assert!(
        view.revocations
            .iter()
            .any(|signed| signed.revocation.node_id == node_id_of(30))
    );
    assert!(
        view.manifests
            .iter()
            .all(|signed| signed.manifest.node_id != node_id_of(30))
    );
    drop(client);
    drop(store);
    node.shutdown().await.expect("shutdown");

    // Corrupt snapshot is rejected with State.
    let state_dir = temp.state();
    fs::write(state_dir.join("directory.snapshot"), b"corrupt").expect("corrupt snapshot");
    let store = open_store(&state_dir);
    let error =
        match IrohClient::bind_with_state(secret(31), offline_client_config(), vec![], store).await
        {
            Err(error) => error,
            Ok(_) => panic!("corrupt state must fail"),
        };
    assert!(matches!(error, IrohError::State(_)), "{error:?}");
}

#[tokio::test]
async fn node_and_client_share_directory_state() {
    let temp = TempDir::new();
    let state = temp.state();
    let now = unix_ms_now().expect("clock");
    let store = open_store(&state);
    let worker = mock_worker(40);
    let revocation50 = signed_revocation(50, now);
    let node = IrohNode::start_with_revocations_and_state(
        secret(40),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
        vec![revocation50],
        Arc::clone(&store),
    )
    .await
    .expect("start node with state");
    let client = IrohClient::bind_with_cache_and_state(
        secret(41),
        offline_client_config(),
        vec![node.addr()],
        node.directory_cache_handle(),
        Arc::clone(&store),
    )
    .await
    .expect("bind shared client");
    let revocation51 = signed_revocation(51, now);
    client
        .add_revocation(revocation51)
        .expect("shared client revocation");
    drop(client);
    node.shutdown().await.expect("shutdown");
    drop(store);

    let store = open_store(&state);
    let cache = DirectoryCache::load(store, now).expect("load directory cache");
    assert!(cache.is_revoked(node_id_of(50)));
    assert!(cache.is_revoked(node_id_of(51)));
    assert_eq!(cache.pinned_node(), Some(node_id_of(40)));
}

#[tokio::test]
async fn node_directory_state_survives_restart() {
    let temp = TempDir::new();
    let state = temp.state();
    let now = unix_ms_now().expect("clock");
    let store = open_store(&state);
    let worker = mock_worker(60);
    let revocation61 = signed_revocation(61, now);
    let node = IrohNode::start_with_revocations_and_state(
        secret(60),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
        vec![revocation61.clone()],
        Arc::clone(&store),
    )
    .await
    .expect("start node");
    let node_addr = node.addr();
    let client = IrohClient::bind(secret(62), offline_client_config(), vec![node_addr.clone()])
        .await
        .expect("bind client");
    let before = fs::read(state.join("directory.snapshot")).expect("snapshot before");
    let view = client.directory_view().await.expect("first view");
    let view2 = client.directory_view().await.expect("second view");
    assert!(
        view.revocations
            .iter()
            .any(|signed| signed.revocation.node_id == node_id_of(61))
    );
    assert_eq!(view.manifests.len(), view2.manifests.len());
    assert_eq!(
        fs::read(state.join("directory.snapshot")).expect("snapshot after"),
        before,
        "repeated directory requests with fresh own manifests must not rewrite the snapshot"
    );
    drop(client);
    node.shutdown().await.expect("shutdown");

    // A different node identity cannot reuse the pinned state directory.
    let other_worker = mock_worker(63);
    let error = match IrohNode::start_with_state(
        secret(63),
        offline_server_config(),
        other_worker.clone(),
        other_worker,
        Arc::clone(&store),
    )
    .await
    {
        Err(error) => error,
        Ok(_) => panic!("different identity must fail closed"),
    };
    assert!(matches!(error, IrohError::State(_)), "{error:?}");
    drop(store);

    let store = open_store(&state);
    let worker = mock_worker(60);
    let node = IrohNode::start_with_state(
        secret(60),
        offline_server_config(),
        worker.clone(),
        worker,
        Arc::clone(&store),
    )
    .await
    .expect("restart node");
    let client = IrohClient::bind(secret(64), offline_client_config(), vec![node.addr()])
        .await
        .expect("rebind client");
    let view = client.directory_view().await.expect("view after restart");
    assert!(
        view.revocations
            .iter()
            .any(|signed| signed.revocation.node_id == node_id_of(61))
    );
    drop(client);
    node.shutdown().await.expect("shutdown");
    drop(store);
}

#[tokio::test]
async fn mesh_state_survives_restart_and_invite_rotation() {
    let temp = TempDir::new();
    let state = temp.state();
    let now = unix_ms_now().expect("clock");
    let authority_seed = 80;
    let mesh_id = mesh_id_of(authority_seed);
    let invite_a = signed_invite(authority_seed, node_id_of(81), now, 24 * 60 * 60 * 1_000, 1);
    let store = open_store(&state);
    let worker = mock_worker(81);
    let revocation82 = signed_mesh_revocation(
        authority_seed,
        MeshRevocationSubject::Member(node_id_of(82)),
        now,
    );
    let node = IrohNode::start_mesh_with_state(
        secret(81),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
        MeshServerConfig {
            invite: invite_a.clone(),
            initial_revocations: vec![revocation82],
        },
        Arc::clone(&store),
    )
    .await
    .expect("start mesh node");
    let delegation = MeshDelegation::sign(
        &Identity::from_seed([81u8; 32]),
        invite_a.clone(),
        node_id_of(84),
    )
    .expect("sign delegation");
    let client = IrohClient::bind_mesh_with_cache_and_state(
        secret(84),
        offline_client_config(),
        vec![node.addr()],
        MeshClientConfig {
            delegation,
            initial_revocations: Vec::new(),
        },
        node.mesh_cache_handle().expect("mesh cache handle"),
        Arc::clone(&store),
    )
    .await
    .expect("bind shared mesh client");
    let revocation83 = signed_mesh_revocation(
        authority_seed,
        MeshRevocationSubject::Member(node_id_of(83)),
        now,
    );
    client
        .add_mesh_revocation(revocation83)
        .expect("shared mesh revocation");
    let before = fs::read(state.join("mesh.snapshot")).expect("mesh snapshot before");
    let _ = client.directory_view().await.expect("mesh view 1");
    let _ = client.directory_view().await.expect("mesh view 2");
    assert_eq!(
        fs::read(state.join("mesh.snapshot")).expect("mesh snapshot after"),
        before,
        "repeated mesh directory requests must not rewrite the snapshot"
    );
    drop(client);
    node.shutdown().await.expect("shutdown");

    // A different mesh id cannot reuse the snapshot.
    let invite_other = signed_invite(85, node_id_of(81), now, 24 * 60 * 60 * 1_000, 2);
    let other_worker = mock_worker(81);
    let error = match IrohNode::start_mesh_with_state(
        secret(81),
        offline_server_config(),
        other_worker.clone(),
        other_worker,
        MeshServerConfig {
            invite: invite_other,
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    {
        Err(error) => error,
        Ok(_) => panic!("different mesh must fail closed"),
    };
    assert!(matches!(error, IrohError::State(_)), "{error:?}");
    drop(store);

    // Same node id with a renewed invite nonce rotates while preserving floors.
    let store = open_store(&state);
    let invite_b = signed_invite(authority_seed, node_id_of(81), now, 24 * 60 * 60 * 1_000, 2);
    let worker = mock_worker(81);
    let node = IrohNode::start_mesh_with_state(
        secret(81),
        offline_server_config(),
        worker.clone(),
        worker.clone(),
        MeshServerConfig {
            invite: invite_b,
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("restart mesh node with renewed invite");
    node.shutdown().await.expect("shutdown");
    drop(store);

    let store = open_store(&state);
    let cache =
        MeshDirectoryCache::load(Arc::clone(&store), mesh_id, now).expect("load mesh cache");
    assert_eq!(cache.pinned_self(), Some((node_id_of(81), nonce(2))));
    assert!(cache.is_revoked(node_id_of(82), nonce(9)));
    assert!(cache.is_revoked(node_id_of(83), nonce(9)));
    drop(cache);

    // The persisted snapshot is pinned to node 81 and rejects another identity.
    let other_invite = signed_invite(authority_seed, node_id_of(86), now, 24 * 60 * 60 * 1_000, 5);
    let other_worker = mock_worker(86);
    let error = match IrohNode::start_mesh_with_state(
        secret(86),
        offline_server_config(),
        other_worker.clone(),
        other_worker,
        MeshServerConfig {
            invite: other_invite,
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    {
        Err(error) => error,
        Ok(_) => panic!("pinned mesh state must reject another node identity"),
    };
    assert!(matches!(error, IrohError::State(_)), "{error:?}");
    drop(store);
}

#[tokio::test]
async fn client_mesh_state_rotates_invite() {
    let temp = TempDir::new();
    let state = temp.state();
    let now = unix_ms_now().expect("clock");
    let authority_seed = 90;
    let invitee_seed = 91;
    let delegate_seed = 92;
    let ttl = 24 * 60 * 60 * 1_000;
    let invite_a = signed_invite(authority_seed, node_id_of(invitee_seed), now, ttl, 1);
    let delegation_a = MeshDelegation::sign(
        &Identity::from_seed([invitee_seed; 32]),
        invite_a,
        node_id_of(delegate_seed),
    )
    .expect("delegation a");
    let store = open_store(&state);
    let client = IrohClient::bind_mesh_with_state(
        secret(delegate_seed),
        offline_client_config(),
        Vec::new(),
        MeshClientConfig {
            delegation: delegation_a,
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("bind mesh client state");
    drop(client);
    drop(store);

    let store = open_store(&state);
    let invite_b = signed_invite(authority_seed, node_id_of(invitee_seed), now, ttl, 2);
    let delegation_b = MeshDelegation::sign(
        &Identity::from_seed([invitee_seed; 32]),
        invite_b,
        node_id_of(delegate_seed),
    )
    .expect("delegation b");
    let revocation93 = signed_mesh_revocation(
        authority_seed,
        MeshRevocationSubject::Member(node_id_of(93)),
        now,
    );
    let client = IrohClient::bind_mesh_with_state(
        secret(delegate_seed),
        offline_client_config(),
        Vec::new(),
        MeshClientConfig {
            delegation: delegation_b,
            initial_revocations: vec![revocation93],
        },
        Arc::clone(&store),
    )
    .await
    .expect("bind mesh client rotated state");
    drop(client);
    drop(store);

    let store = open_store(&state);
    let cache = MeshDirectoryCache::load(store, mesh_id_of(authority_seed), now)
        .expect("load rotated mesh cache");
    assert_eq!(
        cache.pinned_self(),
        Some((node_id_of(invitee_seed), nonce(2)))
    );
    assert!(cache.is_revoked(node_id_of(93), nonce(9)));
}

fn mesh_snapshot_state(
    mesh_id: MeshId,
    members: Vec<MeshMember>,
    revocations: Vec<SignedMeshRevocation>,
    tombstones: Vec<MeshRevocationSubject>,
    pinned: Option<(NodeId, [u8; 16])>,
) -> MeshDirectoryCacheState {
    MeshDirectoryCacheState {
        schema: MESH_CACHE_SCHEMA_V1,
        mesh_id,
        members,
        revocations,
        tombstones,
        pinned_node: pinned.map(|(node, _)| node),
        pinned_invite: pinned.map(|(_, invite)| invite),
    }
}

#[tokio::test]
async fn directory_bind_conflicts_and_mismatches_return_state() {
    // Two binds claiming the same directory snapshot in one store.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let first = IrohClient::bind_with_state(
        secret(100),
        offline_client_config(),
        Vec::new(),
        Arc::clone(&store),
    )
    .await
    .expect("first bind");
    let _error = expect_state_err(
        IrohClient::bind_with_state(
            secret(101),
            offline_client_config(),
            Vec::new(),
            Arc::clone(&store),
        )
        .await,
        "second bind must hit the claim",
    );
    first.close().await;
    drop(first);
    drop(store);

    // A shared handle already attached to one store rejects another store.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let worker = mock_worker(102);
    let node = IrohNode::start_with_state(
        secret(102),
        offline_server_config(),
        worker.clone(),
        worker,
        Arc::clone(&store),
    )
    .await
    .expect("start node");
    let other_temp = TempDir::new();
    let other_store = open_store(&other_temp.state());
    let _error = expect_state_err(
        IrohClient::bind_with_cache_and_state(
            secret(103),
            offline_client_config(),
            Vec::new(),
            node.directory_cache_handle(),
            other_store,
        )
        .await,
        "different store must fail",
    );
    node.shutdown().await.expect("shutdown");

    // An unattached in-memory cache refuses to overwrite an existing snapshot.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let worker = mock_worker(104);
    let node = IrohNode::start_with_state(
        secret(104),
        offline_server_config(),
        worker.clone(),
        worker,
        Arc::clone(&store),
    )
    .await
    .expect("start pinned node");
    node.shutdown().await.expect("shutdown");
    drop(store);
    let store = open_store(&state);
    let memory_worker = mock_worker(105);
    let memory_node = IrohNode::start(
        secret(105),
        offline_server_config(),
        memory_worker.clone(),
        memory_worker,
    )
    .await
    .expect("in-memory node");
    let _error = expect_state_err(
        IrohClient::bind_with_cache_and_state(
            secret(106),
            offline_client_config(),
            Vec::new(),
            memory_node.directory_cache_handle(),
            store,
        )
        .await,
        "existing snapshot mismatch must fail",
    );
    memory_node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn mesh_bind_conflicts_and_mismatches_return_state() {
    let now = unix_ms_now().expect("clock");
    let ttl = 24 * 60 * 60 * 1_000;

    // Standalone mesh client state pinned to another invitee rejects re-pinning.
    let temp = TempDir::new();
    let state = temp.state();
    let authority = 110;
    let invite_a = signed_invite(authority, node_id_of(111), now, ttl, 1);
    let delegation_a =
        MeshDelegation::sign(&Identity::from_seed([111u8; 32]), invite_a, node_id_of(112))
            .expect("delegation a");
    let store = open_store(&state);
    let client = IrohClient::bind_mesh_with_state(
        secret(112),
        offline_client_config(),
        Vec::new(),
        MeshClientConfig {
            delegation: delegation_a,
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("bind mesh state");
    client.close().await;
    drop(client);
    drop(store);

    let store = open_store(&state);
    let invite_b = signed_invite(authority, node_id_of(113), now, ttl, 2);
    let delegation_b =
        MeshDelegation::sign(&Identity::from_seed([113u8; 32]), invite_b, node_id_of(112))
            .expect("delegation b");
    let _error = expect_state_err(
        IrohClient::bind_mesh_with_state(
            secret(112),
            offline_client_config(),
            Vec::new(),
            MeshClientConfig {
                delegation: delegation_b,
                initial_revocations: Vec::new(),
            },
            Arc::clone(&store),
        )
        .await,
        "pinned identity mismatch must fail",
    );
    drop(store);

    // A shared mesh cache attached to one store rejects another store.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let invite = signed_invite(120, node_id_of(121), now, ttl, 1);
    let worker = mock_worker(121);
    let node = IrohNode::start_mesh_with_state(
        secret(121),
        offline_server_config(),
        worker.clone(),
        worker,
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("mesh node");
    let delegation =
        MeshDelegation::sign(&Identity::from_seed([121u8; 32]), invite, node_id_of(122))
            .expect("delegation");
    let other_temp = TempDir::new();
    let other_store = open_store(&other_temp.state());
    let _error = expect_state_err(
        IrohClient::bind_mesh_with_cache_and_state(
            secret(122),
            offline_client_config(),
            Vec::new(),
            MeshClientConfig {
                delegation,
                initial_revocations: Vec::new(),
            },
            node.mesh_cache_handle().expect("mesh handle"),
            other_store,
        )
        .await,
        "different mesh store must fail",
    );
    node.shutdown().await.expect("shutdown");

    // An unattached shared mesh cache rejects an existing snapshot for another mesh.
    let memory_worker = mock_worker(123);
    let invite = signed_invite(124, node_id_of(123), now, ttl, 1);
    let memory_node = IrohNode::start_mesh(
        secret(123),
        offline_server_config(),
        memory_worker.clone(),
        memory_worker,
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("in-memory mesh node");
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let foreign_state =
        mesh_snapshot_state(mesh_id_of(125), Vec::new(), Vec::new(), Vec::new(), None);
    let bytes = codec::encode(&foreign_state).expect("encode foreign mesh state");
    store
        .write_snapshot("mesh.snapshot", 0, 0, &bytes)
        .expect("write foreign mesh snapshot");
    let delegation =
        MeshDelegation::sign(&Identity::from_seed([123u8; 32]), invite, node_id_of(126))
            .expect("delegation");
    let _error = expect_state_err(
        IrohClient::bind_mesh_with_cache_and_state(
            secret(126),
            offline_client_config(),
            Vec::new(),
            MeshClientConfig {
                delegation,
                initial_revocations: Vec::new(),
            },
            memory_node.mesh_cache_handle().expect("mesh handle"),
            store,
        )
        .await,
        "foreign mesh snapshot must fail",
    );
    memory_node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn directory_merge_persistence_failure_is_sanitized_remote_error() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let now = unix_ms_now().expect("clock");
    let worker = mock_worker(130);
    let node = IrohNode::start_with_state(
        secret(130),
        offline_server_config(),
        worker.clone(),
        worker,
        Arc::clone(&store),
    )
    .await
    .expect("node");
    let client = IrohClient::bind(secret(131), offline_client_config(), vec![node.addr()])
        .await
        .expect("client");
    client
        .add_revocation(signed_revocation(132, now))
        .expect("client revocation");
    sabotage_snapshot(&state, "directory.snapshot");
    let error = client
        .directory_view()
        .await
        .expect_err("merge persistence failure");
    assert_sanitized_remote(error, "directory state persistence failed", &state);
    client.close().await;
    drop(client);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn directory_own_manifest_persistence_failure_is_sanitized_remote_error() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let source = Arc::new(ChangingSource {
        identity: Identity::from_seed([133u8; 32]),
        calls: AtomicUsize::new(0),
    });
    let node = IrohNode::start_with_state(
        secret(133),
        offline_server_config(),
        mock_worker(133),
        source,
        Arc::clone(&store),
    )
    .await
    .expect("node");
    let client = IrohClient::bind(secret(134), offline_client_config(), vec![node.addr()])
        .await
        .expect("client");
    sabotage_snapshot(&state, "directory.snapshot");
    let error = client
        .directory_view()
        .await
        .expect_err("own manifest persistence failure");
    assert_sanitized_remote(error, "directory state persistence failed", &state);
    client.close().await;
    drop(client);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn mesh_own_member_persistence_failure_is_sanitized_remote_error() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let now = unix_ms_now().expect("clock");
    let ttl = 24 * 60 * 60 * 1_000;
    let invite = signed_invite(140, node_id_of(141), now, ttl, 1);
    let source = Arc::new(ChangingSource {
        identity: Identity::from_seed([141u8; 32]),
        calls: AtomicUsize::new(0),
    });
    let node = IrohNode::start_mesh_with_state(
        secret(141),
        offline_server_config(),
        mock_worker(141),
        source,
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("mesh node");
    let delegation =
        MeshDelegation::sign(&Identity::from_seed([141u8; 32]), invite, node_id_of(142))
            .expect("delegation");
    let client = IrohClient::bind_mesh(
        secret(142),
        offline_client_config(),
        vec![node.addr()],
        MeshClientConfig {
            delegation,
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("mesh client");
    sabotage_snapshot(&state, "mesh.snapshot");
    let error = client
        .directory_view()
        .await
        .expect_err("own member persistence failure");
    assert_sanitized_remote(error, "mesh state persistence failed", &state);
    client.close().await;
    drop(client);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn mesh_merge_persistence_failure_is_sanitized_remote_error() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let now = unix_ms_now().expect("clock");
    let ttl = 24 * 60 * 60 * 1_000;
    let invite = signed_invite(150, node_id_of(151), now, ttl, 1);
    let worker = mock_worker(151);
    let node = IrohNode::start_mesh_with_state(
        secret(151),
        offline_server_config(),
        worker.clone(),
        worker,
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations: Vec::new(),
        },
        Arc::clone(&store),
    )
    .await
    .expect("mesh node");
    let delegation =
        MeshDelegation::sign(&Identity::from_seed([151u8; 32]), invite, node_id_of(152))
            .expect("delegation");
    let client = IrohClient::bind_mesh(
        secret(152),
        offline_client_config(),
        vec![node.addr()],
        MeshClientConfig {
            delegation,
            initial_revocations: Vec::new(),
        },
    )
    .await
    .expect("mesh client");
    client
        .add_mesh_revocation(signed_mesh_revocation(
            150,
            MeshRevocationSubject::Member(node_id_of(153)),
            now,
        ))
        .expect("client mesh revocation");
    sabotage_snapshot(&state, "mesh.snapshot");
    let error = client
        .directory_view()
        .await
        .expect_err("mesh merge persistence failure");
    assert_sanitized_remote(error, "mesh state persistence failed", &state);
    client.close().await;
    drop(client);
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn mesh_state_semantic_errors_and_rotation_cap_map_to_state() {
    let now = unix_ms_now().expect("clock");
    let ttl = 24 * 60 * 60 * 1_000;

    // A checksum-valid snapshot with a future-dated member is a state error.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let authority = 160;
    let mesh_id = mesh_id_of(authority);
    let invitee = Identity::from_seed([161u8; 32]);
    let future = now + MAX_MESH_CLOCK_SKEW_MS + 60_000;
    let future_member = MeshMember {
        invite: signed_invite(authority, invitee.node_id(), future, ttl, 3),
        manifest: signed_manifest_for(&invitee, now, 9),
    };
    let snapshot = mesh_snapshot_state(mesh_id, vec![future_member], Vec::new(), Vec::new(), None);
    let bytes = codec::encode(&snapshot).expect("encode future mesh state");
    store
        .write_snapshot("mesh.snapshot", 0, 0, &bytes)
        .expect("write future mesh snapshot");
    let worker = mock_worker(161);
    let _error = expect_state_err(
        IrohNode::start_mesh_with_state(
            secret(161),
            offline_server_config(),
            worker.clone(),
            worker,
            MeshServerConfig {
                invite: signed_invite(authority, invitee.node_id(), now, ttl, 4),
                initial_revocations: Vec::new(),
            },
            Arc::clone(&store),
        )
        .await,
        "future-dated mesh state must fail",
    );
    drop(store);

    // Renewing an invite when the old invite revocation would push remote
    // revocations over the cap is a state error.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let authority = 170;
    let mesh_id = mesh_id_of(authority);
    let pinned = Identity::from_seed([171u8; 32]);
    let old_nonce = nonce(5);
    let mut revocations: Vec<SignedMeshRevocation> = (0..MAX_MESH_REVOCATIONS)
        .map(|index| {
            signed_mesh_revocation(
                authority,
                MeshRevocationSubject::Member(indexed_identity(1_000 + index as u32).node_id()),
                now,
            )
        })
        .collect();
    revocations.push(signed_mesh_revocation(
        authority,
        MeshRevocationSubject::Invite(old_nonce),
        now,
    ));
    let snapshot = mesh_snapshot_state(
        mesh_id,
        Vec::new(),
        revocations,
        Vec::new(),
        Some((pinned.node_id(), old_nonce)),
    );
    let bytes = codec::encode(&snapshot).expect("encode rotation cap state");
    store
        .write_snapshot("mesh.snapshot", 0, 0, &bytes)
        .expect("write rotation cap snapshot");
    let worker = mock_worker(171);
    let error = expect_state_err(
        IrohNode::start_mesh_with_state(
            secret(171),
            offline_server_config(),
            worker.clone(),
            worker,
            MeshServerConfig {
                invite: signed_invite(authority, pinned.node_id(), now, ttl, 6),
                initial_revocations: Vec::new(),
            },
            Arc::clone(&store),
        )
        .await,
        "rotation over remote cap must fail",
    );
    assert!(
        error
            .to_string()
            .contains("remote revocation cache is full"),
        "{error}"
    );
}

#[tokio::test]
async fn mesh_state_persists_invite_revocation_and_tombstone() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let now = unix_ms_now().expect("clock");
    let ttl = 24 * 60 * 60 * 1_000;
    let authority = 180;
    let mesh_id = mesh_id_of(authority);
    let invitee = node_id_of(181);
    let invite = signed_invite(authority, invitee, now, ttl, 1);
    let mut initial_revocations = Vec::with_capacity(MAX_MESH_REVOCATIONS);
    initial_revocations.push(signed_mesh_revocation(
        authority,
        MeshRevocationSubject::Invite(nonce(98)),
        now,
    ));
    for index in 0..MAX_MESH_REVOCATIONS - 1 {
        initial_revocations.push(signed_mesh_revocation(
            authority,
            MeshRevocationSubject::Member(indexed_identity(2_000 + index as u32).node_id()),
            now,
        ));
    }
    let worker = mock_worker(181);
    let node = IrohNode::start_mesh_with_state(
        secret(181),
        offline_server_config(),
        worker.clone(),
        worker,
        MeshServerConfig {
            invite: invite.clone(),
            initial_revocations,
        },
        Arc::clone(&store),
    )
    .await
    .expect("mesh node");
    let delegation =
        MeshDelegation::sign(&Identity::from_seed([181u8; 32]), invite, node_id_of(182))
            .expect("delegation");
    let client = IrohClient::bind_mesh_with_cache_and_state(
        secret(182),
        offline_client_config(),
        vec![node.addr()],
        MeshClientConfig {
            delegation,
            initial_revocations: Vec::new(),
        },
        node.mesh_cache_handle().expect("mesh handle"),
        Arc::clone(&store),
    )
    .await
    .expect("shared mesh client");
    let error = client
        .add_mesh_revocation(signed_mesh_revocation(
            authority,
            MeshRevocationSubject::Invite(nonce(99)),
            now,
        ))
        .expect_err("full cache reports capacity but records a tombstone");
    assert!(matches!(error, IrohError::Mesh(_)), "{error:?}");
    assert!(error.to_string().contains("full"), "{error}");
    client.close().await;
    drop(client);
    node.shutdown().await.expect("shutdown");
    drop(store);

    let store = open_store(&state);
    let cache = MeshDirectoryCache::load(store, mesh_id, now).expect("reload mesh cache");
    assert_eq!(cache.pinned_self(), Some((invitee, nonce(1))));
    assert_eq!(cache.revocation_count(), MAX_MESH_REVOCATIONS);
    assert_eq!(cache.tombstone_count(), 1);
    assert!(cache.is_revoked(indexed_identity(999).node_id(), nonce(98)));
    assert!(cache.is_revoked(indexed_identity(999).node_id(), nonce(99)));
    assert!(cache.is_revoked(indexed_identity(2_000).node_id(), nonce(250)));
}
