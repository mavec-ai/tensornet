//! Endpoint configuration and binding helpers.

use std::net::SocketAddr;
use std::time::Duration;

use iroh::endpoint::{QuicTransportConfig, VarInt, presets};
use iroh::{Endpoint, RelayMode, SecretKey};

use crate::abuse::AbuseConfig;
use crate::pool::ConnectionPoolConfig;
use crate::{
    ALPN_DIRECTORY, ALPN_DIRECTORY_MESH, ALPN_DIRECTORY_MESH_MUX, ALPN_DIRECTORY_MUX,
    ALPN_DIRECTORY_V2, ALPN_INFERENCE, ALPN_INFERENCE_MESH, ALPN_INFERENCE_MESH_MUX,
    ALPN_INFERENCE_MUX, ALPN_INFERENCE_STREAM, ALPN_INFERENCE_STREAM_MESH,
    ALPN_INFERENCE_STREAM_MESH_MUX, ALPN_INFERENCE_STREAM_MUX, ALPN_SHARD_MUX, IrohError,
};

pub(crate) const PUBLIC_ALPNS: &[&[u8]] = &[
    ALPN_INFERENCE_MUX,
    ALPN_INFERENCE_STREAM_MUX,
    ALPN_DIRECTORY_MUX,
    ALPN_SHARD_MUX,
    ALPN_INFERENCE,
    ALPN_INFERENCE_STREAM,
    ALPN_DIRECTORY,
    ALPN_DIRECTORY_V2,
];
pub(crate) const MESH_ALPNS: &[&[u8]] = &[
    ALPN_DIRECTORY_MESH_MUX,
    ALPN_INFERENCE_MESH_MUX,
    ALPN_INFERENCE_STREAM_MESH_MUX,
    ALPN_DIRECTORY_MESH,
    ALPN_INFERENCE_MESH,
    ALPN_INFERENCE_STREAM_MESH,
];

/// Default timeout for a single QUIC connect attempt.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Default timeout for one directory/manifest RPC.
pub const DEFAULT_MANIFEST_TIMEOUT: Duration = Duration::from_secs(15);
/// Default timeout for one inference RPC.
pub const DEFAULT_INFER_TIMEOUT: Duration = Duration::from_secs(150);
/// Default timeout for reading a request/writing a response frame.
pub const DEFAULT_IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Default grace period to wait for the peer to close after a response.
pub const DEFAULT_CLOSE_GRACE: Duration = Duration::from_secs(2);
/// Default timeout waiting for the endpoint to come online via relays.
pub const DEFAULT_ONLINE_TIMEOUT: Duration = Duration::from_secs(15);
/// After the first bootstrap answers, how long Directory waits for stragglers
/// (WAN-safe window that still includes a local fast self-bootstrap reply).
pub const DEFAULT_STRAGGLER_GRACE: Duration = Duration::from_millis(1_500);
/// Overall upper bound for one `Directory::manifests` query across peers.
pub const DEFAULT_DIRECTORY_TIMEOUT: Duration = Duration::from_secs(6);
/// Default global cap on concurrent in-flight inference requests.
pub const DEFAULT_MAX_IN_FLIGHT: usize = 8;
/// Default maximum concurrent bidirectional streams accepted on one mux connection.
pub const DEFAULT_MAX_CONCURRENT_STREAMS: usize = 16;
/// Default idle duration after which a mux connection with no active streams is closed.
pub const DEFAULT_CONNECTION_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Default per-peer cap on concurrent in-flight inference requests.
pub const DEFAULT_MAX_IN_FLIGHT_PER_PEER: usize = 2;

/// Shared endpoint configuration for servers and clients.
#[derive(Clone, Debug)]
pub struct EndpointOptions {
    /// Relay configuration. `RelayMode::Disabled` selects direct-only mode.
    pub relay_mode: RelayMode,
    /// Optional UDP bind address (default: OS-chosen ephemeral port on all interfaces).
    pub bind_addr: Option<SocketAddr>,
    /// Use iroh's N0 preset (default relays + DNS/Pkarr address lookup) instead
    /// of the minimal preset with no discovery.
    pub use_n0_discovery: bool,
    /// Maximum time to wait for `endpoint.online()` when relays are enabled.
    pub online_timeout: Duration,
}

impl Default for EndpointOptions {
    fn default() -> Self {
        Self {
            relay_mode: RelayMode::Default,
            bind_addr: None,
            use_n0_discovery: true,
            online_timeout: DEFAULT_ONLINE_TIMEOUT,
        }
    }
}

impl EndpointOptions {
    /// Offline direct/LAN mode: no relays, no DNS/Pkarr discovery, no online wait.
    /// Peers must be configured with explicit [`iroh::EndpointAddr`]s/tickets.
    #[must_use]
    pub fn offline_direct() -> Self {
        Self {
            relay_mode: RelayMode::Disabled,
            bind_addr: None,
            use_n0_discovery: false,
            online_timeout: DEFAULT_ONLINE_TIMEOUT,
        }
    }

    fn validate(&self) -> Result<(), IrohError> {
        if self.online_timeout.is_zero() {
            return Err(IrohError::Config(
                "online_timeout must be positive".to_owned(),
            ));
        }
        Ok(())
    }

    fn requires_online(&self) -> bool {
        !matches!(self.relay_mode, RelayMode::Disabled)
    }
}

/// Server-side configuration for [`crate::IrohNode`].
#[derive(Clone, Debug)]
pub struct IrohServerConfig {
    pub endpoint: EndpointOptions,
    /// Timeout for accepting a stream and reading/writing protocol frames.
    pub io_timeout: Duration,
    /// Timeout for one `NodeService::infer` call.
    pub request_timeout: Duration,
    /// Grace period waiting for the peer to close after a response is sent.
    pub close_grace: Duration,
    /// Maximum concurrent in-flight inference requests across all peers.
    pub max_in_flight_requests: usize,
    /// Maximum concurrent in-flight inference requests per remote peer.
    pub max_in_flight_per_peer: usize,
    /// Abuse controls: connection caps, per-IP/per-key token buckets, directory
    /// and mesh-auth concurrency caps, and the inference abort budget.
    pub abuse: AbuseConfig,
    /// Maximum concurrent bidirectional streams accepted on one multiplexed
    /// connection (`1..=1024`); also advertised as the server QUIC bidi stream
    /// limit for the connection.
    pub max_concurrent_streams: usize,
    /// Idle duration after which a multiplexed connection with no active stream
    /// tasks is closed by the server.
    pub connection_idle_timeout: Duration,
}

impl Default for IrohServerConfig {
    fn default() -> Self {
        Self {
            endpoint: EndpointOptions::default(),
            io_timeout: DEFAULT_IO_TIMEOUT,
            request_timeout: DEFAULT_INFER_TIMEOUT,
            close_grace: DEFAULT_CLOSE_GRACE,
            max_in_flight_requests: DEFAULT_MAX_IN_FLIGHT,
            max_in_flight_per_peer: DEFAULT_MAX_IN_FLIGHT_PER_PEER,
            abuse: AbuseConfig::default(),
            max_concurrent_streams: DEFAULT_MAX_CONCURRENT_STREAMS,
            connection_idle_timeout: DEFAULT_CONNECTION_IDLE_TIMEOUT,
        }
    }
}

impl IrohServerConfig {
    pub(crate) fn validate(&self) -> Result<(), IrohError> {
        self.endpoint.validate()?;
        if self.io_timeout.is_zero() || self.request_timeout.is_zero() || self.close_grace.is_zero()
        {
            return Err(IrohError::Config(
                "io_timeout, request_timeout, and close_grace must be positive".to_owned(),
            ));
        }
        if self.max_in_flight_requests == 0 || self.max_in_flight_per_peer == 0 {
            return Err(IrohError::Config(
                "max_in_flight_requests and max_in_flight_per_peer must be at least 1".to_owned(),
            ));
        }
        if self.max_concurrent_streams == 0 || self.max_concurrent_streams > 1024 {
            return Err(IrohError::Config(
                "max_concurrent_streams must be 1..=1024".to_owned(),
            ));
        }
        if self.connection_idle_timeout.is_zero() {
            return Err(IrohError::Config(
                "connection_idle_timeout must be positive".to_owned(),
            ));
        }
        self.abuse.validate()?;
        Ok(())
    }
}

/// Client-side configuration for [`crate::IrohClient`].
#[derive(Clone, Debug)]
pub struct IrohClientConfig {
    pub endpoint: EndpointOptions,
    /// Timeout for establishing a QUIC connection to a peer.
    pub connect_timeout: Duration,
    /// Timeout for one directory/manifest RPC (after connecting).
    pub manifest_timeout: Duration,
    /// Timeout for one inference RPC (after connecting).
    pub infer_timeout: Duration,
    /// Once at least one bootstrap has answered, wait at most this long for
    /// remaining directory peers before returning the merged results.
    pub straggler_grace: Duration,
    /// Overall upper bound for one directory query across all peers.
    pub directory_timeout: Duration,
    /// Bounded multiplexed connection pool configuration.
    pub pool: ConnectionPoolConfig,
}

impl Default for IrohClientConfig {
    fn default() -> Self {
        Self {
            endpoint: EndpointOptions::default(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            manifest_timeout: DEFAULT_MANIFEST_TIMEOUT,
            infer_timeout: DEFAULT_INFER_TIMEOUT,
            straggler_grace: DEFAULT_STRAGGLER_GRACE,
            directory_timeout: DEFAULT_DIRECTORY_TIMEOUT,
            pool: ConnectionPoolConfig::default(),
        }
    }
}

impl IrohClientConfig {
    pub(crate) fn validate(&self) -> Result<(), IrohError> {
        self.endpoint.validate()?;
        if self.connect_timeout.is_zero()
            || self.manifest_timeout.is_zero()
            || self.infer_timeout.is_zero()
            || self.straggler_grace.is_zero()
            || self.directory_timeout.is_zero()
        {
            return Err(IrohError::Config(
                "connect_timeout, manifest_timeout, infer_timeout, straggler_grace, and directory_timeout must be positive"
                    .to_owned(),
            ));
        }
        self.pool.validate()?;
        Ok(())
    }
}

pub(crate) fn server_transport_config(
    max_concurrent_streams: usize,
) -> Result<QuicTransportConfig, IrohError> {
    let streams = u32::try_from(max_concurrent_streams)
        .map_err(|_| IrohError::Config("max_concurrent_streams must be 1..=1024".to_owned()))?;
    if streams == 0 || streams > 1024 {
        return Err(IrohError::Config(
            "max_concurrent_streams must be 1..=1024".to_owned(),
        ));
    }
    Ok(QuicTransportConfig::builder()
        .max_concurrent_bidi_streams(VarInt::from_u32(streams))
        .max_concurrent_uni_streams(VarInt::from_u32(0))
        .build())
}

pub(crate) async fn bind_endpoint(
    secret_key: SecretKey,
    options: &EndpointOptions,
) -> Result<Endpoint, IrohError> {
    bind_endpoint_with_alpns(secret_key, options, PUBLIC_ALPNS).await
}

pub(crate) async fn bind_endpoint_with_alpns(
    secret_key: SecretKey,
    options: &EndpointOptions,
    alpns: &[&[u8]],
) -> Result<Endpoint, IrohError> {
    bind_endpoint_with_alpns_and_transport(secret_key, options, alpns, None).await
}

pub(crate) async fn bind_endpoint_with_alpns_and_transport(
    secret_key: SecretKey,
    options: &EndpointOptions,
    alpns: &[&[u8]],
    transport_config: Option<QuicTransportConfig>,
) -> Result<Endpoint, IrohError> {
    options.validate()?;
    let builder = if options.use_n0_discovery {
        Endpoint::builder(presets::N0)
    } else {
        Endpoint::builder(presets::Minimal)
    };
    let mut builder = builder
        .secret_key(secret_key)
        .alpns(alpns.iter().map(|alpn| alpn.to_vec()).collect())
        .relay_mode(options.relay_mode.clone());
    if let Some(transport_config) = transport_config {
        builder = builder.transport_config(transport_config);
    }
    if let Some(bind_addr) = options.bind_addr {
        builder = builder
            .clear_ip_transports()
            .bind_addr(bind_addr)
            .map_err(|err| IrohError::Bind(err.to_string()))?;
    }
    let endpoint = builder
        .bind()
        .await
        .map_err(|err| IrohError::Bind(err.to_string()))?;
    if options.requires_online()
        && tokio::time::timeout(options.online_timeout, endpoint.online())
            .await
            .is_err()
    {
        endpoint.close().await;
        return Err(IrohError::Timeout(format!(
            "endpoint did not come online within {:?}; check relay/network access or use offline direct mode",
            options.online_timeout
        )));
    }
    Ok(endpoint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_crypto::Identity;

    #[test]
    fn offline_options_and_validation() {
        let offline = EndpointOptions::offline_direct();
        assert!(matches!(offline.relay_mode, RelayMode::Disabled));
        assert!(!offline.use_n0_discovery);
        assert!(!offline.requires_online());

        let defaults = IrohServerConfig::default();
        defaults.validate().expect("server defaults valid");
        IrohClientConfig::default()
            .validate()
            .expect("client defaults valid");

        let bad_server = IrohServerConfig {
            io_timeout: Duration::ZERO,
            ..Default::default()
        };
        assert!(matches!(bad_server.validate(), Err(IrohError::Config(_))));
        let bad_limits = IrohServerConfig {
            max_in_flight_per_peer: 0,
            ..Default::default()
        };
        assert!(matches!(bad_limits.validate(), Err(IrohError::Config(_))));
        let mut bad_abuse = IrohServerConfig::default();
        bad_abuse.abuse.max_connections = 0;
        assert!(matches!(bad_abuse.validate(), Err(IrohError::Config(_))));
        let mut bad_rate = IrohServerConfig::default();
        bad_rate.abuse.inference_rate.key.burst = 0;
        assert!(matches!(bad_rate.validate(), Err(IrohError::Config(_))));
        let mut bad_per_ip = IrohServerConfig::default();
        bad_per_ip.abuse.max_in_flight_per_ip = 0;
        assert!(matches!(bad_per_ip.validate(), Err(IrohError::Config(_))));
        let bad_client = IrohClientConfig {
            infer_timeout: Duration::ZERO,
            ..Default::default()
        };
        assert!(matches!(bad_client.validate(), Err(IrohError::Config(_))));
        let mut bad_pool_idle = IrohClientConfig::default();
        bad_pool_idle.pool.idle_timeout = Duration::ZERO;
        match bad_pool_idle.validate() {
            Err(IrohError::Config(message)) => {
                assert_eq!(message, "pool.idle_timeout must be positive");
            }
            other => panic!("expected pool idle config error, got {other:?}"),
        }
        let mut bad_pool_max = IrohClientConfig::default();
        bad_pool_max.pool.max_connections = 0;
        match bad_pool_max.validate() {
            Err(IrohError::Config(message)) => {
                assert_eq!(message, "pool.max_connections must be at least 1");
            }
            other => panic!("expected pool max config error, got {other:?}"),
        }
        assert_eq!(
            IrohClientConfig::default().pool,
            ConnectionPoolConfig::default()
        );
        let bad_online = EndpointOptions {
            online_timeout: Duration::ZERO,
            ..Default::default()
        };
        assert!(matches!(bad_online.validate(), Err(IrohError::Config(_))));
        let bad_streams = IrohServerConfig {
            max_concurrent_streams: 0,
            ..Default::default()
        };
        assert!(matches!(bad_streams.validate(), Err(IrohError::Config(_))));
        let bad_streams_hi = IrohServerConfig {
            max_concurrent_streams: 1025,
            ..Default::default()
        };
        assert!(matches!(
            bad_streams_hi.validate(),
            Err(IrohError::Config(_))
        ));
        let bad_idle = IrohServerConfig {
            connection_idle_timeout: Duration::ZERO,
            ..Default::default()
        };
        assert!(matches!(bad_idle.validate(), Err(IrohError::Config(_))));
        let defaults = IrohServerConfig::default();
        assert_eq!(defaults.max_concurrent_streams, 16);
        assert_eq!(defaults.connection_idle_timeout, Duration::from_secs(30));
        // Behavior of the server transport caps (bidi backpressure and zero
        // remote-initiated uni streams) is exercised over real QUIC in
        // tests/multiplex.rs; here we cover builder validation only.
        assert!(server_transport_config(1).is_ok());
        assert!(server_transport_config(16).is_ok());
        assert!(server_transport_config(0).is_err());
        assert!(server_transport_config(1025).is_err());
    }

    #[tokio::test]
    async fn offline_loopback_endpoints_connect() {
        let opts = EndpointOptions {
            relay_mode: RelayMode::Disabled,
            bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
            use_n0_discovery: false,
            online_timeout: Duration::from_secs(15),
        };
        let ep1 = bind_endpoint(SecretKey::from_bytes(&[1u8; 32]), &opts)
            .await
            .expect("bind ep1");
        let ep2 = bind_endpoint(SecretKey::from_bytes(&[2u8; 32]), &opts)
            .await
            .expect("bind ep2");
        let addr = ep1.addr();
        let accept = tokio::spawn(async move {
            let incoming = ep1.accept().await.expect("incoming");
            incoming.await.expect("conn")
        });
        let connection = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            ep2.connect(addr, ALPN_INFERENCE),
        )
        .await
        .expect("connect timeout")
        .expect("connect");
        let accepted = accept.await.expect("accept task");
        assert_eq!(accepted.remote_id(), ep2.id());
        connection.close(0u32.into(), b"done");
        ep2.close().await;
    }

    #[tokio::test]
    async fn offline_bind_matches_key_and_has_direct_address() {
        let seed = [7u8; 32];
        let secret = SecretKey::from_bytes(&seed);
        let expected_public = secret.public();
        let loopback = EndpointOptions {
            bind_addr: Some("127.0.0.1:0".parse().expect("loopback bind addr")),
            ..EndpointOptions::offline_direct()
        };
        let endpoint = bind_endpoint(secret, &loopback)
            .await
            .expect("bind offline endpoint");
        assert_eq!(endpoint.id(), expected_public);
        // Ed25519 key derivation must match TensorNet's Identity/NodeId bytes.
        let identity = Identity::from_seed(seed);
        assert_eq!(endpoint.id().as_bytes(), identity.node_id().as_bytes());
        assert!(
            !endpoint.addr().addrs.is_empty(),
            "bound endpoint should advertise a direct address"
        );
        endpoint.close().await;
    }
}
