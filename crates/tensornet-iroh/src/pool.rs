//! Bounded client connection pool for multiplexed iroh RPCs.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use iroh::endpoint::Connection;
use iroh::{Endpoint, EndpointAddr};
use serde::Serialize;
use tensornet_core::NodeId;

use crate::IrohError;

/// Default idle duration after which an unleased pooled connection is replaced
/// on the next acquire.
pub const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
/// Default maximum number of pooled connections (one per `(node, ALPN)` key).
pub const DEFAULT_POOL_MAX_CONNECTIONS: usize = 64;

/// Client connection-pool configuration (`IrohClientConfig::pool`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectionPoolConfig {
    /// Idle duration after which an unleased connection is replaced lazily on
    /// the next acquire.
    pub idle_timeout: Duration,
    /// Maximum entries in the pool. Active leased entries cannot be evicted;
    /// acquiring a new key with a full active pool fails closed.
    pub max_connections: usize,
}

impl Default for ConnectionPoolConfig {
    fn default() -> Self {
        Self {
            idle_timeout: DEFAULT_POOL_IDLE_TIMEOUT,
            max_connections: DEFAULT_POOL_MAX_CONNECTIONS,
        }
    }
}

impl ConnectionPoolConfig {
    pub(crate) fn validate(&self) -> Result<(), IrohError> {
        if self.idle_timeout.is_zero() {
            return Err(IrohError::Config(
                "pool.idle_timeout must be positive".to_owned(),
            ));
        }
        if self.max_connections == 0 {
            return Err(IrohError::Config(
                "pool.max_connections must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Point-in-time connection-pool statistics via [`crate::IrohClient::pool_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ConnectionPoolStats {
    /// Healthy connections currently stored in pool entries (gauge).
    pub connections_open: u64,
    /// New connections established by the pool.
    pub connections_opened_total: u64,
    /// Acquires that reused an existing healthy connection.
    pub connections_reused_total: u64,
    /// Existing connections replaced at acquire (idle expiry or closed).
    pub connections_replaced_total: u64,
    /// Idle pool entries evicted to make room for a new key.
    pub connections_evicted_total: u64,
    /// Acquires rejected because the pool was full of active connections.
    pub pool_full_errors_total: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PoolKey {
    node: NodeId,
    alpn: &'static [u8],
}

#[derive(Debug)]
struct EntryState {
    connection: Option<Connection>,
    generation: u64,
    leases: usize,
    last_used: Instant,
}

struct PoolEntry {
    connect_lock: tokio::sync::Mutex<()>,
    state: Mutex<EntryState>,
}

impl PoolEntry {
    fn new() -> Self {
        Self {
            connect_lock: tokio::sync::Mutex::new(()),
            state: Mutex::new(EntryState {
                connection: None,
                generation: 0,
                leases: 0,
                last_used: Instant::now(),
            }),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn closed_error() -> IrohError {
    IrohError::Io("connection pool is closed".to_owned())
}

/// Bounded pool of multiplexed QUIC connections keyed by `(NodeId, mux ALPN)`.
pub(crate) struct ConnectionPool {
    endpoint: Endpoint,
    connect_timeout: Duration,
    config: ConnectionPoolConfig,
    entries: Mutex<BTreeMap<PoolKey, Arc<PoolEntry>>>,
    closed: AtomicBool,
    connections_opened_total: AtomicU64,
    connections_reused_total: AtomicU64,
    connections_replaced_total: AtomicU64,
    connections_evicted_total: AtomicU64,
    pool_full_errors_total: AtomicU64,
}

/// RAII lease of one pooled connection; dropping releases the lease (and marks
/// a generation-matching connection's idle timestamp or clears it if closed).
pub(crate) struct PoolLease {
    entry: Arc<PoolEntry>,
    generation: u64,
    connection: Connection,
    reused: bool,
}

impl PoolLease {
    pub(crate) fn connection(&self) -> &Connection {
        &self.connection
    }

    pub(crate) fn reused(&self) -> bool {
        self.reused
    }
}

impl Drop for PoolLease {
    fn drop(&mut self) {
        let mut state = lock(&self.entry.state);
        state.leases = state.leases.saturating_sub(1);
        if state.generation == self.generation {
            state.last_used = Instant::now();
            let closed = state
                .connection
                .as_ref()
                .is_some_and(|connection| connection.close_reason().is_some());
            if closed {
                state.connection = None;
            }
        }
    }
}

impl ConnectionPool {
    pub(crate) fn new(
        endpoint: Endpoint,
        connect_timeout: Duration,
        config: ConnectionPoolConfig,
    ) -> Self {
        Self {
            endpoint,
            connect_timeout,
            config,
            entries: Mutex::new(BTreeMap::new()),
            closed: AtomicBool::new(false),
            connections_opened_total: AtomicU64::new(0),
            connections_reused_total: AtomicU64::new(0),
            connections_replaced_total: AtomicU64::new(0),
            connections_evicted_total: AtomicU64::new(0),
            pool_full_errors_total: AtomicU64::new(0),
        }
    }

    async fn connect_endpoint(
        &self,
        addr: &EndpointAddr,
        alpn: &'static [u8],
    ) -> Result<Connection, IrohError> {
        match tokio::time::timeout(
            self.connect_timeout,
            self.endpoint.connect(addr.clone(), alpn),
        )
        .await
        {
            Ok(Ok(connection)) => Ok(connection),
            Ok(Err(err)) => Err(IrohError::Connect(err.to_string())),
            Err(_) => Err(IrohError::Timeout(format!(
                "connect timed out after {:?}",
                self.connect_timeout
            ))),
        }
    }

    /// One-shot connection for legacy unpooled fallback paths.
    pub(crate) async fn connect_unpooled(
        &self,
        addr: &EndpointAddr,
        alpn: &'static [u8],
    ) -> Result<Connection, IrohError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }
        let result = self.connect_endpoint(addr, alpn).await;
        if self.closed.load(Ordering::SeqCst) {
            if let Ok(connection) = result {
                connection.close(0u32.into(), b"client close");
            }
            return Err(closed_error());
        }
        result
    }

    fn entry_for_or_insert(self: &Arc<Self>, key: PoolKey) -> Result<Arc<PoolEntry>, IrohError> {
        let mut entries = lock(&self.entries);
        if self.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }
        if let Some(entry) = entries.get(&key) {
            return Ok(Arc::clone(entry));
        }
        if entries.len() >= self.config.max_connections {
            // Purge empty entries orphaned by cancelled connects (only the map
            // holds an Arc to them and no connection/lease exists).
            let stale: Vec<PoolKey> = entries
                .iter()
                .filter_map(|(candidate_key, entry)| {
                    if Arc::strong_count(entry) != 1 {
                        return None;
                    }
                    let state = entry.state.try_lock().ok()?;
                    (state.connection.is_none() && state.leases == 0).then_some(*candidate_key)
                })
                .collect();
            for stale_key in stale {
                entries.remove(&stale_key);
            }
        }
        if entries.len() >= self.config.max_connections {
            let mut candidate: Option<(Instant, PoolKey)> = None;
            for (candidate_key, entry) in entries.iter() {
                if Arc::strong_count(entry) != 1 {
                    continue;
                }
                let Ok(state) = entry.state.try_lock() else {
                    continue;
                };
                if state.leases != 0 || state.connection.is_none() {
                    continue;
                }
                let last_used = state.last_used;
                drop(state);
                match candidate {
                    Some((best, _)) if best <= last_used => {}
                    _ => candidate = Some((last_used, *candidate_key)),
                }
            }
            let Some((_, evict_key)) = candidate else {
                self.pool_full_errors_total.fetch_add(1, Ordering::Relaxed);
                return Err(IrohError::Io(
                    "connection pool is full of active connections".to_owned(),
                ));
            };
            let evicted = entries
                .remove(&evict_key)
                .expect("eviction candidate must be mapped");
            let evicted_connection = lock(&evicted.state).connection.take();
            if let Some(connection) = evicted_connection {
                connection.close(0u32.into(), b"pool evict");
            }
            self.connections_evicted_total
                .fetch_add(1, Ordering::Relaxed);
        }
        let entry = Arc::new(PoolEntry::new());
        entries.insert(key, Arc::clone(&entry));
        Ok(entry)
    }

    /// Acquires a healthy pooled connection for `(node, alpn)`, reusing or
    /// lazily replacing the entry's connection or connecting a new one.
    pub(crate) async fn acquire(
        self: &Arc<Self>,
        node: NodeId,
        addr: &EndpointAddr,
        alpn: &'static [u8],
    ) -> Result<PoolLease, IrohError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }
        let key = PoolKey { node, alpn };
        let entry = self.entry_for_or_insert(key)?;
        let _connect_guard = entry.connect_lock.lock().await;
        if self.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }

        enum Decision {
            Reuse(Connection, u64),
            Connect(Option<Connection>),
        }
        let decision = {
            let mut state = lock(&entry.state);
            if let Some(connection) = state.connection.clone() {
                let healthy = connection.close_reason().is_none();
                let fresh_enough =
                    state.leases > 0 || state.last_used.elapsed() < self.config.idle_timeout;
                if healthy && fresh_enough {
                    state.leases += 1;
                    state.last_used = Instant::now();
                    self.connections_reused_total
                        .fetch_add(1, Ordering::Relaxed);
                    Decision::Reuse(connection, state.generation)
                } else {
                    state.connection = None;
                    Decision::Connect(Some(connection))
                }
            } else {
                Decision::Connect(None)
            }
        };

        let old_connection = match decision {
            Decision::Reuse(connection, generation) => {
                let lease_entry = Arc::clone(&entry);
                drop(_connect_guard);
                return Ok(PoolLease {
                    entry: lease_entry,
                    generation,
                    connection,
                    reused: true,
                });
            }
            Decision::Connect(old) => old,
        };
        if let Some(old) = old_connection {
            old.close(0u32.into(), b"pool replace");
            self.connections_replaced_total
                .fetch_add(1, Ordering::Relaxed);
        }
        if self.closed.load(Ordering::SeqCst) {
            return Err(closed_error());
        }

        match self.connect_endpoint(addr, alpn).await {
            Ok(connection) => {
                // Store under the entries-map lock and re-check `closed` so a
                // concurrent close_all either closes this connection or makes
                // this store observe the closed pool; never orphan a
                // connection after close_all drained the map.
                let entries = lock(&self.entries);
                let still_mapped = entries
                    .get(&key)
                    .is_some_and(|mapped| Arc::ptr_eq(mapped, &entry));
                if self.closed.load(Ordering::SeqCst) || !still_mapped {
                    drop(entries);
                    connection.close(0u32.into(), b"client close");
                    return Err(closed_error());
                }
                let generation = {
                    let mut state = lock(&entry.state);
                    let generation = state.generation.wrapping_add(1).max(1);
                    state.generation = generation;
                    state.connection = Some(connection.clone());
                    state.leases += 1;
                    state.last_used = Instant::now();
                    generation
                };
                self.connections_opened_total
                    .fetch_add(1, Ordering::Relaxed);
                let lease_entry = Arc::clone(&entry);
                drop(entries);
                drop(_connect_guard);
                Ok(PoolLease {
                    entry: lease_entry,
                    generation,
                    connection,
                    reused: false,
                })
            }
            Err(error) => {
                // Remove an empty entry that has no other Arc holder beyond the
                // map and this call, keeping pool state bounded on failures.
                let mut entries = lock(&self.entries);
                let still_mapped = entries
                    .get(&key)
                    .is_some_and(|mapped| Arc::ptr_eq(mapped, &entry));
                if still_mapped && Arc::strong_count(&entry) == 2 {
                    let state = lock(&entry.state);
                    if state.connection.is_none() && state.leases == 0 {
                        entries.remove(&key);
                    }
                }
                drop(entries);
                if self.closed.load(Ordering::SeqCst) {
                    Err(closed_error())
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Invalidates the leased connection if it is still the current generation
    /// of the entry (closes it with `"pool invalidate"`).
    pub(crate) fn invalidate(&self, lease: &PoolLease) {
        let mut state = lock(&lease.entry.state);
        if state.generation == lease.generation
            && let Some(connection) = state.connection.take()
        {
            connection.close(0u32.into(), b"pool invalidate");
        }
    }

    /// Marks the pool closed, drains all entries and closes their connections.
    pub(crate) fn close_all(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let drained: Vec<Arc<PoolEntry>> = {
            let mut entries = lock(&self.entries);
            std::mem::take(&mut *entries).into_values().collect()
        };
        for entry in drained {
            let connection = lock(&entry.state).connection.take();
            if let Some(connection) = connection {
                connection.close(0u32.into(), b"client close");
            }
        }
    }

    pub(crate) fn stats(&self) -> ConnectionPoolStats {
        let connections_open = {
            let entries = lock(&self.entries);
            entries
                .values()
                .filter(|entry| {
                    let state = lock(&entry.state);
                    state
                        .connection
                        .as_ref()
                        .is_some_and(|connection| connection.close_reason().is_none())
                })
                .count()
        };
        ConnectionPoolStats {
            connections_open: u64::try_from(connections_open).unwrap_or(u64::MAX),
            connections_opened_total: self.connections_opened_total.load(Ordering::Relaxed),
            connections_reused_total: self.connections_reused_total.load(Ordering::Relaxed),
            connections_replaced_total: self.connections_replaced_total.load(Ordering::Relaxed),
            connections_evicted_total: self.connections_evicted_total.load(Ordering::Relaxed),
            pool_full_errors_total: self.pool_full_errors_total.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt;
    use std::net::SocketAddr;

    use iroh::endpoint::{Connection, presets};
    use iroh::protocol::{AcceptError, ProtocolHandler, Router};
    use iroh::{RelayMode, SecretKey};

    const TEST_ALPN: &[u8] = b"tensornet.test.mux.v1";
    const TEST_ALPN2: &[u8] = b"tensornet.test.mux.v2";

    fn loopback() -> SocketAddr {
        "127.0.0.1:0".parse().expect("loopback")
    }

    async fn raw_endpoint(seed: u8, alpns: Vec<&'static [u8]>) -> Endpoint {
        Endpoint::builder(presets::Minimal)
            .secret_key(SecretKey::from_bytes(&[seed; 32]))
            .alpns(alpns.into_iter().map(|alpn| alpn.to_vec()).collect())
            .relay_mode(RelayMode::Disabled)
            .clear_ip_transports()
            .bind_addr(loopback())
            .expect("valid bind addr")
            .bind()
            .await
            .expect("bind raw endpoint")
    }

    struct HoldHandler;

    impl fmt::Debug for HoldHandler {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("HoldHandler")
        }
    }

    impl ProtocolHandler for HoldHandler {
        async fn accept(&self, connection: Connection) -> Result<(), AcceptError> {
            let _ = connection.closed().await;
            Ok(())
        }
    }

    async fn hold_server(seed: u8) -> (Router, EndpointAddr) {
        let endpoint = raw_endpoint(seed, vec![TEST_ALPN, TEST_ALPN2]).await;
        let addr = endpoint.addr();
        let router = Router::builder(endpoint)
            .accept(TEST_ALPN, HoldHandler)
            .accept(TEST_ALPN2, HoldHandler)
            .spawn();
        (router, addr)
    }

    fn node_of(addr: &EndpointAddr) -> NodeId {
        NodeId::new(*addr.id.as_bytes())
    }

    async fn make_pool(
        seed: u8,
        connect_timeout: Duration,
        config: ConnectionPoolConfig,
    ) -> (Endpoint, Arc<ConnectionPool>) {
        let endpoint = raw_endpoint(seed, Vec::new()).await;
        let pool = Arc::new(ConnectionPool::new(
            endpoint.clone(),
            connect_timeout,
            config,
        ));
        (endpoint, pool)
    }

    #[test]
    fn config_defaults_and_validation() {
        let defaults = ConnectionPoolConfig::default();
        assert_eq!(defaults.idle_timeout, Duration::from_secs(20));
        assert_eq!(defaults.max_connections, 64);
        assert_eq!(DEFAULT_POOL_IDLE_TIMEOUT, Duration::from_secs(20));
        assert_eq!(DEFAULT_POOL_MAX_CONNECTIONS, 64);
        defaults.validate().expect("defaults valid");
        let bad_idle = ConnectionPoolConfig {
            idle_timeout: Duration::ZERO,
            ..defaults.clone()
        };
        match bad_idle.validate() {
            Err(IrohError::Config(message)) => {
                assert_eq!(message, "pool.idle_timeout must be positive");
            }
            other => panic!("expected pool idle config error, got {other:?}"),
        }
        let bad_max = ConnectionPoolConfig {
            max_connections: 0,
            ..defaults
        };
        match bad_max.validate() {
            Err(IrohError::Config(message)) => {
                assert_eq!(message, "pool.max_connections must be at least 1");
            }
            other => panic!("expected pool max config error, got {other:?}"),
        }
    }

    #[test]
    fn stats_default_and_serialize() {
        let stats = ConnectionPoolStats::default();
        assert_eq!(stats.connections_open, 0);
        assert_eq!(stats.connections_opened_total, 0);
        assert_eq!(stats.connections_reused_total, 0);
        assert_eq!(stats.connections_replaced_total, 0);
        assert_eq!(stats.connections_evicted_total, 0);
        assert_eq!(stats.pool_full_errors_total, 0);
        let value = serde_json::to_value(stats).expect("serialize stats");
        let object = value.as_object().expect("stats object");
        for field in [
            "connections_open",
            "connections_opened_total",
            "connections_reused_total",
            "connections_replaced_total",
            "connections_evicted_total",
            "pool_full_errors_total",
        ] {
            assert_eq!(
                object.get(field).and_then(|v| v.as_u64()),
                Some(0),
                "{field}"
            );
        }
        assert_eq!(object.len(), 6);
    }

    #[tokio::test]
    async fn acquire_reuses_healthy_connection_and_reports_stats() {
        let (router, server_addr) = hold_server(201).await;
        let (client, pool) = make_pool(202, Duration::from_secs(2), Default::default()).await;
        let node = node_of(&server_addr);
        let first = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("first acquire");
        assert!(!first.reused());
        let id1 = first.connection().stable_id();
        let stats = pool.stats();
        assert_eq!(stats.connections_open, 1);
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 0);
        assert_eq!(stats.connections_replaced_total, 0);

        let second = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("second acquire");
        assert!(second.reused());
        assert_eq!(second.connection().stable_id(), id1);
        let stats = pool.stats();
        assert_eq!(stats.connections_open, 1);
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 1);
        drop(first);
        drop(second);

        let third = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("third acquire after idle drop");
        assert!(third.reused());
        assert_eq!(third.connection().stable_id(), id1);
        assert_eq!(pool.stats().connections_reused_total, 2);
        drop(third);

        pool.close_all();
        assert_eq!(pool.stats().connections_open, 0);
        match pool.acquire(node, &server_addr, TEST_ALPN).await {
            Err(IrohError::Io(message)) => {
                assert_eq!(message, "connection pool is closed");
            }
            Ok(_) => panic!("expected closed error, got a lease"),
            Err(other) => panic!("expected closed error, got {other:?}"),
        }
        // connect_unpooled also fails closed after close_all.
        assert!(matches!(
            pool.connect_unpooled(&server_addr, TEST_ALPN).await,
            Err(IrohError::Io(message)) if message == "connection pool is closed"
        ));
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn concurrent_acquires_same_key_open_one_connection() {
        let (router, server_addr) = hold_server(203).await;
        let (client, pool) = make_pool(204, Duration::from_secs(2), Default::default()).await;
        let node = node_of(&server_addr);
        let barrier = Arc::new(tokio::sync::Barrier::new(8));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let pool = Arc::clone(&pool);
            let server_addr = server_addr.clone();
            let barrier = Arc::clone(&barrier);
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                let lease = pool
                    .acquire(node, &server_addr, TEST_ALPN)
                    .await
                    .expect("concurrent acquire");
                let id = lease.connection().stable_id();
                (id, lease.reused(), lease)
            }));
        }
        let mut stable_ids = Vec::new();
        let mut leases = Vec::new();
        for task in tasks {
            let (id, _reused, lease) = task.await.expect("join acquire");
            stable_ids.push(id);
            leases.push(lease);
        }
        assert!(stable_ids.windows(2).all(|pair| pair[0] == pair[1]));
        let stats = pool.stats();
        assert_eq!(stats.connections_opened_total, 1);
        assert_eq!(stats.connections_reused_total, 7);
        assert_eq!(stats.connections_open, 1);
        drop(leases);
        pool.close_all();
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn stale_generation_lease_drop_preserves_new_connection() {
        let (router, server_addr) = hold_server(205).await;
        let (client, pool) = make_pool(206, Duration::from_secs(2), Default::default()).await;
        let node = node_of(&server_addr);
        let first = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("first acquire");
        let id1 = first.connection().stable_id();
        // Simulate peer/path failure while the old lease is still alive.
        first.connection().close(0u32.into(), b"test-unhealthy");
        let second = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("replacement acquire");
        assert!(!second.reused());
        let id2 = second.connection().stable_id();
        assert_ne!(id2, id1);
        let stats = pool.stats();
        assert_eq!(stats.connections_opened_total, 2);
        assert_eq!(stats.connections_replaced_total, 1);
        assert_eq!(stats.connections_reused_total, 0);
        assert_eq!(stats.connections_open, 1);

        // Record the new generation's state, then drop the stale lease.
        let before = {
            let entries = lock(&pool.entries);
            let entry = entries.get(&PoolKey {
                node,
                alpn: TEST_ALPN,
            });
            let entry = entry.expect("entry mapped");
            let state = lock(&entry.state);
            assert_eq!(state.generation, 2);
            assert_eq!(state.leases, 2);
            (
                state.connection.as_ref().expect("conn").stable_id(),
                state.last_used,
            )
        };
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(first);
        let after = {
            let entries = lock(&pool.entries);
            let entry = entries
                .get(&PoolKey {
                    node,
                    alpn: TEST_ALPN,
                })
                .expect("entry mapped");
            let state = lock(&entry.state);
            (
                state.connection.as_ref().expect("conn").stable_id(),
                state.last_used,
                state.leases,
                state.generation,
            )
        };
        assert_eq!(after.0, before.0, "new connection preserved");
        assert_eq!(
            after.1, before.1,
            "stale lease drop must not move last_used"
        );
        assert_eq!(after.2, 1);
        assert_eq!(after.3, 2);
        drop(second);

        let third = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("reuse after new generation");
        assert!(third.reused());
        assert_eq!(third.connection().stable_id(), id2);
        assert_eq!(pool.stats().connections_reused_total, 1);
        drop(third);
        pool.close_all();
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn close_all_closes_active_lease_and_rejects_new_acquires() {
        let (router, server_addr) = hold_server(207).await;
        let (client, pool) = make_pool(208, Duration::from_secs(2), Default::default()).await;
        let node = node_of(&server_addr);
        let lease = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("acquire");
        pool.close_all();
        assert!(lease.connection().close_reason().is_some());
        assert_eq!(pool.stats().connections_open, 0);
        assert!(lock(&pool.entries).is_empty());
        assert!(matches!(
            pool.acquire(node, &server_addr, TEST_ALPN).await,
            Err(IrohError::Io(message)) if message == "connection pool is closed"
        ));
        drop(lease);
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn failed_connect_cleans_empty_entry_and_stats() {
        let blackhole = std::net::UdpSocket::bind(loopback()).expect("blackhole socket");
        let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
        let target_id = SecretKey::from_bytes(&[209; 32]).public();
        let target = EndpointAddr::new(target_id).with_ip_addr(blackhole_addr);
        let (client, pool) = make_pool(
            210,
            Duration::from_millis(120),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_secs(20),
                max_connections: 2,
            },
        )
        .await;
        let error = pool
            .acquire(node_of(&target), &target, TEST_ALPN)
            .await
            .err()
            .expect("blackhole connect must fail");
        assert!(matches!(error, IrohError::Timeout(_)), "got {error:?}");
        let stats = pool.stats();
        assert_eq!(stats.connections_open, 0);
        assert_eq!(stats.connections_opened_total, 0);
        assert_eq!(stats.connections_replaced_total, 0);
        assert_eq!(stats.connections_evicted_total, 0);
        assert_eq!(stats.pool_full_errors_total, 0);
        assert!(
            lock(&pool.entries).is_empty(),
            "failed connect must remove its empty entry"
        );
        client.close().await;
        drop(blackhole);
    }

    #[tokio::test]
    async fn capacity_evicts_lru_idle_entry_and_fails_closed_when_active() {
        let (router, server_addr) = hold_server(211).await;
        let (client, pool) = make_pool(
            212,
            Duration::from_secs(2),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_secs(20),
                max_connections: 1,
            },
        )
        .await;
        let node = node_of(&server_addr);

        let lease1 = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("key1 acquire");
        let conn1 = lease1.connection().clone();
        let id1 = conn1.stable_id();
        drop(lease1);

        let lease2 = pool
            .acquire(node, &server_addr, TEST_ALPN2)
            .await
            .expect("key2 acquire after eviction");
        let id2 = lease2.connection().stable_id();
        assert_ne!(id1, id2);
        assert!(conn1.close_reason().is_some(), "evicted connection closed");
        let stats = pool.stats();
        assert_eq!(stats.connections_evicted_total, 1);
        assert_eq!(stats.connections_opened_total, 2);
        assert_eq!(stats.connections_open, 1);

        // Active lease prevents eviction: new key fails closed and does not
        // drop or replace the active entry.
        let full_error = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .err()
            .expect("active pool must fail closed");
        match full_error {
            IrohError::Io(message) => {
                assert_eq!(message, "connection pool is full of active connections");
            }
            other => panic!("expected pool-full error, got {other:?}"),
        }
        let stats = pool.stats();
        assert_eq!(stats.pool_full_errors_total, 1);
        assert_eq!(stats.connections_evicted_total, 1);
        assert_eq!(stats.connections_opened_total, 2);
        assert_eq!(stats.connections_open, 1);
        assert!(lease2.connection().close_reason().is_none());

        // Releasing the active lease allows eviction and reuse of capacity.
        drop(lease2);
        let lease3 = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("key1 acquire after release");
        let stats = pool.stats();
        assert_eq!(stats.connections_evicted_total, 2);
        assert_eq!(stats.connections_opened_total, 3);
        assert_eq!(stats.connections_open, 1);
        drop(lease3);
        pool.close_all();
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn idle_timeout_replaces_lazily_but_active_lease_stays_reused() {
        let (router, server_addr) = hold_server(213).await;
        let (client, pool) = make_pool(
            214,
            Duration::from_secs(2),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_millis(60),
                max_connections: 4,
            },
        )
        .await;
        let node = node_of(&server_addr);

        // Lease held across idle timeout is still reused.
        let held = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("held acquire");
        let id1 = held.connection().stable_id();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let second = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("reuse while leased");
        assert!(second.reused());
        assert_eq!(second.connection().stable_id(), id1);
        drop(second);
        drop(held);

        // Idle entry expired: next acquire replaces it.
        tokio::time::sleep(Duration::from_millis(120)).await;
        let replaced = pool
            .acquire(node, &server_addr, TEST_ALPN)
            .await
            .expect("idle replacement");
        assert!(!replaced.reused());
        assert_ne!(replaced.connection().stable_id(), id1);
        let stats = pool.stats();
        assert_eq!(stats.connections_replaced_total, 1);
        assert_eq!(stats.connections_opened_total, 2);
        assert_eq!(stats.connections_reused_total, 1);
        assert_eq!(stats.connections_open, 1);
        drop(replaced);
        pool.close_all();
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }

    #[tokio::test]
    async fn cancelled_acquire_empty_entry_is_purged_when_pool_full() {
        let blackhole = std::net::UdpSocket::bind(loopback()).expect("blackhole socket");
        let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
        let target = EndpointAddr::new(SecretKey::from_bytes(&[215; 32]).public())
            .with_ip_addr(blackhole_addr);
        let (router, server_addr) = hold_server(216).await;
        let (client, pool) = make_pool(
            217,
            Duration::from_secs(5),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_secs(20),
                max_connections: 1,
            },
        )
        .await;
        let pool_task = Arc::clone(&pool);
        let target_clone = target.clone();
        let pending = tokio::spawn(async move {
            pool_task
                .acquire(node_of(&target_clone), &target_clone, TEST_ALPN)
                .await
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if lock(&pool.entries).len() == 1 {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "entry never mapped");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        pending.abort();
        let _ = pending.await;
        assert_eq!(lock(&pool.entries).len(), 1);

        let lease = pool
            .acquire(node_of(&server_addr), &server_addr, TEST_ALPN)
            .await
            .expect("stale empty entry purged instead of pool-full");
        assert_eq!(pool.stats().pool_full_errors_total, 0);
        assert_eq!(pool.stats().connections_opened_total, 1);
        assert_eq!(pool.stats().connections_open, 1);
        drop(lease);
        pool.close_all();
        client.close().await;
        router.shutdown().await.expect("shutdown router");
        drop(blackhole);
    }
    #[tokio::test]
    async fn close_all_during_inflight_connect_returns_closed_without_orphan() {
        let blackhole = std::net::UdpSocket::bind(loopback()).expect("blackhole socket");
        let blackhole_addr = blackhole.local_addr().expect("blackhole addr");
        let target = EndpointAddr::new(SecretKey::from_bytes(&[218; 32]).public())
            .with_ip_addr(blackhole_addr);
        let (client, pool) = make_pool(
            219,
            Duration::from_millis(200),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_secs(20),
                max_connections: 2,
            },
        )
        .await;
        let pool_task = Arc::clone(&pool);
        let target_clone = target.clone();
        let pending = tokio::spawn(async move {
            pool_task
                .acquire(node_of(&target_clone), &target_clone, TEST_ALPN)
                .await
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if lock(&pool.entries).len() == 1 {
                break;
            }
            assert!(tokio::time::Instant::now() < deadline, "entry never mapped");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        pool.close_all();
        let acquire_result = tokio::time::timeout(Duration::from_secs(2), pending)
            .await
            .expect("in-flight acquire must finish")
            .expect("join");
        match acquire_result {
            Err(IrohError::Io(message)) => assert_eq!(message, "connection pool is closed"),
            Ok(_) => panic!("in-flight acquire must not return a lease after close_all"),
            Err(other) => panic!("expected closed error, got {other:?}"),
        }
        assert_eq!(pool.stats().connections_open, 0);
        assert!(lock(&pool.entries).is_empty());

        // connect_unpooled (legacy fallback) also fails closed if close_all
        // races its in-flight connect.
        let (client2, pool2) = make_pool(220, Duration::from_millis(200), Default::default()).await;
        let pool2_task = Arc::clone(&pool2);
        let target_clone = target.clone();
        let pending_unpooled =
            tokio::spawn(
                async move { pool2_task.connect_unpooled(&target_clone, TEST_ALPN).await },
            );
        tokio::time::sleep(Duration::from_millis(20)).await;
        pool2.close_all();
        let unpooled_result = tokio::time::timeout(Duration::from_secs(2), pending_unpooled)
            .await
            .expect("in-flight unpooled connect must finish")
            .expect("join");
        match unpooled_result {
            Err(IrohError::Io(message)) => assert_eq!(message, "connection pool is closed"),
            Ok(_) => panic!("in-flight unpooled connect must not succeed after close_all"),
            Err(other) => panic!("expected closed error, got {other:?}"),
        }
        client.close().await;
        client2.close().await;
        drop(blackhole);
    }

    #[tokio::test]
    async fn eviction_vs_lease_drop_race_stays_consistent() {
        let (router, server_addr) = hold_server(221).await;
        let (client, pool) = make_pool(
            222,
            Duration::from_secs(2),
            ConnectionPoolConfig {
                idle_timeout: Duration::from_secs(20),
                max_connections: 1,
            },
        )
        .await;
        let node = node_of(&server_addr);
        for iteration in 0..6 {
            let lease1 = pool
                .acquire(node, &server_addr, TEST_ALPN)
                .await
                .expect("key1 acquire");
            let pool_task = Arc::clone(&pool);
            let server_addr_clone = server_addr.clone();
            let contender = tokio::spawn(async move {
                pool_task
                    .acquire(node, &server_addr_clone, TEST_ALPN2)
                    .await
            });
            if iteration % 2 == 0 {
                tokio::task::yield_now().await;
            }
            drop(lease1);
            let contender_result = tokio::time::timeout(Duration::from_secs(5), contender)
                .await
                .expect("eviction contender must not hang")
                .expect("join contender");
            let lease2 = match contender_result {
                Ok(lease) => lease,
                Err(IrohError::Io(message)) => {
                    assert_eq!(message, "connection pool is full of active connections");
                    pool.acquire(node, &server_addr, TEST_ALPN2)
                        .await
                        .expect("retry after lease release")
                }
                Err(other) => panic!("unexpected contender error: {other:?}"),
            };
            assert!(lease2.connection().close_reason().is_none());
            drop(lease2);
            assert_eq!(lock(&pool.entries).len(), 1);
            assert_eq!(pool.stats().connections_open, 1);
        }
        pool.close_all();
        assert_eq!(pool.stats().connections_open, 0);
        client.close().await;
        router.shutdown().await.expect("shutdown router");
    }
}
