//! Server-side abuse controls: token buckets, abort budgets and connection caps.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv6Addr};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use tensornet_core::NodeId;

use crate::IrohError;

/// Default global cap on concurrent protocol connections.
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;
/// Default cap on concurrent protocol connections from one normalized IP.
pub const DEFAULT_MAX_CONNECTIONS_PER_IP: usize = 16;
/// Default cap on concurrent protocol connections for one remote endpoint key.
pub const DEFAULT_MAX_CONNECTIONS_PER_KEY: usize = 8;
/// Default cap on concurrent in-flight inference requests from one normalized IP.
pub const DEFAULT_MAX_IN_FLIGHT_PER_IP: usize = 4;
/// Default global cap on concurrent in-flight directory requests.
pub const DEFAULT_MAX_DIRECTORY_IN_FLIGHT: usize = 16;
/// Default cap on concurrent in-flight directory requests from one normalized IP.
pub const DEFAULT_MAX_DIRECTORY_PER_IP: usize = 8;
/// Default per-peer cap on concurrent in-flight directory requests.
pub const DEFAULT_MAX_DIRECTORY_PER_PEER: usize = 4;
/// Default global cap on concurrent mesh authentication phases.
pub const DEFAULT_MAX_MESH_AUTH_IN_FLIGHT: usize = 16;
/// Default cap on concurrent mesh authentication phases from one normalized IP.
pub const DEFAULT_MAX_MESH_AUTH_PER_IP: usize = 8;
/// Default per-peer cap on concurrent mesh authentication phases.
pub const DEFAULT_MAX_MESH_AUTH_PER_PEER: usize = 4;
/// Default maximum number of tracked keys per rate limiter/abort budget.
pub const DEFAULT_MAX_TRACKED_RATE_KEYS: usize = 4_096;

/// Integer token-bucket configuration: `burst` tokens, refilled one token per
/// `refill_interval`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBucketConfig {
    /// Maximum tokens held and available for a burst.
    pub burst: u32,
    /// Time between token refills.
    pub refill_interval: Duration,
}

/// Per-IP and per-key token-bucket pair for one operation class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RateLimitConfig {
    /// Bucket charged for the observed peer IP (when a direct IP path exists).
    pub ip: TokenBucketConfig,
    /// Bucket charged for the request key (remote endpoint id or mesh invitee id).
    pub key: TokenBucketConfig,
}

/// Default directory rate buckets: IP 64 burst @ 8/s, key 32 burst @ 4/s.
pub const DEFAULT_DIRECTORY_RATE: RateLimitConfig = RateLimitConfig {
    ip: TokenBucketConfig {
        burst: 64,
        refill_interval: Duration::from_millis(125),
    },
    key: TokenBucketConfig {
        burst: 32,
        refill_interval: Duration::from_millis(250),
    },
};

/// Default mesh-auth rate buckets: IP 32 burst @ 8/s, key 16 burst @ 4/s.
pub const DEFAULT_MESH_AUTH_RATE: RateLimitConfig = RateLimitConfig {
    ip: TokenBucketConfig {
        burst: 32,
        refill_interval: Duration::from_millis(125),
    },
    key: TokenBucketConfig {
        burst: 16,
        refill_interval: Duration::from_millis(250),
    },
};

/// Default inference rate buckets: IP 32 burst @ 4/s, key 16 burst @ 2/s.
pub const DEFAULT_INFERENCE_RATE: RateLimitConfig = RateLimitConfig {
    ip: TokenBucketConfig {
        burst: 32,
        refill_interval: Duration::from_millis(250),
    },
    key: TokenBucketConfig {
        burst: 16,
        refill_interval: Duration::from_millis(500),
    },
};

/// Default inference abort/unpaid-work budget: IP 16 @ 1 per 5 s, key 8 @ 1 per 10 s.
pub const DEFAULT_ABORT_BUDGET: RateLimitConfig = RateLimitConfig {
    ip: TokenBucketConfig {
        burst: 16,
        refill_interval: Duration::from_secs(5),
    },
    key: TokenBucketConfig {
        burst: 8,
        refill_interval: Duration::from_secs(10),
    },
};

/// Server-side abuse-control configuration (`IrohServerConfig::abuse`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbuseConfig {
    /// Maximum concurrent protocol connections across all peers.
    pub max_connections: usize,
    /// Maximum concurrent protocol connections from one normalized IP.
    pub max_connections_per_ip: usize,
    /// Maximum concurrent protocol connections for one remote endpoint key.
    pub max_connections_per_key: usize,
    /// Maximum concurrent in-flight inference requests from one normalized IP.
    pub max_in_flight_per_ip: usize,
    /// Maximum concurrent in-flight directory requests across all peers.
    pub max_directory_in_flight: usize,
    /// Maximum concurrent in-flight directory requests from one normalized IP.
    pub max_directory_per_ip: usize,
    /// Maximum concurrent in-flight directory requests per peer/invitee key.
    pub max_directory_per_peer: usize,
    /// Maximum concurrent mesh-auth phases across all peers.
    pub max_mesh_auth_in_flight: usize,
    /// Maximum concurrent mesh-auth phases from one normalized IP.
    pub max_mesh_auth_per_ip: usize,
    /// Maximum concurrent mesh-auth phases per remote endpoint key.
    pub max_mesh_auth_per_peer: usize,
    /// Maximum tracked keys per rate limiter / abort budget (bounded memory).
    pub max_tracked_rate_keys: usize,
    /// Directory request token buckets (public directory and mesh directory).
    pub directory_rate: RateLimitConfig,
    /// Mesh authentication token buckets (mesh inference/stream/directory).
    pub mesh_auth_rate: RateLimitConfig,
    /// Inference request token buckets (public and mesh).
    pub inference_rate: RateLimitConfig,
    /// Per-IP/per-key inference abort budget (consumed by unpaid work).
    pub abort_budget: RateLimitConfig,
}

impl Default for AbuseConfig {
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_connections_per_ip: DEFAULT_MAX_CONNECTIONS_PER_IP,
            max_connections_per_key: DEFAULT_MAX_CONNECTIONS_PER_KEY,
            max_in_flight_per_ip: DEFAULT_MAX_IN_FLIGHT_PER_IP,
            max_directory_in_flight: DEFAULT_MAX_DIRECTORY_IN_FLIGHT,
            max_directory_per_ip: DEFAULT_MAX_DIRECTORY_PER_IP,
            max_directory_per_peer: DEFAULT_MAX_DIRECTORY_PER_PEER,
            max_mesh_auth_in_flight: DEFAULT_MAX_MESH_AUTH_IN_FLIGHT,
            max_mesh_auth_per_ip: DEFAULT_MAX_MESH_AUTH_PER_IP,
            max_mesh_auth_per_peer: DEFAULT_MAX_MESH_AUTH_PER_PEER,
            max_tracked_rate_keys: DEFAULT_MAX_TRACKED_RATE_KEYS,
            directory_rate: DEFAULT_DIRECTORY_RATE,
            mesh_auth_rate: DEFAULT_MESH_AUTH_RATE,
            inference_rate: DEFAULT_INFERENCE_RATE,
            abort_budget: DEFAULT_ABORT_BUDGET,
        }
    }
}

impl AbuseConfig {
    pub(crate) fn validate(&self) -> Result<(), IrohError> {
        if self.max_connections == 0
            || self.max_connections_per_ip == 0
            || self.max_connections_per_key == 0
        {
            return Err(IrohError::Config(
                "max_connections, max_connections_per_ip, and max_connections_per_key must be at least 1"
                    .to_owned(),
            ));
        }
        if self.max_in_flight_per_ip == 0 {
            return Err(IrohError::Config(
                "max_in_flight_per_ip must be at least 1".to_owned(),
            ));
        }
        if self.max_directory_in_flight == 0
            || self.max_directory_per_ip == 0
            || self.max_directory_per_peer == 0
        {
            return Err(IrohError::Config(
                "max_directory_in_flight, max_directory_per_ip, and max_directory_per_peer must be at least 1"
                    .to_owned(),
            ));
        }
        if self.max_mesh_auth_in_flight == 0
            || self.max_mesh_auth_per_ip == 0
            || self.max_mesh_auth_per_peer == 0
        {
            return Err(IrohError::Config(
                "max_mesh_auth_in_flight, max_mesh_auth_per_ip, and max_mesh_auth_per_peer must be at least 1"
                    .to_owned(),
            ));
        }
        if self.max_tracked_rate_keys == 0 {
            return Err(IrohError::Config(
                "max_tracked_rate_keys must be at least 1".to_owned(),
            ));
        }
        validate_rate_limit("directory_rate", self.directory_rate)?;
        validate_rate_limit("mesh_auth_rate", self.mesh_auth_rate)?;
        validate_rate_limit("inference_rate", self.inference_rate)?;
        validate_rate_limit("abort_budget", self.abort_budget)?;
        Ok(())
    }
}

fn validate_rate_limit(label: &str, config: RateLimitConfig) -> Result<(), IrohError> {
    for (axis, bucket) in [("ip", config.ip), ("key", config.key)] {
        if bucket.burst == 0 || bucket.refill_interval.is_zero() {
            return Err(IrohError::Config(format!(
                "{label}.{axis} burst must be at least 1 and refill_interval must be positive"
            )));
        }
    }
    Ok(())
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Normalizes an IP for rate/connection bucketing: IPv4-mapped IPv6 becomes
/// IPv4; other IPv6 addresses are bucketed by `/64` (lower 64 bits zeroed).
pub(crate) fn normalize_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) => IpAddr::V4(v4),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                IpAddr::V4(v4)
            } else {
                let mut octets = v6.octets();
                octets[8..].fill(0);
                IpAddr::V6(Ipv6Addr::from(octets))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BucketKey {
    Ip(IpAddr),
    Node(NodeId),
}

impl BucketKey {
    fn denial(self) -> RateDenial {
        match self {
            Self::Ip(_) => RateDenial::Ip,
            Self::Node(_) => RateDenial::Key,
        }
    }
}

/// Reason a rate or abort reservation was denied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RateDenial {
    Ip,
    Key,
    TableFull,
}

#[derive(Clone, Copy, Debug)]
struct Bucket {
    tokens: u32,
    updated: Instant,
}

impl Bucket {
    fn full(config: TokenBucketConfig, now: Instant) -> Self {
        Self {
            tokens: config.burst,
            updated: now,
        }
    }

    fn refill(&mut self, config: TokenBucketConfig, now: Instant) {
        if self.tokens >= config.burst {
            self.tokens = config.burst;
            self.updated = now;
            return;
        }
        let elapsed = now.saturating_duration_since(self.updated);
        let added_ns = elapsed.as_nanos() / config.refill_interval.as_nanos();
        if added_ns == 0 {
            return;
        }
        let added = u32::try_from(added_ns).unwrap_or(u32::MAX);
        let new_tokens = self.tokens.saturating_add(added);
        if new_tokens >= config.burst {
            self.tokens = config.burst;
            self.updated = now;
        } else {
            self.tokens = new_tokens;
            let advance = config.refill_interval.saturating_mul(added);
            self.updated = self.updated.checked_add(advance).unwrap_or(now);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BucketEntry {
    bucket: Bucket,
    last_seen: Instant,
}

#[derive(Debug)]
struct BucketStore {
    buckets: BTreeMap<BucketKey, BucketEntry>,
    config: RateLimitConfig,
    max_keys: usize,
}

impl BucketStore {
    fn new(label: &str, config: RateLimitConfig, max_keys: usize) -> Result<Self, IrohError> {
        validate_rate_limit(label, config)?;
        if max_keys == 0 {
            return Err(IrohError::Config(format!(
                "{label} max_tracked_rate_keys must be at least 1"
            )));
        }
        Ok(Self {
            buckets: BTreeMap::new(),
            config,
            max_keys,
        })
    }

    fn config_for(&self, key: BucketKey) -> TokenBucketConfig {
        match key {
            BucketKey::Ip(_) => self.config.ip,
            BucketKey::Node(_) => self.config.key,
        }
    }

    fn try_take_all(&mut self, keys: &[BucketKey], now: Instant) -> Result<(), RateDenial> {
        for key in keys {
            let config = self.config_for(*key);
            if let Some(entry) = self.buckets.get_mut(key) {
                entry.bucket.refill(config, now);
                if entry.bucket.tokens == 0 {
                    return Err(key.denial());
                }
            }
        }
        let missing = keys
            .iter()
            .filter(|key| !self.buckets.contains_key(key))
            .count();
        if missing > 0 {
            if self.buckets.len().saturating_add(missing) > self.max_keys {
                self.prune_full(now, keys);
            }
            if self.buckets.len().saturating_add(missing) > self.max_keys {
                return Err(RateDenial::TableFull);
            }
            for key in keys {
                if !self.buckets.contains_key(key) {
                    let config = self.config_for(*key);
                    self.buckets.insert(
                        *key,
                        BucketEntry {
                            bucket: Bucket::full(config, now),
                            last_seen: now,
                        },
                    );
                }
            }
        }
        for key in keys {
            if let Some(entry) = self.buckets.get_mut(key) {
                entry.bucket.tokens = entry.bucket.tokens.saturating_sub(1);
                entry.last_seen = now;
            }
        }
        Ok(())
    }

    fn refund(&mut self, keys: &[BucketKey], now: Instant) {
        for key in keys {
            let config = self.config_for(*key);
            if let Some(entry) = self.buckets.get_mut(key) {
                entry.bucket.refill(config, now);
                entry.bucket.tokens = entry.bucket.tokens.saturating_add(1).min(config.burst);
                if entry.bucket.tokens >= config.burst {
                    entry.bucket.tokens = config.burst;
                    entry.bucket.updated = now;
                }
                entry.last_seen = now;
            }
        }
    }

    fn prune_full(&mut self, now: Instant, exclude: &[BucketKey]) {
        let config = self.config;
        self.buckets.retain(|key, entry| {
            if exclude.contains(key) {
                return true;
            }
            let bucket_config = match key {
                BucketKey::Ip(_) => config.ip,
                BucketKey::Node(_) => config.key,
            };
            let mut bucket = entry.bucket;
            bucket.refill(bucket_config, now);
            bucket.tokens < bucket_config.burst
        });
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.buckets.len()
    }
}

fn bucket_keys(ip: Option<IpAddr>, key: NodeId) -> ([BucketKey; 2], usize) {
    match ip {
        Some(ip) => ([BucketKey::Ip(normalize_ip(ip)), BucketKey::Node(key)], 2),
        None => ([BucketKey::Node(key), BucketKey::Node(key)], 1),
    }
}

/// Per-IP/per-key token bucket limiter for one operation class.
#[derive(Debug)]
pub(crate) struct RateLimiter {
    state: Mutex<BucketStore>,
}

impl RateLimiter {
    pub(crate) fn new(config: RateLimitConfig, max_keys: usize) -> Result<Self, IrohError> {
        Ok(Self {
            state: Mutex::new(BucketStore::new("rate limiter", config, max_keys)?),
        })
    }

    pub(crate) fn try_acquire(
        &self,
        ip: Option<IpAddr>,
        key: NodeId,
        now: Instant,
    ) -> Result<(), RateDenial> {
        let (keys, len) = bucket_keys(ip, key);
        lock(&self.state).try_take_all(&keys[..len], now)
    }
}

/// Inference abort budget with reserve/refund semantics.
#[derive(Debug)]
pub(crate) struct AbortBudget {
    state: Mutex<BucketStore>,
}

impl AbortBudget {
    pub(crate) fn new(config: RateLimitConfig, max_keys: usize) -> Result<Self, IrohError> {
        Ok(Self {
            state: Mutex::new(BucketStore::new("abort budget", config, max_keys)?),
        })
    }

    pub(crate) fn try_reserve(
        self: &Arc<Self>,
        ip: Option<IpAddr>,
        key: NodeId,
        now: Instant,
    ) -> Result<AbortReservation, RateDenial> {
        let (keys, len) = bucket_keys(ip, key);
        let keys = &keys[..len];
        lock(&self.state).try_take_all(keys, now)?;
        Ok(AbortReservation {
            budget: Arc::clone(self),
            keys: keys.to_vec(),
            unpaid: false,
        })
    }

    fn refund(&self, keys: &[BucketKey], now: Instant) {
        lock(&self.state).refund(keys, now);
    }
}

/// RAII abort-budget reservation; refunds on drop unless marked unpaid.
#[derive(Debug)]
pub(crate) struct AbortReservation {
    budget: Arc<AbortBudget>,
    keys: Vec<BucketKey>,
    unpaid: bool,
}

impl AbortReservation {
    pub(crate) fn mark_unpaid(&mut self) {
        self.unpaid = true;
    }
}

impl Drop for AbortReservation {
    fn drop(&mut self) {
        if !self.unpaid {
            self.budget.refund(&self.keys, Instant::now());
        }
    }
}

/// Reason a connection was rejected by [`ConnectionLimiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConnectionDenial {
    Global,
    PerIp,
    PerKey,
}

#[derive(Debug, Default)]
struct ConnectionState {
    total: usize,
    per_ip: BTreeMap<IpAddr, usize>,
    per_key: BTreeMap<NodeId, usize>,
}

/// Caps active protocol connections globally, per normalized IP and per remote
/// endpoint key.
#[derive(Debug)]
pub(crate) struct ConnectionLimiter {
    state: Mutex<ConnectionState>,
    max_global: usize,
    max_per_ip: usize,
    max_per_key: usize,
}

impl ConnectionLimiter {
    pub(crate) fn new(
        max_global: usize,
        max_per_ip: usize,
        max_per_key: usize,
    ) -> Result<Self, IrohError> {
        if max_global == 0 || max_per_ip == 0 || max_per_key == 0 {
            return Err(IrohError::Config(
                "connection limits must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            state: Mutex::new(ConnectionState::default()),
            max_global,
            max_per_ip,
            max_per_key,
        })
    }

    pub(crate) fn try_acquire(
        self: &Arc<Self>,
        ip: Option<IpAddr>,
        key: NodeId,
    ) -> Result<ConnectionPermit, ConnectionDenial> {
        let ip = ip.map(normalize_ip);
        let mut state = lock(&self.state);
        if state.total >= self.max_global {
            return Err(ConnectionDenial::Global);
        }
        if let Some(ip) = ip
            && state.per_ip.get(&ip).copied().unwrap_or(0) >= self.max_per_ip
        {
            return Err(ConnectionDenial::PerIp);
        }
        if state.per_key.get(&key).copied().unwrap_or(0) >= self.max_per_key {
            return Err(ConnectionDenial::PerKey);
        }
        state.total += 1;
        if let Some(ip) = ip {
            *state.per_ip.entry(ip).or_insert(0) += 1;
        }
        *state.per_key.entry(key).or_insert(0) += 1;
        Ok(ConnectionPermit {
            limiter: Arc::clone(self),
            ip,
            key,
        })
    }

    pub(crate) fn in_use(&self) -> usize {
        lock(&self.state).total
    }

    #[cfg(test)]
    fn tracked_maps(&self) -> (usize, usize) {
        let state = lock(&self.state);
        (state.per_ip.len(), state.per_key.len())
    }
}

/// RAII connection slot; dropping releases all counters and removes zero entries.
#[derive(Debug)]
pub(crate) struct ConnectionPermit {
    limiter: Arc<ConnectionLimiter>,
    ip: Option<IpAddr>,
    key: NodeId,
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        let mut state = lock(&self.limiter.state);
        state.total = state.total.saturating_sub(1);
        if let Some(ip) = self.ip
            && let Some(count) = state.per_ip.get_mut(&ip)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.per_ip.remove(&ip);
            }
        }
        if let Some(count) = state.per_key.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.per_key.remove(&self.key);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    fn node(seed: u8) -> NodeId {
        NodeId::new([seed; 32])
    }

    fn ip(last: u8) -> IpAddr {
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, last))
    }

    fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    fn bucket(burst: u32, refill_ms: u64) -> TokenBucketConfig {
        TokenBucketConfig {
            burst,
            refill_interval: ms(refill_ms),
        }
    }

    fn rate(ip_bucket: TokenBucketConfig, key_bucket: TokenBucketConfig) -> RateLimitConfig {
        RateLimitConfig {
            ip: ip_bucket,
            key: key_bucket,
        }
    }

    #[test]
    fn normalizes_ipv4_mapped_and_ipv6_prefixes() {
        let v4 = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 10));
        assert_eq!(normalize_ip(v4), v4);
        let mapped: IpAddr = "::ffff:192.0.2.10".parse().expect("mapped");
        assert_eq!(normalize_ip(mapped), v4);
        let v6: IpAddr = "2001:db8:abcd:1234:ffff:eeee:dddd:cccc"
            .parse()
            .expect("v6");
        let expected = IpAddr::V6("2001:db8:abcd:1234::".parse::<Ipv6Addr>().expect("v6"));
        assert_eq!(normalize_ip(v6), expected);
        let other: IpAddr = "2001:db8:abcd:1234:1::1".parse().expect("other");
        assert_eq!(normalize_ip(v6), normalize_ip(other));
    }

    #[test]
    fn defaults_match_documented_values() {
        let abuse = AbuseConfig::default();
        assert_eq!(abuse.max_connections, 64);
        assert_eq!(abuse.max_connections_per_ip, 16);
        assert_eq!(abuse.max_connections_per_key, 8);
        assert_eq!(abuse.max_in_flight_per_ip, 4);
        assert_eq!(abuse.max_directory_in_flight, 16);
        assert_eq!(abuse.max_directory_per_ip, 8);
        assert_eq!(abuse.max_directory_per_peer, 4);
        assert_eq!(abuse.max_mesh_auth_in_flight, 16);
        assert_eq!(abuse.max_mesh_auth_per_ip, 8);
        assert_eq!(abuse.max_mesh_auth_per_peer, 4);
        assert_eq!(abuse.max_tracked_rate_keys, 4_096);
        assert_eq!(abuse.directory_rate, DEFAULT_DIRECTORY_RATE);
        assert_eq!(abuse.mesh_auth_rate, DEFAULT_MESH_AUTH_RATE);
        assert_eq!(abuse.inference_rate, DEFAULT_INFERENCE_RATE);
        assert_eq!(abuse.abort_budget, DEFAULT_ABORT_BUDGET);
        assert_eq!(abuse.directory_rate.ip, bucket(64, 125));
        assert_eq!(abuse.directory_rate.key, bucket(32, 250));
        assert_eq!(abuse.mesh_auth_rate.ip, bucket(32, 125));
        assert_eq!(abuse.mesh_auth_rate.key, bucket(16, 250));
        assert_eq!(abuse.inference_rate.ip, bucket(32, 250));
        assert_eq!(abuse.inference_rate.key, bucket(16, 500));
        assert_eq!(abuse.abort_budget.ip.burst, 16);
        assert_eq!(
            abuse.abort_budget.ip.refill_interval,
            Duration::from_secs(5)
        );
        assert_eq!(abuse.abort_budget.key.burst, 8);
        assert_eq!(
            abuse.abort_budget.key.refill_interval,
            Duration::from_secs(10)
        );
        abuse.validate().expect("defaults valid");
    }

    #[test]
    fn validation_rejects_zero_and_invalid_limits() {
        fn invalid(mutate: impl FnOnce(&mut AbuseConfig)) {
            let mut config = AbuseConfig::default();
            mutate(&mut config);
            assert!(
                matches!(config.validate(), Err(IrohError::Config(_))),
                "mutation must be rejected"
            );
        }
        invalid(|c| c.max_connections = 0);
        invalid(|c| c.max_connections_per_ip = 0);
        invalid(|c| c.max_connections_per_key = 0);
        invalid(|c| c.max_in_flight_per_ip = 0);
        invalid(|c| c.max_directory_in_flight = 0);
        invalid(|c| c.max_directory_per_ip = 0);
        invalid(|c| c.max_directory_per_peer = 0);
        invalid(|c| c.max_mesh_auth_in_flight = 0);
        invalid(|c| c.max_mesh_auth_per_ip = 0);
        invalid(|c| c.max_mesh_auth_per_peer = 0);
        invalid(|c| c.max_tracked_rate_keys = 0);
        invalid(|c| c.directory_rate.ip.burst = 0);
        invalid(|c| c.directory_rate.ip.refill_interval = Duration::ZERO);
        invalid(|c| c.directory_rate.key.burst = 0);
        invalid(|c| c.directory_rate.key.refill_interval = Duration::ZERO);
        invalid(|c| c.mesh_auth_rate.ip.burst = 0);
        invalid(|c| c.mesh_auth_rate.ip.refill_interval = Duration::ZERO);
        invalid(|c| c.mesh_auth_rate.key.burst = 0);
        invalid(|c| c.mesh_auth_rate.key.refill_interval = Duration::ZERO);
        invalid(|c| c.inference_rate.ip.burst = 0);
        invalid(|c| c.inference_rate.ip.refill_interval = Duration::ZERO);
        invalid(|c| c.inference_rate.key.burst = 0);
        invalid(|c| c.inference_rate.key.refill_interval = Duration::ZERO);
        invalid(|c| c.abort_budget.ip.burst = 0);
        invalid(|c| c.abort_budget.ip.refill_interval = Duration::ZERO);
        invalid(|c| c.abort_budget.key.burst = 0);
        invalid(|c| c.abort_budget.key.refill_interval = Duration::ZERO);
    }

    #[test]
    fn bucket_idle_full_does_not_bank_time() {
        let cfg = bucket(1, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 8).expect("store");
        let t0 = Instant::now();
        let key = BucketKey::Node(node(1));
        store.buckets.insert(
            key,
            BucketEntry {
                bucket: Bucket::full(cfg, t0),
                last_seen: t0,
            },
        );
        store
            .try_take_all(&[key], t0 + ms(900))
            .expect("token at 0.9s");
        assert_eq!(
            store.try_take_all(&[key], t0 + ms(1_000)),
            Err(RateDenial::Key),
            "idle time while full must not bank a refill"
        );
        store
            .try_take_all(&[key], t0 + ms(1_900))
            .expect("refill one interval after debit");
    }

    #[test]
    fn bucket_preserves_partial_refill_remainder_across_debits() {
        let cfg = bucket(2, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 8).expect("store");
        let t0 = Instant::now();
        let key = BucketKey::Node(node(2));
        store.buckets.insert(
            key,
            BucketEntry {
                bucket: Bucket::full(cfg, t0),
                last_seen: t0,
            },
        );
        store
            .try_take_all(&[key], t0 + ms(500))
            .expect("first debit");
        store
            .try_take_all(&[key], t0 + ms(1_000))
            .expect("second debit");
        assert_eq!(
            store.try_take_all(&[key], t0 + ms(1_499)),
            Err(RateDenial::Key),
            "0.5s short of one interval after second debit"
        );
        store
            .try_take_all(&[key], t0 + ms(1_500))
            .expect("partial progress from 0.5s..1.0s preserved");
    }

    #[test]
    fn bucket_refill_cap_discards_excess_and_resets_clock() {
        let cfg = bucket(2, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 8).expect("store");
        let t0 = Instant::now();
        let key = BucketKey::Node(node(3));
        store.buckets.insert(
            key,
            BucketEntry {
                bucket: Bucket {
                    tokens: 0,
                    updated: t0,
                },
                last_seen: t0,
            },
        );
        // 5s idle: capped at burst 2; clock resets at 5s; debit -> 1.
        store
            .try_take_all(&[key], t0 + ms(5_000))
            .expect("first after cap");
        // 0.5s after cap reset clock: no refill, debit -> 0.
        store
            .try_take_all(&[key], t0 + ms(5_500))
            .expect("second within burst");
        assert_eq!(
            store.try_take_all(&[key], t0 + ms(5_999)),
            Err(RateDenial::Key),
            "excess idle intervals beyond burst must be discarded"
        );
        store
            .try_take_all(&[key], t0 + ms(6_000))
            .expect("one interval after the 5s clock reset");
    }

    #[test]
    fn multi_key_denial_does_not_debit_other_axis() {
        // IP bucket exhausts at t0 while the key has one token left; the denied
        // attempt at t0 (IP empty) must not debit that key token.
        let config = rate(bucket(1, 1_000), bucket(2, 60_000));
        let limiter = RateLimiter::new(config, 16).expect("limiter");
        let t0 = Instant::now();
        limiter
            .try_acquire(Some(ip(2)), node(1), t0)
            .expect("first");
        assert_eq!(
            limiter.try_acquire(Some(ip(2)), node(1), t0),
            Err(RateDenial::Ip)
        );
        limiter
            .try_acquire(Some(ip(2)), node(1), t0 + ms(1_000))
            .expect("key token survived denied IP attempt");
        assert_eq!(
            limiter.try_acquire(Some(ip(2)), node(1), t0 + ms(1_000)),
            Err(RateDenial::Ip)
        );
    }

    #[test]
    fn key_denial_does_not_debit_ip_axis_or_insert_key() {
        let config = rate(bucket(2, 60_000), bucket(1, 60_000));
        let limiter = RateLimiter::new(config, 16).expect("limiter");
        let t0 = Instant::now();
        limiter
            .try_acquire(Some(ip(3)), node(1), t0)
            .expect("consume key A + one IP token");
        assert_eq!(
            limiter.try_acquire(Some(ip(3)), node(1), t0),
            Err(RateDenial::Key),
            "key A exhausted while IP still has one token"
        );
        limiter
            .try_acquire(Some(ip(3)), node(2), t0)
            .expect("IP token was not debited by key denial");
        assert_eq!(
            limiter.try_acquire(Some(ip(3)), node(3), t0),
            Err(RateDenial::Ip),
            "IP and key A tokens both consumed"
        );
    }

    #[test]
    fn bucket_prunes_full_unrequested_bucket_for_missing_key() {
        let cfg = bucket(1, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 2).expect("store");
        let t0 = Instant::now();
        let a = BucketKey::Node(node(1));
        let b = BucketKey::Node(node(2));
        let c = BucketKey::Node(node(3));
        store.try_take_all(&[a], t0).expect("a");
        store.try_take_all(&[b], t0).expect("b");
        assert_eq!(store.len(), 2);
        store
            .try_take_all(&[c], t0 + ms(1_000))
            .expect("full buckets pruned for c");
        assert_eq!(store.len(), 1);
        assert!(store.buckets.contains_key(&c));
    }

    #[test]
    fn bucket_requested_full_key_survives_prune_and_is_debited() {
        let config = rate(bucket(1, 1_000), bucket(1, 1_000));
        let mut store = BucketStore::new("test", config, 2).expect("store");
        let t0 = Instant::now();
        let requested_ip = BucketKey::Ip(ip(9));
        let other = BucketKey::Node(node(9));
        let missing = BucketKey::Node(node(2));
        store.buckets.insert(
            requested_ip,
            BucketEntry {
                bucket: Bucket::full(config.ip, t0),
                last_seen: t0,
            },
        );
        store.buckets.insert(
            other,
            BucketEntry {
                bucket: Bucket::full(config.key, t0),
                last_seen: t0,
            },
        );
        let now = t0 + ms(2_000);
        store
            .try_take_all(&[requested_ip, missing], now)
            .expect("prune unrequested full bucket and debit requested");
        assert_eq!(store.len(), 2);
        assert!(store.buckets.contains_key(&requested_ip));
        assert!(store.buckets.contains_key(&missing));
        assert!(!store.buckets.contains_key(&other));
        assert_eq!(store.buckets[&requested_ip].bucket.tokens, 0);
        assert_eq!(store.buckets[&missing].bucket.tokens, 0);
        assert_eq!(
            store.try_take_all(&[requested_ip, missing], now),
            Err(RateDenial::Ip)
        );
    }

    #[test]
    fn bucket_two_missing_keys_with_one_slot_is_table_full_without_insert() {
        let cfg = bucket(1, 60_000);
        let config = rate(cfg, cfg);
        let mut store = BucketStore::new("test", config, 1).expect("store");
        let t0 = Instant::now();
        let ip_key = BucketKey::Ip(ip(1));
        let node_key = BucketKey::Node(node(1));
        assert_eq!(
            store.try_take_all(&[ip_key, node_key], t0),
            Err(RateDenial::TableFull)
        );
        assert_eq!(store.len(), 0, "no partial insertion on TableFull");
        store
            .try_take_all(&[node_key], t0)
            .expect("single key fits");
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn bucket_full_of_debt_fails_closed_then_recovers_after_refill() {
        let cfg = bucket(1, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 1).expect("store");
        let t0 = Instant::now();
        let a = BucketKey::Node(node(1));
        let b = BucketKey::Node(node(2));
        store.try_take_all(&[a], t0).expect("a");
        assert_eq!(
            store.try_take_all(&[b], t0 + ms(100)),
            Err(RateDenial::TableFull)
        );
        assert_eq!(store.len(), 1);
        assert_eq!(store.buckets[&a].bucket.tokens, 0);
        store
            .try_take_all(&[b], t0 + ms(1_100))
            .expect("a refilled to full and became prunable");
        assert_eq!(store.len(), 1);
        assert!(store.buckets.contains_key(&b));
    }

    #[test]
    fn refund_preserves_partial_progress_and_never_inserts_absent_key() {
        let cfg = bucket(2, 1_000);
        let mut store = BucketStore::new("test", rate(cfg, cfg), 2).expect("store");
        let t0 = Instant::now();
        let a = BucketKey::Node(node(1));
        store.buckets.insert(
            a,
            BucketEntry {
                bucket: Bucket {
                    tokens: 0,
                    updated: t0,
                },
                last_seen: t0,
            },
        );
        store.refund(&[a], t0 + ms(400));
        let entry = store.buckets.get(&a).expect("a present");
        assert_eq!(entry.bucket.tokens, 1);
        assert_eq!(entry.bucket.updated, t0, "partial remainder preserved");
        // Refund to full resets the refill clock.
        store.refund(&[a], t0 + ms(400));
        assert_eq!(store.buckets[&a].bucket.tokens, 2);
        assert_eq!(store.buckets[&a].bucket.updated, t0 + ms(400));

        // Absent key refund (e.g. pruned while reservation alive) must not insert.
        let mut small = BucketStore::new("test", rate(bucket(1, 1_000), bucket(1, 1_000)), 1)
            .expect("small store");
        let b = BucketKey::Node(node(2));
        let c = BucketKey::Node(node(3));
        small.try_take_all(&[b], t0).expect("b");
        small.try_take_all(&[c], t0 + ms(1_000)).expect("prunes b");
        small.refund(&[b], t0 + ms(1_000));
        assert_eq!(small.len(), 1);
        assert!(!small.buckets.contains_key(&b));
        assert_eq!(small.buckets[&c].bucket.tokens, 0);
    }

    #[test]
    fn rate_limiter_and_abort_budget_validate_arguments() {
        let good = rate(bucket(1, 1_000), bucket(1, 1_000));
        assert!(RateLimiter::new(good, 0).is_err());
        assert!(AbortBudget::new(good, 0).is_err());
        assert!(RateLimiter::new(rate(bucket(0, 1_000), bucket(1, 1_000)), 1).is_err());
        assert!(RateLimiter::new(rate(bucket(1, 0), bucket(1, 1_000)), 1).is_err());
        assert!(AbortBudget::new(rate(bucket(1, 1_000), bucket(0, 1_000)), 1).is_err());
        assert!(AbortBudget::new(rate(bucket(1, 1_000), bucket(1, 0)), 1).is_err());
    }

    #[test]
    fn abort_budget_refunds_normal_drop_and_consumes_unpaid_reservation() {
        let cfg = bucket(1, 60_000);
        let budget = Arc::new(AbortBudget::new(rate(cfg, cfg), 8).expect("budget"));
        let t0 = Instant::now();
        let reservation = budget
            .try_reserve(Some(ip(1)), node(1), t0)
            .expect("reserve");
        drop(reservation);
        let reservation = budget
            .try_reserve(Some(ip(1)), node(1), t0 + ms(1))
            .expect("refunded reservation allows re-reserve");
        drop(reservation);
        let mut reservation = budget
            .try_reserve(Some(ip(1)), node(1), t0 + ms(2))
            .expect("reserve again");
        reservation.mark_unpaid();
        drop(reservation);
        assert!(matches!(
            budget.try_reserve(Some(ip(1)), node(2), t0 + ms(3)),
            Err(RateDenial::Ip)
        ));
        assert!(matches!(
            budget.try_reserve(Some(ip(2)), node(1), t0 + ms(3)),
            Err(RateDenial::Key)
        ));
    }

    #[test]
    fn abort_budget_charges_both_axes_and_refills() {
        let config = rate(bucket(2, 1_000), bucket(1, 1_000));
        let budget = Arc::new(AbortBudget::new(config, 8).expect("budget"));
        let t0 = Instant::now();
        let mut first = budget.try_reserve(Some(ip(1)), node(1), t0).expect("first");
        first.mark_unpaid();
        drop(first);
        assert!(matches!(
            budget.try_reserve(Some(ip(1)), node(1), t0),
            Err(RateDenial::Key)
        ));
        let mut second = budget
            .try_reserve(Some(ip(1)), node(2), t0)
            .expect("second IP token available");
        second.mark_unpaid();
        drop(second);
        assert!(matches!(
            budget.try_reserve(Some(ip(1)), node(3), t0),
            Err(RateDenial::Ip)
        ));
        budget
            .try_reserve(Some(ip(1)), node(1), t0 + ms(1_000))
            .expect("both buckets refill after one interval");
    }

    #[test]
    fn abort_budget_table_full_fails_closed() {
        let cfg = bucket(1, 60_000);
        let budget = Arc::new(AbortBudget::new(rate(cfg, cfg), 1).expect("budget"));
        let t0 = Instant::now();
        assert!(matches!(
            budget.try_reserve(Some(ip(1)), node(1), t0),
            Err(RateDenial::TableFull)
        ));
        let reservation = budget.try_reserve(None, node(1), t0).expect("one key fits");
        drop(reservation);
    }

    #[test]
    fn connection_limiter_enforces_global_ip_key_and_cleans_maps() {
        let limiter = Arc::new(ConnectionLimiter::new(1, 2, 2).expect("limiter"));
        let first = limiter
            .try_acquire(Some(ip(1)), node(1))
            .expect("first connection");
        assert!(matches!(
            limiter.try_acquire(Some(ip(2)), node(2)),
            Err(ConnectionDenial::Global)
        ));
        assert_eq!(limiter.in_use(), 1);
        drop(first);
        assert_eq!(limiter.in_use(), 0);
        assert_eq!(limiter.tracked_maps(), (0, 0));

        let limiter = Arc::new(ConnectionLimiter::new(4, 1, 1).expect("limiter"));
        let a = limiter
            .try_acquire(Some(ip(1)), node(1))
            .expect("ip1 node1");
        assert!(matches!(
            limiter.try_acquire(Some(ip(1)), node(2)),
            Err(ConnectionDenial::PerIp)
        ));
        assert!(matches!(
            limiter.try_acquire(Some(ip(2)), node(1)),
            Err(ConnectionDenial::PerKey)
        ));
        let b = limiter
            .try_acquire(Some(ip(2)), node(2))
            .expect("ip2 node2");
        assert_eq!(limiter.in_use(), 2);
        drop(a);
        let a2 = limiter
            .try_acquire(Some(ip(1)), node(1))
            .expect("released ip1 node1");
        drop(b);
        drop(a2);
        assert_eq!(limiter.in_use(), 0);
        assert_eq!(limiter.tracked_maps(), (0, 0));

        // IPv4-mapped IPv6 shares the IPv4 per-IP bucket.
        let mapped_limiter = Arc::new(ConnectionLimiter::new(4, 1, 2).expect("limiter"));
        let _held = mapped_limiter
            .try_acquire(Some("::ffff:10.0.0.7".parse().expect("mapped")), node(1))
            .expect("first");
        assert!(matches!(
            mapped_limiter.try_acquire(Some(ip(7)), node(2)),
            Err(ConnectionDenial::PerIp)
        ));

        assert!(ConnectionLimiter::new(0, 1, 1).is_err());
        assert!(ConnectionLimiter::new(1, 0, 1).is_err());
        assert!(ConnectionLimiter::new(1, 1, 0).is_err());
    }
}
