//! Global, per-IP and per-peer in-flight request limiter.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, MutexGuard};

use tensornet_core::NodeId;

use crate::IrohError;
use crate::abuse::normalize_ip;

#[derive(Debug)]
struct LimiterState {
    total: usize,
    per_peer: BTreeMap<NodeId, usize>,
    per_ip: BTreeMap<IpAddr, usize>,
}

/// Caps concurrent in-flight requests globally, per normalized IP and per
/// remote peer key.
#[derive(Debug)]
pub(crate) struct Limiter {
    state: Mutex<LimiterState>,
    max_global: usize,
    max_per_peer: usize,
    max_per_ip: usize,
}

impl Limiter {
    pub(crate) fn new(
        max_global: usize,
        max_per_peer: usize,
        max_per_ip: usize,
    ) -> Result<Self, IrohError> {
        if max_global == 0 || max_per_peer == 0 || max_per_ip == 0 {
            return Err(IrohError::Config(
                "concurrency limits must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            state: Mutex::new(LimiterState {
                total: 0,
                per_peer: BTreeMap::new(),
                per_ip: BTreeMap::new(),
            }),
            max_global,
            max_per_peer,
            max_per_ip,
        })
    }

    /// Tries to reserve one in-flight slot for `peer` and optional `ip`
    /// without waiting. Global is checked first, then per-IP, then per-peer.
    pub(crate) fn try_acquire(
        self: &Arc<Self>,
        peer: NodeId,
        ip: Option<IpAddr>,
    ) -> Option<Permit> {
        let ip = ip.map(normalize_ip);
        let mut state = lock(&self.state);
        if state.total >= self.max_global {
            return None;
        }
        if let Some(ip) = ip
            && state.per_ip.get(&ip).copied().unwrap_or(0) >= self.max_per_ip
        {
            return None;
        }
        let peer_count = state.per_peer.get(&peer).copied().unwrap_or(0);
        if peer_count >= self.max_per_peer {
            return None;
        }
        state.total += 1;
        *state.per_peer.entry(peer).or_insert(0) += 1;
        if let Some(ip) = ip {
            *state.per_ip.entry(ip).or_insert(0) += 1;
        }
        Some(Permit {
            limiter: Arc::clone(self),
            peer,
            ip,
        })
    }

    /// Current number of in-flight reservations (metrics gauge).
    pub(crate) fn in_use(&self) -> usize {
        lock(&self.state).total
    }

    #[cfg(test)]
    fn tracked_counts(&self) -> (usize, usize) {
        let state = lock(&self.state);
        (state.per_ip.len(), state.per_peer.len())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// RAII slot reservation; dropping it releases global, peer and IP counters.
#[derive(Debug)]
pub(crate) struct Permit {
    limiter: Arc<Limiter>,
    peer: NodeId,
    ip: Option<IpAddr>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        let mut state = lock(&self.limiter.state);
        state.total = state.total.saturating_sub(1);
        if let Some(count) = state.per_peer.get_mut(&self.peer) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.per_peer.remove(&self.peer);
            }
        }
        if let Some(ip) = self.ip
            && let Some(count) = state.per_ip.get_mut(&ip)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.per_ip.remove(&ip);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};

    fn peer(seed: u8) -> NodeId {
        NodeId::new([seed; 32])
    }

    fn ip(last: u8) -> Option<IpAddr> {
        Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, last)))
    }

    #[test]
    fn enforces_global_and_per_peer_limits_and_releases_on_drop() {
        let limiter = Arc::new(Limiter::new(2, 1, 2).expect("limiter"));
        let a = limiter
            .try_acquire(peer(1), ip(1))
            .expect("first peer 1 slot");
        assert!(
            limiter.try_acquire(peer(1), ip(1)).is_none(),
            "second concurrent request from same peer must be rejected"
        );
        let b = limiter
            .try_acquire(peer(2), ip(2))
            .expect("peer 2 slot within global");
        assert!(
            limiter.try_acquire(peer(3), ip(3)).is_none(),
            "global limit reached"
        );

        drop(a);
        let a_again = limiter.try_acquire(peer(1), ip(1)).expect("slot released");
        assert!(limiter.try_acquire(peer(3), ip(3)).is_none());
        drop(b);
        drop(a_again);
        assert!(limiter.try_acquire(peer(1), ip(1)).is_some());
    }

    #[test]
    fn enforces_per_ip_limit_with_headroom_for_other_ips() {
        let limiter = Arc::new(Limiter::new(4, 1, 1).expect("limiter"));
        let a = limiter
            .try_acquire(peer(1), ip(1))
            .expect("peer 1 from ip 1");
        assert!(
            limiter.try_acquire(peer(2), ip(1)).is_none(),
            "different key from same IP hits per-IP cap first"
        );
        let b = limiter
            .try_acquire(peer(3), ip(2))
            .expect("another IP still has global headroom");
        assert!(
            limiter.try_acquire(peer(1), ip(3)).is_none(),
            "per-peer cap still applies"
        );
        let c = limiter
            .try_acquire(peer(4), ip(3))
            .expect("third peer from third IP");
        assert_eq!(limiter.in_use(), 3);
        drop(a);
        assert_eq!(limiter.tracked_counts(), (2, 2));
        drop(b);
        drop(c);
        assert_eq!(limiter.in_use(), 0);
        assert_eq!(limiter.tracked_counts(), (0, 0));
    }

    #[test]
    fn enforces_global_cap() {
        let limiter = Arc::new(Limiter::new(2, 2, 2).expect("limiter"));
        let a = limiter.try_acquire(peer(1), ip(1)).expect("first");
        let b = limiter.try_acquire(peer(2), ip(2)).expect("second");
        assert!(limiter.try_acquire(peer(3), ip(3)).is_none());
        drop(a);
        assert!(limiter.try_acquire(peer(3), ip(3)).is_some());
        drop(b);
    }

    #[test]
    fn normalizes_ipv4_mapped_ipv6_for_per_ip_cap() {
        let limiter = Arc::new(Limiter::new(4, 2, 1).expect("limiter"));
        let mapped: IpAddr = "::ffff:10.0.0.9".parse().expect("mapped");
        let _first = limiter.try_acquire(peer(1), Some(mapped)).expect("first");
        assert!(limiter.try_acquire(peer(2), ip(9)).is_none());
    }

    #[test]
    fn rejects_zero_limits() {
        assert!(Limiter::new(0, 1, 1).is_err());
        assert!(Limiter::new(1, 0, 1).is_err());
        assert!(Limiter::new(1, 1, 0).is_err());
    }
}
