//! Global and per-peer in-flight request limiter.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use tensornet_core::NodeId;

use crate::IrohError;

#[derive(Debug)]
struct LimiterState {
    total: usize,
    per_peer: BTreeMap<NodeId, usize>,
}

/// Caps concurrent in-flight requests globally and per remote peer.
#[derive(Debug)]
pub(crate) struct Limiter {
    state: Mutex<LimiterState>,
    max_global: usize,
    max_per_peer: usize,
}

impl Limiter {
    pub(crate) fn new(max_global: usize, max_per_peer: usize) -> Result<Self, IrohError> {
        if max_global == 0 || max_per_peer == 0 {
            return Err(IrohError::Config(
                "concurrency limits must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            state: Mutex::new(LimiterState {
                total: 0,
                per_peer: BTreeMap::new(),
            }),
            max_global,
            max_per_peer,
        })
    }

    /// Tries to reserve one in-flight slot for `peer` without waiting.
    pub(crate) fn try_acquire(self: &Arc<Self>, peer: NodeId) -> Option<Permit> {
        let mut state = lock(&self.state);
        if state.total >= self.max_global {
            return None;
        }
        let peer_count = state.per_peer.get(&peer).copied().unwrap_or(0);
        if peer_count >= self.max_per_peer {
            return None;
        }
        state.total += 1;
        *state.per_peer.entry(peer).or_insert(0) += 1;
        Some(Permit {
            limiter: Arc::clone(self),
            peer,
        })
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// RAII slot reservation; dropping it releases both counters.
#[derive(Debug)]
pub(crate) struct Permit {
    limiter: Arc<Limiter>,
    peer: NodeId,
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer(seed: u8) -> NodeId {
        NodeId::new([seed; 32])
    }

    #[test]
    fn enforces_global_and_per_peer_limits_and_releases_on_drop() {
        let limiter = Arc::new(Limiter::new(2, 1).expect("limiter"));
        let a = limiter.try_acquire(peer(1)).expect("first peer 1 slot");
        assert!(
            limiter.try_acquire(peer(1)).is_none(),
            "second concurrent request from same peer must be rejected"
        );
        let b = limiter
            .try_acquire(peer(2))
            .expect("peer 2 slot within global");
        assert!(
            limiter.try_acquire(peer(3)).is_none(),
            "global limit reached"
        );

        drop(a);
        let a_again = limiter.try_acquire(peer(1)).expect("slot released");
        assert!(limiter.try_acquire(peer(3)).is_none());
        drop(b);
        drop(a_again);
        assert!(limiter.try_acquire(peer(1)).is_some());
    }

    #[test]
    fn rejects_zero_limits() {
        assert!(Limiter::new(0, 1).is_err());
        assert!(Limiter::new(1, 0).is_err());
    }
}
