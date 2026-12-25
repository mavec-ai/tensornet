//! Bounded, freshness-aware directory state shared by clients and servers.
//!
//! [`DirectoryView`] is the transport-independent snapshot exchanged by the
//! directory protocol: signed node manifests plus signed self-revocations.
//! [`DirectoryCache`] enforces the M4-D freshness rules while accumulating
//! records from peers:
//!
//! - newer signed `issued_unix_ms` per node replaces older entries; older or
//!   equal-time losing records are rejected as stale (equal issue conflicts are
//!   resolved deterministically by keeping the lexicographically smaller
//!   signature);
//! - a valid self-revocation permanently blocks the node and removes its
//!   cached manifest; one canonical revocation per node is kept (smallest
//!   `(issued_unix_ms, signature)`);
//! - remote manifests and remote revocations are bounded to
//!   [`MAX_DIRECTORY_MANIFESTS`] and [`MAX_DIRECTORY_REVOCATIONS`] entries, with
//!   expired remote manifests pruned for capacity before refusing new entries.
//!   A cache may pin one local node id ([`DirectoryCache::pin_node`]): that
//!   node's own valid manifest and revocation are always retained even when the
//!   remote caches are full, so a running node can never be crowded out of
//!   refreshing its own manifest or observing its own revocation. Wire messages
//!   still carry at most 64 manifests/revocations (callers pack with the pinned
//!   own record required).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensornet_core::NodeId;

use crate::manifest::{ManifestError, NodeManifest, SignedNodeManifest};
use crate::revocation::{RevocationError, SignedRevocation};

/// Maximum manifests kept in one cache or exchanged in one v2 message.
pub const MAX_DIRECTORY_MANIFESTS: usize = 64;
/// Maximum revocations kept in one cache or exchanged in one v2 message.
pub const MAX_DIRECTORY_REVOCATIONS: usize = 64;

/// Signed manifests and revocations exchanged by the directory protocol.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryView {
    pub manifests: Vec<SignedNodeManifest>,
    pub revocations: Vec<SignedRevocation>,
}

impl DirectoryView {
    /// Returns the nodes validly revoked at `now_unix_ms`.
    #[must_use]
    pub fn verified_revoked_nodes_at(&self, now_unix_ms: u64) -> BTreeSet<NodeId> {
        self.revocations
            .iter()
            .filter(|revocation| revocation.verify_at(now_unix_ms).is_ok())
            .map(|revocation| revocation.revocation.node_id)
            .collect()
    }

    /// Verifies every manifest and revocation at `now_unix_ms` and returns
    /// valid [`NodeManifest`]s whose node is not validly revoked.
    ///
    /// Invalid records are ignored; manifests for validly revoked nodes are
    /// dropped even if the manifest itself verifies.
    #[must_use]
    pub fn verified_manifests_at(&self, now_unix_ms: u64) -> Vec<NodeManifest> {
        let revoked = self.verified_revoked_nodes_at(now_unix_ms);
        self.manifests
            .iter()
            .filter_map(|signed| {
                signed.verify_at(now_unix_ms).ok()?;
                if revoked.contains(&signed.manifest.node_id) {
                    None
                } else {
                    Some(signed.manifest.clone())
                }
            })
            .collect()
    }
}

/// Result of observing one record in a [`DirectoryCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObserveOutcome {
    /// New node/revocation accepted into the cache.
    Accepted,
    /// Replaced an older cached manifest or canonical revocation.
    Updated,
    /// Identical record already present.
    Unchanged,
    /// Older or equal-time losing record; cache unchanged.
    Stale,
    /// Manifest belongs to a revoked node; cache unchanged.
    Revoked,
    /// Cache is full for a new entry; cache unchanged (a valid revocation may
    /// still have removed a cached manifest for its subject).
    CapacityReached,
}

/// Bounded in-memory directory state with freshness and revocation rules.
#[derive(Clone, Debug, Default)]
pub struct DirectoryCache {
    manifests: BTreeMap<NodeId, SignedNodeManifest>,
    revocations: BTreeMap<NodeId, SignedRevocation>,
    pinned_node: Option<NodeId>,
}

impl DirectoryCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pins one local node id whose own valid manifest and revocation are
    /// retained even when the remote caches are full.
    ///
    /// The first pinned id wins: calling this again with a different id is
    /// ignored so at most one pinned manifest slot and one pinned revocation
    /// slot can ever exist and the cache stays bounded to
    /// `MAX_DIRECTORY_MANIFESTS + 1` / `MAX_DIRECTORY_REVOCATIONS + 1` entries.
    pub fn pin_node(&mut self, node_id: NodeId) {
        if self.pinned_node.is_none() {
            self.pinned_node = Some(node_id);
        }
    }

    fn remote_manifest_count(&self) -> usize {
        let pinned_present = self
            .pinned_node
            .is_some_and(|node| self.manifests.contains_key(&node));
        self.manifests
            .len()
            .saturating_sub(usize::from(pinned_present))
    }

    fn remote_revocation_count(&self) -> usize {
        let pinned_present = self
            .pinned_node
            .is_some_and(|node| self.revocations.contains_key(&node));
        self.revocations
            .len()
            .saturating_sub(usize::from(pinned_present))
    }

    /// Number of cached manifests (including a pinned own manifest and expired
    /// entries not yet pruned).
    #[must_use]
    pub fn manifest_count(&self) -> usize {
        self.manifests.len()
    }

    /// Number of cached revocations (including a pinned own revocation).
    #[must_use]
    pub fn revocation_count(&self) -> usize {
        self.revocations.len()
    }

    /// Whether `node` is validly revoked in this cache.
    #[must_use]
    pub fn is_revoked(&self, node: NodeId) -> bool {
        self.revocations.contains_key(&node)
    }

    /// Verifies and observes one signed manifest at `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] when the manifest is structurally invalid,
    /// expired/future-dated, or has a bad signature.
    pub fn observe_manifest(
        &mut self,
        manifest: SignedNodeManifest,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, ManifestError> {
        manifest.verify_at(now_unix_ms)?;
        let node_id = manifest.manifest.node_id;
        if self.revocations.contains_key(&node_id) {
            return Ok(ObserveOutcome::Revoked);
        }
        if let Some(existing) = self.manifests.get(&node_id) {
            if *existing == manifest {
                return Ok(ObserveOutcome::Unchanged);
            }
            let existing_issue = existing.manifest.issued_unix_ms;
            let incoming_issue = manifest.manifest.issued_unix_ms;
            if incoming_issue < existing_issue {
                return Ok(ObserveOutcome::Stale);
            }
            if incoming_issue == existing_issue {
                // Deterministic tie-break for same-issue equivocation: keep
                // the lexicographically smaller signature so merge order does
                // not matter.
                if manifest.signature < existing.signature {
                    self.manifests.insert(node_id, manifest);
                    return Ok(ObserveOutcome::Updated);
                }
                return Ok(ObserveOutcome::Stale);
            }
            self.manifests.insert(node_id, manifest);
            return Ok(ObserveOutcome::Updated);
        }
        let is_pinned = self.pinned_node == Some(node_id);
        if !is_pinned && self.remote_manifest_count() >= MAX_DIRECTORY_MANIFESTS {
            // Expired remote manifests can never be used again; prune them to
            // make room while keeping the pinned own manifest slot.
            // Note: under mixed TTLs, pruning drops the entry's issue floor too
            // (a longer-TTL older manifest could then be accepted); this
            // bounded-cache residual is documented in the threat model.
            let pinned = self.pinned_node;
            self.manifests.retain(|node, cached| {
                Some(*node) == pinned || cached.manifest.expires_unix_ms >= now_unix_ms
            });
            if self.remote_manifest_count() >= MAX_DIRECTORY_MANIFESTS {
                return Ok(ObserveOutcome::CapacityReached);
            }
        }
        self.manifests.insert(node_id, manifest);
        Ok(ObserveOutcome::Accepted)
    }

    /// Verifies and observes one signed self-revocation at `now_unix_ms`.
    ///
    /// A valid revocation removes any cached manifest for its subject. When
    /// the revocation cache is full for a new subject, any cached manifest for
    /// the subject is still removed and [`ObserveOutcome::CapacityReached`] is
    /// returned.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationError`] when the revocation is structurally
    /// invalid, future-dated, or has a bad signature.
    pub fn observe_revocation(
        &mut self,
        revocation: SignedRevocation,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, RevocationError> {
        revocation.verify_at(now_unix_ms)?;
        let node_id = revocation.revocation.node_id;
        if let Some(existing) = self.revocations.get(&node_id) {
            if *existing == revocation {
                return Ok(ObserveOutcome::Unchanged);
            }
            let existing_key = (
                existing.revocation.issued_unix_ms,
                existing.signature.as_slice(),
            );
            let incoming_key = (
                revocation.revocation.issued_unix_ms,
                revocation.signature.as_slice(),
            );
            if incoming_key < existing_key {
                self.revocations.insert(node_id, revocation);
                self.manifests.remove(&node_id);
                return Ok(ObserveOutcome::Updated);
            }
            return Ok(ObserveOutcome::Stale);
        }
        let is_pinned = self.pinned_node == Some(node_id);
        if !is_pinned && self.remote_revocation_count() >= MAX_DIRECTORY_REVOCATIONS {
            self.manifests.remove(&node_id);
            return Ok(ObserveOutcome::CapacityReached);
        }
        self.revocations.insert(node_id, revocation);
        self.manifests.remove(&node_id);
        Ok(ObserveOutcome::Accepted)
    }

    /// Applies all records in `view` at `now_unix_ms`: revocations first, then
    /// manifests. Invalid, stale, revoked, and capacity-limited records are
    /// ignored per record. A valid revocation that could not be stored because
    /// the revocation cache is full still blocks manifests for that subject
    /// within this merge.
    pub fn merge_records(&mut self, view: DirectoryView, now_unix_ms: u64) {
        let mut unstored_revocations: BTreeSet<NodeId> = BTreeSet::new();
        for revocation in view.revocations {
            let node_id = revocation.revocation.node_id;
            if matches!(
                self.observe_revocation(revocation, now_unix_ms),
                Ok(ObserveOutcome::CapacityReached)
            ) {
                unstored_revocations.insert(node_id);
            }
        }
        for manifest in view.manifests {
            if unstored_revocations.contains(&manifest.manifest.node_id) {
                continue;
            }
            let _ = self.observe_manifest(manifest, now_unix_ms);
        }
    }

    /// Cached manifests valid at `now_unix_ms` and not revoked, sorted by
    /// `NodeId` ascending.
    #[must_use]
    pub fn manifests_at(&self, now_unix_ms: u64) -> Vec<SignedNodeManifest> {
        self.manifests
            .values()
            .filter(|manifest| {
                manifest.verify_at(now_unix_ms).is_ok()
                    && !self.revocations.contains_key(&manifest.manifest.node_id)
            })
            .cloned()
            .collect()
    }

    /// Cached revocations, sorted by `NodeId` ascending.
    #[must_use]
    pub fn revocations(&self) -> Vec<SignedRevocation> {
        self.revocations.values().cloned().collect()
    }

    /// Snapshot of valid non-revoked manifests and all revocations at
    /// `now_unix_ms`.
    #[must_use]
    pub fn directory_view_at(&self, now_unix_ms: u64) -> DirectoryView {
        DirectoryView {
            manifests: self.manifests_at(now_unix_ms),
            revocations: self.revocations(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, codec};
    use tensornet_crypto::Identity;

    use crate::manifest::{DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1};
    use crate::revocation::{REVOCATION_SCHEMA_V1, Revocation, RevocationReason};

    const NOW: u64 = 1_800_000_000_000;

    fn device(memory_mb: u64) -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb,
            reserve_mb: memory_mb / 4,
        }
    }

    fn model() -> ModelProfile {
        ModelProfile {
            id: "echo".to_owned(),
            digest: [3u8; 32],
            layers: 4,
            weights_mb: 16,
            kv_kb_per_token: 1,
        }
    }

    fn manifest(identity: &Identity, issued_unix_ms: u64, memory_mb: u64) -> SignedNodeManifest {
        let body = NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device: device(memory_mb),
            models: vec![model()],
            engine_digest: [9u8; 32],
            issued_unix_ms,
            expires_unix_ms: issued_unix_ms + DEFAULT_MANIFEST_TTL_MS,
        };
        SignedNodeManifest::sign(identity, body).expect("sign manifest")
    }

    fn revocation(
        identity: &Identity,
        issued_unix_ms: u64,
        reason: RevocationReason,
    ) -> SignedRevocation {
        SignedRevocation::sign(
            identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms,
                reason,
            },
        )
        .expect("sign revocation")
    }

    #[test]
    fn manifest_freshness_accepts_newer_and_rejects_older() {
        let identity = Identity::from_seed([21u8; 32]);
        let old = manifest(&identity, NOW, 4_096);
        let new = manifest(&identity, NOW + 1_000, 8_192);
        let mut cache = DirectoryCache::new();
        assert_eq!(
            cache.observe_manifest(old.clone(), NOW).expect("old"),
            ObserveOutcome::Accepted
        );
        assert_eq!(
            cache.observe_manifest(old.clone(), NOW).expect("old again"),
            ObserveOutcome::Unchanged
        );
        assert_eq!(
            cache
                .observe_manifest(new.clone(), NOW + 1_000)
                .expect("new"),
            ObserveOutcome::Updated
        );
        assert_eq!(
            cache.observe_manifest(old, NOW + 1_000).expect("rollback"),
            ObserveOutcome::Stale
        );
        let listed = cache.manifests_at(NOW + 1_000);
        assert_eq!(listed, vec![new]);
    }

    #[test]
    fn equal_issue_equivocation_resolves_deterministically_both_orders() {
        let identity = Identity::from_seed([22u8; 32]);
        // Different signed bodies with the same issued timestamp.
        let a = manifest(&identity, NOW, 4_096);
        let b = manifest(&identity, NOW, 8_192);
        assert_eq!(
            a.manifest.issued_unix_ms, b.manifest.issued_unix_ms,
            "fixtures must share issued time"
        );
        assert_ne!(a.signature, b.signature);

        let expected = if a.signature < b.signature { &a } else { &b };
        let mut cache_ab = DirectoryCache::new();
        cache_ab
            .observe_manifest(a.clone(), NOW + 1_000)
            .expect("observe a");
        cache_ab
            .observe_manifest(b.clone(), NOW + 1_000)
            .expect("observe b");
        let mut cache_ba = DirectoryCache::new();
        cache_ba
            .observe_manifest(b.clone(), NOW + 1_000)
            .expect("observe b");
        cache_ba
            .observe_manifest(a.clone(), NOW + 1_000)
            .expect("observe a");
        assert_eq!(cache_ab.manifests_at(NOW + 1_000), vec![expected.clone()]);
        assert_eq!(cache_ba.manifests_at(NOW + 1_000), vec![expected.clone()]);
    }

    #[test]
    fn manifest_capacity_prunes_expired_and_then_rejects_new_nodes() {
        let now = NOW;
        let mut cache = DirectoryCache::new();
        for index in 0..MAX_DIRECTORY_MANIFESTS {
            let identity = Identity::from_seed([index as u8; 32]);
            let signed = manifest(&identity, now, 4_096);
            assert_eq!(
                cache.observe_manifest(signed, now).expect("insert"),
                ObserveOutcome::Accepted
            );
        }
        let extra = manifest(&Identity::from_seed([200u8; 32]), now, 4_096);
        assert_eq!(
            cache.observe_manifest(extra.clone(), now).expect("full"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS);

        // Advance beyond TTL: expired manifests are pruned for the new entry.
        let later = now + DEFAULT_MANIFEST_TTL_MS + 1;
        let fresh = manifest(&Identity::from_seed([200u8; 32]), later, 4_096);
        assert_eq!(
            cache.observe_manifest(fresh, later).expect("prune"),
            ObserveOutcome::Accepted
        );
        assert_eq!(cache.manifest_count(), 1);
        assert_eq!(cache.manifests_at(later).len(), 1);
        assert!(cache.manifests_at(now).is_empty());
    }

    #[test]
    fn revocation_removes_manifest_blocks_reinsertion_and_is_canonical() {
        let identity = Identity::from_seed([31u8; 32]);
        let manifest_old = manifest(&identity, NOW, 4_096);
        let manifest_new = manifest(&identity, NOW + 100, 8_192);
        let mut cache = DirectoryCache::new();
        cache
            .observe_manifest(manifest_old.clone(), NOW + 200)
            .expect("insert");
        let first_revocation = revocation(&identity, NOW + 300, RevocationReason::Retired);
        let second_revocation = revocation(&identity, NOW + 200, RevocationReason::Compromised);
        assert_eq!(
            cache
                .observe_revocation(first_revocation.clone(), NOW + 400)
                .expect("revoke"),
            ObserveOutcome::Accepted
        );
        assert!(cache.is_revoked(identity.node_id()));
        assert_eq!(cache.manifest_count(), 0);
        assert_eq!(
            cache
                .observe_manifest(manifest_new.clone(), NOW + 400)
                .expect("blocked"),
            ObserveOutcome::Revoked
        );
        // A second valid revocation is canonicalized deterministically by
        // smallest (issued, signature).
        let canonical = if second_revocation.revocation.issued_unix_ms
            < first_revocation.revocation.issued_unix_ms
        {
            second_revocation.clone()
        } else {
            first_revocation.clone()
        };
        cache
            .observe_revocation(second_revocation, NOW + 400)
            .expect("second revocation");
        assert_eq!(cache.revocations(), vec![canonical]);
        let repeat = cache
            .observe_revocation(first_revocation, NOW + 400)
            .expect("repeat");
        assert_eq!(repeat, ObserveOutcome::Stale);
    }

    #[test]
    fn equal_issue_revocation_tie_break_is_order_independent() {
        let identity = Identity::from_seed([33u8; 32]);
        let retired = revocation(&identity, NOW, RevocationReason::Retired);
        let compromised = revocation(&identity, NOW, RevocationReason::Compromised);
        assert_ne!(retired.signature, compromised.signature);
        let expected = if retired.signature < compromised.signature {
            retired.clone()
        } else {
            compromised.clone()
        };
        let loser = if expected == retired {
            compromised.clone()
        } else {
            retired.clone()
        };

        let mut cache_a = DirectoryCache::new();
        assert_eq!(
            cache_a
                .observe_revocation(retired.clone(), NOW)
                .expect("first"),
            ObserveOutcome::Accepted
        );
        let second = cache_a
            .observe_revocation(compromised.clone(), NOW)
            .expect("second");
        assert!(matches!(
            second,
            ObserveOutcome::Unchanged | ObserveOutcome::Updated | ObserveOutcome::Stale
        ));
        let mut cache_b = DirectoryCache::new();
        cache_b.observe_revocation(compromised, NOW).expect("first");
        cache_b.observe_revocation(retired, NOW).expect("second");
        assert_eq!(cache_a.revocations(), vec![expected.clone()]);
        assert_eq!(cache_b.revocations(), vec![expected]);
        assert_eq!(
            cache_a
                .observe_revocation(loser, NOW)
                .expect("observe loser"),
            ObserveOutcome::Stale
        );
    }

    #[test]
    fn snapshots_are_sorted_by_node_id() {
        let first = Identity::from_seed([241u8; 32]);
        let second = Identity::from_seed([242u8; 32]);
        let mut expected_ids = vec![first.node_id(), second.node_id()];
        expected_ids.sort();
        let mut manifests_cache = DirectoryCache::new();
        manifests_cache
            .observe_manifest(manifest(&second, NOW, 4_096), NOW)
            .expect("manifest second");
        manifests_cache
            .observe_manifest(manifest(&first, NOW, 4_096), NOW)
            .expect("manifest first");
        let manifest_ids: Vec<NodeId> = manifests_cache
            .manifests_at(NOW)
            .iter()
            .map(|signed| signed.manifest.node_id)
            .collect();
        assert_eq!(manifest_ids, expected_ids);

        let mut revocations_cache = DirectoryCache::new();
        revocations_cache
            .observe_revocation(revocation(&second, NOW, RevocationReason::Retired), NOW)
            .expect("revocation second");
        revocations_cache
            .observe_revocation(revocation(&first, NOW, RevocationReason::Retired), NOW)
            .expect("revocation first");
        let revocation_ids: Vec<NodeId> = revocations_cache
            .revocations()
            .iter()
            .map(|signed| signed.revocation.node_id)
            .collect();
        assert_eq!(revocation_ids, expected_ids);
        let view = revocations_cache.directory_view_at(NOW);
        assert!(view.manifests.is_empty());
        assert_eq!(
            view.revocations
                .iter()
                .map(|signed| signed.revocation.node_id)
                .collect::<Vec<_>>(),
            expected_ids
        );
    }

    #[test]
    fn pinned_own_revocation_survives_full_revocation_cache() {
        let pinned_identity = Identity::from_seed([200u8; 32]);
        let pinned_id = pinned_identity.node_id();
        let mut cache = DirectoryCache::new();
        cache.pin_node(pinned_id);
        // Build 64 distinct remote identities using a single varying byte.
        for index in 0..MAX_DIRECTORY_REVOCATIONS {
            let mut seed = [0u8; 32];
            seed[0] = u8::try_from(index).expect("index");
            let identity = Identity::from_seed(seed);
            assert_eq!(
                cache
                    .observe_revocation(revocation(&identity, NOW, RevocationReason::Retired), NOW,)
                    .expect("remote revocation"),
                ObserveOutcome::Accepted
            );
        }
        assert_eq!(cache.revocation_count(), MAX_DIRECTORY_REVOCATIONS);

        let pinned_manifest = manifest(&pinned_identity, NOW, 4_096);
        let pinned_revocation = revocation(&pinned_identity, NOW, RevocationReason::Compromised);
        cache.merge_records(
            DirectoryView {
                manifests: vec![pinned_manifest],
                revocations: vec![pinned_revocation.clone()],
            },
            NOW,
        );
        assert!(
            cache.is_revoked(pinned_id),
            "own revocation must be retained"
        );
        assert_eq!(cache.manifest_count(), 0);
        assert_eq!(
            cache.revocation_count(),
            MAX_DIRECTORY_REVOCATIONS + 1,
            "pinned own revocation is kept outside the remote cap"
        );
        assert!(cache.revocations().contains(&pinned_revocation));

        // The remote cap still rejects another new remote subject.
        let extra = Identity::from_seed([201u8; 32]);
        assert_eq!(
            cache
                .observe_revocation(revocation(&extra, NOW, RevocationReason::Retired), NOW)
                .expect("remote full"),
            ObserveOutcome::CapacityReached
        );

        // Re-pinning a different id is ignored: the original pinned slot stays
        // and the new id is treated as a normal remote subject (rejected at
        // capacity), so a cache can never exceed 64 remote + 1 pinned entries.
        let replacement_identity = Identity::from_seed([202u8; 32]);
        cache.pin_node(replacement_identity.node_id());
        assert_eq!(
            cache
                .observe_revocation(
                    revocation(&replacement_identity, NOW, RevocationReason::Retired),
                    NOW,
                )
                .expect("repin must not add a second pinned slot"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.revocation_count(), MAX_DIRECTORY_REVOCATIONS + 1);
        assert!(cache.is_revoked(pinned_id));
        assert!(!cache.is_revoked(replacement_identity.node_id()));
    }

    #[test]
    fn pinned_own_manifest_survives_full_remote_manifest_cache() {
        let pinned_identity = Identity::from_seed([220u8; 32]);
        let pinned_id = pinned_identity.node_id();
        let mut cache = DirectoryCache::new();
        cache.pin_node(pinned_id);
        // Insert the own manifest, let it expire, then let a hostile peer fill
        // the remote manifest cache. Pruning must not evict the pinned slot.
        let own_initial = manifest(&pinned_identity, NOW, 4_096);
        assert_eq!(
            cache
                .observe_manifest(own_initial, NOW)
                .expect("own initial manifest"),
            ObserveOutcome::Accepted
        );
        let later = NOW + DEFAULT_MANIFEST_TTL_MS + 1;
        for index in 1..=u8::try_from(MAX_DIRECTORY_MANIFESTS).expect("fits") {
            let remote = Identity::from_seed([index; 32]);
            assert_eq!(
                cache
                    .observe_manifest(manifest(&remote, later, 4_096), later)
                    .expect("remote manifest"),
                ObserveOutcome::Accepted
            );
        }
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS + 1);
        // Incoming remote traffic at capacity prunes expired *remote* entries
        // only: the expired pinned manifest must survive the prune pass, so
        // the cache still holds 65 entries afterwards.
        let extra = Identity::from_seed([221u8; 32]);
        assert_eq!(
            cache
                .observe_manifest(manifest(&extra, later, 4_096), later)
                .expect("extra remote"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(
            cache.manifest_count(),
            MAX_DIRECTORY_MANIFESTS + 1,
            "expired pinned manifest must not be pruned under capacity pressure"
        );

        // Refreshing the own source manifest replaces the expired pinned entry
        // even though the remote manifest cache is full.
        let own_refreshed = manifest(&pinned_identity, later, 4_096);
        assert_eq!(
            cache
                .observe_manifest(own_refreshed.clone(), later)
                .expect("own refresh"),
            ObserveOutcome::Updated
        );
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS + 1);
        assert!(cache.manifests_at(later).contains(&own_refreshed));

        // Re-pinning a different identity does not open a second pinned slot.
        let replacement = Identity::from_seed([222u8; 32]);
        cache.pin_node(replacement.node_id());
        assert_eq!(
            cache
                .observe_manifest(manifest(&replacement, later, 4_096), later)
                .expect("re-pin cannot add a second pinned manifest"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS + 1);
    }

    #[test]
    fn pinned_manifest_can_be_inserted_when_remote_cache_is_full() {
        let pinned_identity = Identity::from_seed([223u8; 32]);
        let pinned_id = pinned_identity.node_id();
        let mut cache = DirectoryCache::new();
        cache.pin_node(pinned_id);
        for index in 1..=u8::try_from(MAX_DIRECTORY_MANIFESTS).expect("fits") {
            let remote = Identity::from_seed([index; 32]);
            assert_eq!(
                cache
                    .observe_manifest(manifest(&remote, NOW, 4_096), NOW)
                    .expect("remote manifest"),
                ObserveOutcome::Accepted
            );
        }
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS);
        let own = manifest(&pinned_identity, NOW, 4_096);
        assert_eq!(
            cache
                .observe_manifest(own.clone(), NOW)
                .expect("pinned insert at capacity"),
            ObserveOutcome::Accepted
        );
        assert_eq!(cache.manifest_count(), MAX_DIRECTORY_MANIFESTS + 1);
        assert!(cache.manifests_at(NOW).contains(&own));
        let extra = Identity::from_seed([224u8; 32]);
        assert_eq!(
            cache
                .observe_manifest(manifest(&extra, NOW, 4_096), NOW)
                .expect("remote subject at capacity"),
            ObserveOutcome::CapacityReached
        );
    }

    #[test]
    fn expired_manifest_is_filtered_without_being_pruned() {
        let identity = Identity::from_seed([43u8; 32]);
        let mut cache = DirectoryCache::new();
        cache
            .observe_manifest(manifest(&identity, NOW, 4_096), NOW)
            .expect("insert");
        let later = NOW + DEFAULT_MANIFEST_TTL_MS + 1;
        assert!(cache.manifests_at(later).is_empty());
        assert!(cache.directory_view_at(later).manifests.is_empty());
        assert_eq!(
            cache.manifest_count(),
            1,
            "no capacity pressure means the entry is kept, only filtered"
        );
    }

    #[test]
    fn invalid_revocations_are_rejected_and_do_not_unrevoke() {
        let identity = Identity::from_seed([32u8; 32]);
        let mut cache = DirectoryCache::new();
        cache
            .observe_manifest(manifest(&identity, NOW, 4_096), NOW)
            .expect("insert");
        let valid = revocation(&identity, NOW, RevocationReason::Retired);
        let mut tampered = valid.clone();
        tampered.revocation.reason = RevocationReason::Compromised;
        assert!(matches!(
            cache.observe_revocation(tampered, NOW),
            Err(RevocationError::InvalidSignature)
        ));
        assert!(!cache.is_revoked(identity.node_id()));
        assert_eq!(cache.manifest_count(), 1);

        let mut future_body = valid.revocation.clone();
        future_body.issued_unix_ms = NOW + crate::revocation::MAX_REVOCATION_CLOCK_SKEW_MS + 1;
        let future = SignedRevocation::sign(&identity, future_body).expect("sign future");
        assert!(matches!(
            cache.observe_revocation(future, NOW),
            Err(RevocationError::NotYetValid { .. })
        ));
        assert_eq!(cache.manifest_count(), 1);
    }

    #[test]
    fn full_revocation_cache_blocks_same_merge_resurrection_and_reports_capacity() {
        let mut cache = DirectoryCache::new();
        for index in 0..MAX_DIRECTORY_REVOCATIONS {
            let identity = Identity::from_seed([index as u8; 32]);
            let signed = revocation(&identity, NOW, RevocationReason::Retired);
            assert_eq!(
                cache.observe_revocation(signed, NOW).expect("insert"),
                ObserveOutcome::Accepted
            );
        }
        let target = Identity::from_seed([201u8; 32]);
        let target_manifest = manifest(&target, NOW, 4_096);
        assert_eq!(
            cache
                .observe_manifest(target_manifest.clone(), NOW)
                .expect("insert target"),
            ObserveOutcome::Accepted
        );
        let target_revocation = revocation(&target, NOW, RevocationReason::Compromised);
        assert_eq!(
            cache
                .observe_revocation(target_revocation.clone(), NOW)
                .expect("full"),
            ObserveOutcome::CapacityReached
        );
        assert_eq!(cache.manifest_count(), 0, "cached manifest still removed");
        assert!(!cache.is_revoked(target.node_id()));

        // Same-merge offer of manifest + valid unstored revocation must not
        // resurrect the manifest within the merge.
        cache.merge_records(
            DirectoryView {
                manifests: vec![target_manifest],
                revocations: vec![target_revocation],
            },
            NOW,
        );
        assert_eq!(cache.manifest_count(), 0);
        assert_eq!(cache.revocation_count(), MAX_DIRECTORY_REVOCATIONS);
    }

    #[test]
    fn merge_records_applies_revocations_before_manifests_and_verifies_view() {
        let revoked_identity = Identity::from_seed([41u8; 32]);
        let good_identity = Identity::from_seed([42u8; 32]);
        let revoked_manifest = manifest(&revoked_identity, NOW, 4_096);
        let good_manifest = manifest(&good_identity, NOW, 4_096);
        let revocation = revocation(&revoked_identity, NOW, RevocationReason::Retired);
        let mut cache = DirectoryCache::new();
        cache.merge_records(
            DirectoryView {
                manifests: vec![revoked_manifest.clone(), good_manifest.clone()],
                revocations: vec![revocation.clone()],
            },
            NOW,
        );
        assert_eq!(cache.manifests_at(NOW), vec![good_manifest.clone()]);
        assert_eq!(cache.revocations(), vec![revocation.clone()]);

        let mut tampered = good_manifest.clone();
        tampered.manifest.engine_digest[0] ^= 0xff;
        let view = DirectoryView {
            manifests: vec![
                revoked_manifest,
                good_manifest.clone(),
                manifest(&Identity::from_seed([43u8; 32]), NOW + 10, 4_096),
                tampered,
            ],
            revocations: vec![
                revocation,
                // Invalid revocation for the good node must not revoke it.
                {
                    let mut bad = revocation_of(&good_identity);
                    bad.signature[0] ^= 0xff;
                    bad
                },
            ],
        };
        let verified = view.verified_manifests_at(NOW + 10);
        let ids: Vec<NodeId> = verified.iter().map(|m| m.node_id).collect();
        assert!(ids.contains(&good_identity.node_id()));
        assert!(ids.contains(&Identity::from_seed([43u8; 32]).node_id()));
        assert!(!ids.contains(&revoked_identity.node_id()));
        assert_eq!(verified.len(), 2);
    }

    fn revocation_of(identity: &Identity) -> SignedRevocation {
        revocation(identity, NOW, RevocationReason::Retired)
    }

    #[test]
    fn cache_view_roundtrips_through_codec() {
        let identity = Identity::from_seed([51u8; 32]);
        let mut cache = DirectoryCache::new();
        cache
            .observe_manifest(manifest(&identity, NOW, 4_096), NOW)
            .expect("insert");
        let view = cache.directory_view_at(NOW);
        let bytes = codec::encode(&view).expect("encode");
        let decoded: DirectoryView = codec::decode(&bytes).expect("decode");
        assert_eq!(decoded, view);
    }
}
