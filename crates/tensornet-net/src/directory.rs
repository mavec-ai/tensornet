//! Bounded, freshness-aware directory state shared by clients and servers.
//!
//! [`DirectoryView`] is the transport-independent snapshot exchanged by the
//! directory protocol: signed node manifests plus signed self-revocations.
//! [`DirectoryCache`] enforces the M4-D freshness rules while accumulating
//! records from peers and can optionally persist a validated snapshot through
//! a [`tensornet_store::Store`] (M6-B):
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
//! - when attached to a store, every state change is persisted atomically
//!   before it is acknowledged; a pre-rename persistence failure rolls the
//!   in-memory change back. `Clone` produces a detached in-memory snapshot so
//!   clones cannot bypass the store's single-snapshot claim.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_store::{ClaimGuard, Store, StoreError};

use crate::manifest::{
    MAX_MANIFEST_CLOCK_SKEW_MS, ManifestError, NodeManifest, SignedNodeManifest, unix_ms_now,
};
use crate::revocation::{RevocationError, SignedRevocation};

/// Maximum manifests kept in one cache or exchanged in one v2 message.
pub const MAX_DIRECTORY_MANIFESTS: usize = 64;
/// Maximum revocations kept in one cache or exchanged in one v2 message.
pub const MAX_DIRECTORY_REVOCATIONS: usize = 64;
/// Schema version of a persisted directory cache snapshot payload.
pub const DIRECTORY_CACHE_SCHEMA_V1: u16 = 1;
/// Maximum directory snapshot payload size accepted on load.
pub const MAX_DIRECTORY_SNAPSHOT_BYTES: usize = 32 * 1024 * 1024;

const DIRECTORY_SNAPSHOT_FILE: &str = "directory.snapshot";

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

/// Serializable directory cache state persisted as a snapshot payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryCacheState {
    pub schema: u16,
    pub pinned_node: Option<NodeId>,
    pub manifests: Vec<SignedNodeManifest>,
    pub revocations: Vec<SignedRevocation>,
}

/// Errors from directory cache persistence/restore.
#[derive(Debug, thiserror::Error)]
pub enum DirectoryCacheError {
    #[error("directory store error: {0}")]
    Store(#[from] StoreError),
    #[error("manifest error: {0}")]
    Manifest(#[from] ManifestError),
    #[error("revocation error: {0}")]
    Revocation(#[from] RevocationError),
    #[error("invalid directory cache state: {0}")]
    InvalidState(String),
    #[error("directory cache encoding failed: {0}")]
    Encode(String),
}

/// Bounded directory state with freshness, revocation, and optional persistence.
#[derive(Default)]
pub struct DirectoryCache {
    manifests: BTreeMap<NodeId, SignedNodeManifest>,
    revocations: BTreeMap<NodeId, SignedRevocation>,
    pinned_node: Option<NodeId>,
    store: Option<Arc<Store>>,
    claim: Option<Arc<ClaimGuard>>,
}

impl Clone for DirectoryCache {
    fn clone(&self) -> Self {
        Self {
            manifests: self.manifests.clone(),
            revocations: self.revocations.clone(),
            pinned_node: self.pinned_node,
            store: None,
            claim: None,
        }
    }
}

impl fmt::Debug for DirectoryCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DirectoryCache")
            .field("manifests", &self.manifests.len())
            .field("revocations", &self.revocations.len())
            .field("pinned_node", &self.pinned_node)
            .field("store", &self.store.as_ref().map(|store| store.path()))
            .finish()
    }
}

impl DirectoryCache {
    /// Creates an empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn clone_attached(&self) -> Self {
        Self {
            manifests: self.manifests.clone(),
            revocations: self.revocations.clone(),
            pinned_node: self.pinned_node,
            store: self.store.clone(),
            claim: self.claim.clone(),
        }
    }

    fn state_changed(&self, before: &Self) -> bool {
        self.manifests != before.manifests
            || self.revocations != before.revocations
            || self.pinned_node != before.pinned_node
    }

    /// Pins one local node id whose own valid manifest and revocation are
    /// retained even when the remote caches are full.
    ///
    /// The first pinned id wins: calling this again with a different id is
    /// ignored so at most one pinned manifest slot and one pinned revocation
    /// slot can ever exist and the cache stays bounded to
    /// `MAX_DIRECTORY_MANIFESTS + 1` / `MAX_DIRECTORY_REVOCATIONS + 1` entries.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] if persisting the pin fails.
    pub fn pin_node(&mut self, node_id: NodeId) -> Result<(), DirectoryCacheError> {
        if self.pinned_node.is_some() {
            return Ok(());
        }
        let before = self.clone_attached();
        self.pinned_node = Some(node_id);
        if let Err(error) = self.persist() {
            *self = before;
            return Err(error);
        }
        Ok(())
    }

    /// Pinned local node id, if any.
    #[must_use]
    pub const fn pinned_node(&self) -> Option<NodeId> {
        self.pinned_node
    }

    /// Cached signed manifest for `node_id`, if present (including expired).
    #[must_use]
    pub fn cached_manifest(&self, node_id: NodeId) -> Option<&SignedNodeManifest> {
        self.manifests.get(&node_id)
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

    /// Serializable snapshot of the cache state.
    #[must_use]
    pub fn snapshot_state(&self) -> DirectoryCacheState {
        DirectoryCacheState {
            schema: DIRECTORY_CACHE_SCHEMA_V1,
            pinned_node: self.pinned_node,
            manifests: self.manifests.values().cloned().collect(),
            revocations: self.revocations.values().cloned().collect(),
        }
    }

    /// Validates and restores a cache from a persisted state.
    ///
    /// Expired manifests are retained as freshness floors; future-dated
    /// manifests/revocations beyond clock skew are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] for invalid schema, counts, signatures,
    /// timestamps, or revoked-manifest invariants.
    pub fn from_state(
        state: DirectoryCacheState,
        now_unix_ms: u64,
    ) -> Result<Self, DirectoryCacheError> {
        if state.schema != DIRECTORY_CACHE_SCHEMA_V1 {
            return Err(DirectoryCacheError::InvalidState(format!(
                "unsupported directory cache schema {}",
                state.schema
            )));
        }
        if state.manifests.len() > MAX_DIRECTORY_MANIFESTS + 1 {
            return Err(DirectoryCacheError::InvalidState(format!(
                "directory cache has {} manifests (max {})",
                state.manifests.len(),
                MAX_DIRECTORY_MANIFESTS + 1
            )));
        }
        if state.revocations.len() > MAX_DIRECTORY_REVOCATIONS + 1 {
            return Err(DirectoryCacheError::InvalidState(format!(
                "directory cache has {} revocations (max {})",
                state.revocations.len(),
                MAX_DIRECTORY_REVOCATIONS + 1
            )));
        }
        let mut manifests = BTreeMap::new();
        for manifest in state.manifests {
            manifest.verify_signature()?;
            if manifest.manifest.issued_unix_ms
                > now_unix_ms.saturating_add(MAX_MANIFEST_CLOCK_SKEW_MS)
            {
                return Err(ManifestError::NotYetValid {
                    now: now_unix_ms,
                    issued: manifest.manifest.issued_unix_ms,
                }
                .into());
            }
            let node_id = manifest.manifest.node_id;
            if manifests.insert(node_id, manifest).is_some() {
                return Err(DirectoryCacheError::InvalidState(format!(
                    "duplicate manifest for node {node_id}"
                )));
            }
        }
        let mut revocations = BTreeMap::new();
        for revocation in state.revocations {
            revocation.verify_at(now_unix_ms)?;
            let node_id = revocation.revocation.node_id;
            if revocations.insert(node_id, revocation).is_some() {
                return Err(DirectoryCacheError::InvalidState(format!(
                    "duplicate revocation for node {node_id}"
                )));
            }
        }
        for node_id in manifests.keys() {
            if revocations.contains_key(node_id) {
                return Err(DirectoryCacheError::InvalidState(format!(
                    "node {node_id} has both a cached manifest and a revocation"
                )));
            }
        }
        let pinned_node = state.pinned_node;
        let pinned_manifest_present = pinned_node.is_some_and(|node| manifests.contains_key(&node));
        let remote_manifests = manifests
            .len()
            .saturating_sub(usize::from(pinned_manifest_present));
        if remote_manifests > MAX_DIRECTORY_MANIFESTS {
            return Err(DirectoryCacheError::InvalidState(format!(
                "directory cache has {remote_manifests} remote manifests (max {MAX_DIRECTORY_MANIFESTS})"
            )));
        }
        let pinned_revocation_present =
            pinned_node.is_some_and(|node| revocations.contains_key(&node));
        let remote_revocations = revocations
            .len()
            .saturating_sub(usize::from(pinned_revocation_present));
        if remote_revocations > MAX_DIRECTORY_REVOCATIONS {
            return Err(DirectoryCacheError::InvalidState(format!(
                "directory cache has {remote_revocations} remote revocations (max {MAX_DIRECTORY_REVOCATIONS})"
            )));
        }
        Ok(Self {
            manifests,
            revocations,
            pinned_node,
            store: None,
            claim: None,
        })
    }

    /// Loads a persisted directory cache from `store`, or an empty attached
    /// cache when no snapshot exists.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] for corrupt snapshots, claim conflicts,
    /// or store I/O errors.
    pub fn load(store: Arc<Store>, now_unix_ms: u64) -> Result<Self, DirectoryCacheError> {
        let claim = store.claim(DIRECTORY_SNAPSHOT_FILE)?;
        let snapshot =
            store.read_snapshot(DIRECTORY_SNAPSHOT_FILE, MAX_DIRECTORY_SNAPSHOT_BYTES)?;
        let mut cache = match snapshot {
            Some(data) => {
                let state: DirectoryCacheState = codec::decode(&data.payload).map_err(|err| {
                    DirectoryCacheError::InvalidState(format!(
                        "directory snapshot decode failed: {err}"
                    ))
                })?;
                Self::from_state(state, now_unix_ms)?
            }
            None => Self::new(),
        };
        cache.store = Some(store);
        cache.claim = Some(Arc::new(claim));
        Ok(cache)
    }

    /// Attaches `store` to this cache, claiming `directory.snapshot`.
    ///
    /// If a snapshot already exists it must validate and equal this cache's
    /// state; an in-memory cache never overwrites existing persisted state.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] for claim conflicts, existing-snapshot
    /// mismatches, or persistence failures.
    pub fn attach_store(&mut self, store: Arc<Store>) -> Result<(), DirectoryCacheError> {
        let now_unix_ms = unix_ms_now()?;
        if let Some(existing) = &self.store {
            if Arc::ptr_eq(existing, &store) {
                return Ok(());
            }
            return Err(DirectoryCacheError::InvalidState(
                "directory cache is already attached to a different store".to_owned(),
            ));
        }
        let claim = match store.claim(DIRECTORY_SNAPSHOT_FILE) {
            Ok(claim) => claim,
            Err(StoreError::AlreadyClaimed(name)) => {
                return Err(DirectoryCacheError::InvalidState(format!(
                    "directory snapshot already attached: {name}"
                )));
            }
            Err(error) => return Err(DirectoryCacheError::Store(error)),
        };
        let existing_snapshot =
            store.read_snapshot(DIRECTORY_SNAPSHOT_FILE, MAX_DIRECTORY_SNAPSHOT_BYTES)?;
        if let Some(data) = existing_snapshot {
            let state: DirectoryCacheState = codec::decode(&data.payload).map_err(|err| {
                DirectoryCacheError::InvalidState(format!(
                    "directory snapshot decode failed: {err}"
                ))
            })?;
            let existing = Self::from_state(state, now_unix_ms)?;
            if existing.snapshot_state() != self.snapshot_state() {
                return Err(DirectoryCacheError::InvalidState(
                    "directory snapshot already exists; load it instead of attaching an in-memory cache"
                        .to_owned(),
                ));
            }
            self.store = Some(store);
            self.claim = Some(Arc::new(claim));
            return Ok(());
        }
        self.store = Some(store);
        self.claim = Some(Arc::new(claim));
        let non_empty = !self.manifests.is_empty()
            || !self.revocations.is_empty()
            || self.pinned_node.is_some();
        if non_empty && let Err(error) = self.persist() {
            self.store = None;
            self.claim = None;
            return Err(error);
        }
        Ok(())
    }

    /// Persists the current state to the attached store, if any.
    ///
    /// Refuses to write a snapshot larger than [`MAX_DIRECTORY_SNAPSHOT_BYTES`]
    /// so an attached cache can never persist state that restart rejects.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] for encoding, snapshot-size, or store
    /// errors.
    pub fn persist(&self) -> Result<(), DirectoryCacheError> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let state = self.snapshot_state();
        let bytes =
            codec::encode(&state).map_err(|err| DirectoryCacheError::Encode(err.to_string()))?;
        if bytes.len() > MAX_DIRECTORY_SNAPSHOT_BYTES {
            return Err(DirectoryCacheError::Encode(format!(
                "directory snapshot exceeds {MAX_DIRECTORY_SNAPSHOT_BYTES} bytes"
            )));
        }
        store.write_snapshot(DIRECTORY_SNAPSHOT_FILE, 0, 0, &bytes)?;
        Ok(())
    }

    fn observe_manifest_inner(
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

    /// Verifies and observes one signed manifest at `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] when the manifest is structurally invalid,
    /// expired/future-dated, has a bad signature, or persistence fails.
    pub fn observe_manifest(
        &mut self,
        manifest: SignedNodeManifest,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, ManifestError> {
        let before = self.clone_attached();
        let outcome = self.observe_manifest_inner(manifest, now_unix_ms)?;
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(ManifestError::Persistence(error.to_string()));
        }
        Ok(outcome)
    }

    fn observe_revocation_inner(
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

    /// Verifies and observes one signed self-revocation at `now_unix_ms`.
    ///
    /// # Errors
    ///
    /// Returns [`RevocationError`] when the revocation is structurally
    /// invalid, future-dated, has a bad signature, or persistence fails.
    pub fn observe_revocation(
        &mut self,
        revocation: SignedRevocation,
        now_unix_ms: u64,
    ) -> Result<ObserveOutcome, RevocationError> {
        let before = self.clone_attached();
        let outcome = self.observe_revocation_inner(revocation, now_unix_ms)?;
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(RevocationError::Persistence(error.to_string()));
        }
        Ok(outcome)
    }

    /// Applies all records in `view` at `now_unix_ms`: revocations first, then
    /// manifests. Invalid, stale, revoked, and capacity-limited records are
    /// ignored per record. A valid revocation that could not be stored because
    /// the revocation cache is full still blocks manifests for that subject
    /// within this merge.
    ///
    /// # Errors
    ///
    /// Returns [`DirectoryCacheError`] if persisting the merged state fails.
    pub fn merge_records(
        &mut self,
        view: DirectoryView,
        now_unix_ms: u64,
    ) -> Result<(), DirectoryCacheError> {
        let before = self.clone_attached();
        let mut unstored_revocations: BTreeSet<NodeId> = BTreeSet::new();
        for revocation in view.revocations {
            let node_id = revocation.revocation.node_id;
            if matches!(
                self.observe_revocation_inner(revocation, now_unix_ms),
                Ok(ObserveOutcome::CapacityReached)
            ) {
                unstored_revocations.insert(node_id);
            }
        }
        for manifest in view.manifests {
            if unstored_revocations.contains(&manifest.manifest.node_id) {
                continue;
            }
            let _ = self.observe_manifest_inner(manifest, now_unix_ms);
        }
        if self.state_changed(&before)
            && let Err(error) = self.persist()
        {
            *self = before;
            return Err(error);
        }
        Ok(())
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
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use tensornet_core::{DeviceKind, DeviceProfile, ModelProfile, codec};
    use tensornet_crypto::Identity;
    use tensornet_store::Store;

    use crate::manifest::{DEFAULT_MANIFEST_TTL_MS, MANIFEST_SCHEMA_V1};
    use crate::revocation::{REVOCATION_SCHEMA_V1, Revocation, RevocationReason};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tensornet-directory-persist-{}-{}-{}",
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

    fn write_private(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("write");
        fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod");
    }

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

    fn oversized_models() -> Vec<ModelProfile> {
        (0..380_000u32)
            .map(|index| ModelProfile {
                id: format!("{index:064}"),
                digest: [3u8; 32],
                layers: 4,
                weights_mb: 16,
                kv_kb_per_token: 1,
            })
            .collect()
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
        cache.pin_node(pinned_id).expect("pin");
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
        cache
            .merge_records(
                DirectoryView {
                    manifests: vec![pinned_manifest],
                    revocations: vec![pinned_revocation.clone()],
                },
                NOW,
            )
            .expect("merge");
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
        cache.pin_node(replacement_identity.node_id()).expect("pin");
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
        cache.pin_node(pinned_id).expect("pin");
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
        cache.pin_node(replacement.node_id()).expect("pin");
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
        cache.pin_node(pinned_id).expect("pin");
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
        cache
            .merge_records(
                DirectoryView {
                    manifests: vec![target_manifest],
                    revocations: vec![target_revocation],
                },
                NOW,
            )
            .expect("merge");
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
        cache
            .merge_records(
                DirectoryView {
                    manifests: vec![revoked_manifest.clone(), good_manifest.clone()],
                    revocations: vec![revocation.clone()],
                },
                NOW,
            )
            .expect("merge");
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
    #[test]
    fn directory_cache_snapshot_roundtrips_and_preserves_floor() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = unix_ms_now().expect("clock");
        let pinned = Identity::from_seed([230u8; 32]);
        let remote = Identity::from_seed([231u8; 32]);
        let revoked = Identity::from_seed([232u8; 32]);
        let mut cache = DirectoryCache::load(Arc::clone(&store), base).expect("load empty");
        cache.pin_node(pinned.node_id()).expect("pin");
        cache
            .observe_manifest(manifest(&pinned, base, 4_096), base)
            .expect("own manifest");
        cache
            .observe_manifest(manifest(&remote, base, 4_096), base)
            .expect("remote manifest");
        cache
            .observe_revocation(revocation(&revoked, base, RevocationReason::Retired), base)
            .expect("revocation");
        let expected = cache.snapshot_state();
        drop(cache);

        // Reopen at issue time: freshness floor rejects a rollback.
        let mut cache = DirectoryCache::load(Arc::clone(&store), base).expect("reload");
        assert_eq!(cache.snapshot_state(), expected);
        assert_eq!(cache.pinned_node(), Some(pinned.node_id()));
        assert!(cache.is_revoked(revoked.node_id()));
        let older = manifest(&remote, base - 1_000, 4_096);
        assert_eq!(
            cache.observe_manifest(older, base).expect("stale"),
            ObserveOutcome::Stale
        );
        assert_eq!(
            cache
                .observe_manifest(manifest(&revoked, base, 4_096), base)
                .expect("revoked"),
            ObserveOutcome::Revoked
        );
        drop(cache);

        // Reopen after TTL expiry: expired manifest is retained as a floor and
        // filtered from active views.
        let later = base + DEFAULT_MANIFEST_TTL_MS + 1;
        let cache = DirectoryCache::load(Arc::clone(&store), later).expect("reload later");
        assert_eq!(cache.snapshot_state(), expected);
        assert!(cache.cached_manifest(remote.node_id()).is_some());
        assert!(
            cache
                .manifests_at(later)
                .iter()
                .all(|signed| signed.manifest.node_id != remote.node_id())
        );
    }

    #[test]
    fn directory_cache_restore_rejects_invalid_states() {
        let valid = DirectoryCacheState {
            schema: DIRECTORY_CACHE_SCHEMA_V1,
            pinned_node: Some(Identity::from_seed([240u8; 32]).node_id()),
            manifests: vec![manifest(&Identity::from_seed([241u8; 32]), NOW, 4_096)],
            revocations: vec![revocation(
                &Identity::from_seed([242u8; 32]),
                NOW,
                RevocationReason::Retired,
            )],
        };
        DirectoryCache::from_state(valid.clone(), NOW).expect("valid state");

        let mut bad_schema = valid.clone();
        bad_schema.schema = 2;
        assert!(matches!(
            DirectoryCache::from_state(bad_schema, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let mut duplicate = valid.clone();
        let duplicate_manifest = duplicate.manifests[0].clone();
        duplicate.manifests.push(duplicate_manifest);
        assert!(matches!(
            DirectoryCache::from_state(duplicate, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        // Give each manifest a distinct node id.
        let mut over_cap = valid.clone();
        over_cap.pinned_node = None;
        over_cap.manifests = (0..=MAX_DIRECTORY_MANIFESTS)
            .map(|index| {
                let mut seed = [0u8; 32];
                seed[0..4].copy_from_slice(&(index as u32).to_be_bytes());
                manifest(&Identity::from_seed(seed), NOW, 4_096)
            })
            .collect();
        assert!(matches!(
            DirectoryCache::from_state(over_cap, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let mut duplicate_revocation = valid.clone();
        let duplicate_rev = revocation(
            &Identity::from_seed([247u8; 32]),
            NOW,
            RevocationReason::Retired,
        );
        duplicate_revocation.revocations = vec![duplicate_rev.clone(), duplicate_rev];
        assert!(matches!(
            DirectoryCache::from_state(duplicate_revocation, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let mut over_revocations = valid.clone();
        over_revocations.pinned_node = None;
        over_revocations.manifests.clear();
        over_revocations.revocations = (0..=MAX_DIRECTORY_REVOCATIONS)
            .map(|index| {
                let mut seed = [0u8; 32];
                seed[0..4].copy_from_slice(&(index as u32 + 700).to_be_bytes());
                revocation(&Identity::from_seed(seed), NOW, RevocationReason::Retired)
            })
            .collect();
        assert!(matches!(
            DirectoryCache::from_state(over_revocations, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let pinned_identity = Identity::from_seed([248u8; 32]);
        let mut pinned_revocations_ok = valid.clone();
        pinned_revocations_ok.pinned_node = Some(pinned_identity.node_id());
        pinned_revocations_ok.manifests.clear();
        let mut revocations = vec![revocation(&pinned_identity, NOW, RevocationReason::Retired)];
        for index in 0..MAX_DIRECTORY_REVOCATIONS {
            let mut seed = [0u8; 32];
            seed[0..4].copy_from_slice(&(index as u32 + 1_000).to_be_bytes());
            revocations.push(revocation(
                &Identity::from_seed(seed),
                NOW,
                RevocationReason::Retired,
            ));
        }
        pinned_revocations_ok.revocations = revocations;
        DirectoryCache::from_state(pinned_revocations_ok.clone(), NOW)
            .expect("pinned revocation plus full remote cap");
        pinned_revocations_ok.revocations.push(revocation(
            &Identity::from_seed([249u8; 32]),
            NOW,
            RevocationReason::Retired,
        ));
        assert!(matches!(
            DirectoryCache::from_state(pinned_revocations_ok, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let mut revoked_and_manifest = valid.clone();
        let identity = Identity::from_seed([243u8; 32]);
        revoked_and_manifest.manifests = vec![manifest(&identity, NOW, 4_096)];
        revoked_and_manifest.revocations =
            vec![revocation(&identity, NOW, RevocationReason::Retired)];
        assert!(matches!(
            DirectoryCache::from_state(revoked_and_manifest, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        let mut future_manifest = valid.clone();
        let future = manifest(
            &Identity::from_seed([244u8; 32]),
            NOW + crate::manifest::MAX_MANIFEST_CLOCK_SKEW_MS + 1,
            4_096,
        );
        future_manifest.manifests = vec![future];
        assert!(matches!(
            DirectoryCache::from_state(future_manifest, NOW),
            Err(DirectoryCacheError::Manifest(
                ManifestError::NotYetValid { .. }
            ))
        ));

        let mut future_revocation = valid.clone();
        future_revocation.revocations = vec![revocation(
            &Identity::from_seed([245u8; 32]),
            NOW + crate::revocation::MAX_REVOCATION_CLOCK_SKEW_MS + 1,
            RevocationReason::Retired,
        )];
        assert!(matches!(
            DirectoryCache::from_state(future_revocation, NOW),
            Err(DirectoryCacheError::Revocation(
                RevocationError::NotYetValid { .. }
            ))
        ));

        let mut bad_signature = valid.clone();
        bad_signature.manifests[0].signature[0] ^= 0xff;
        assert!(matches!(
            DirectoryCache::from_state(bad_signature, NOW),
            Err(DirectoryCacheError::Manifest(
                ManifestError::InvalidSignature
            ))
        ));

        let mut pinned_overflow = valid.clone();
        pinned_overflow.pinned_node = Some(Identity::from_seed([246u8; 32]).node_id());
        pinned_overflow.manifests = (0..=MAX_DIRECTORY_MANIFESTS)
            .map(|index| {
                let mut seed = [0u8; 32];
                seed[0..4].copy_from_slice(&(index as u32).to_be_bytes());
                manifest(&Identity::from_seed(seed), NOW, 4_096)
            })
            .collect();
        assert!(matches!(
            DirectoryCache::from_state(pinned_overflow, NOW),
            Err(DirectoryCacheError::InvalidState(_))
        ));

        // u64::MAX clock does not panic.
        DirectoryCache::from_state(valid, u64::MAX).expect("max clock");

        // Corrupt snapshot fails closed; missing snapshot yields an empty cache.
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        write_private(&state.join("directory.snapshot"), b"not a snapshot");
        assert!(DirectoryCache::load(Arc::clone(&store), NOW).is_err());
        assert!(DirectoryCache::load(Arc::clone(&store), NOW).is_err());
        store.remove_file("directory.snapshot").expect("remove");
        let empty = DirectoryCache::load(Arc::clone(&store), NOW).expect("empty");
        assert_eq!(empty.manifest_count(), 0);
        assert_eq!(empty.revocation_count(), 0);
    }

    #[test]
    fn directory_cache_persistence_failure_rolls_back() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let mut cache = DirectoryCache::load(Arc::clone(&store), NOW).expect("load");
        fs::create_dir(state.join("directory.snapshot")).expect("block snapshot");
        let identity = Identity::from_seed([250u8; 32]);
        let error = cache
            .observe_manifest(manifest(&identity, NOW, 4_096), NOW)
            .expect_err("observe manifest must fail");
        assert!(matches!(error, ManifestError::Persistence(_)));
        assert_eq!(cache.manifest_count(), 0);

        let error = cache
            .observe_revocation(revocation(&identity, NOW, RevocationReason::Retired), NOW)
            .expect_err("observe revocation must fail");
        assert!(matches!(error, RevocationError::Persistence(_)));
        assert_eq!(cache.revocation_count(), 0);

        let error = cache
            .merge_records(
                DirectoryView {
                    manifests: vec![manifest(&identity, NOW, 4_096)],
                    revocations: Vec::new(),
                },
                NOW,
            )
            .expect_err("merge must fail");
        assert!(matches!(error, DirectoryCacheError::Store(_)));
        assert_eq!(cache.manifest_count(), 0);

        assert!(matches!(
            cache.pin_node(identity.node_id()),
            Err(DirectoryCacheError::Store(_))
        ));
        assert_eq!(cache.pinned_node(), None);

        fs::remove_dir(state.join("directory.snapshot")).expect("unblock");
        cache
            .observe_manifest(manifest(&identity, NOW, 4_096), NOW)
            .expect("persist after unblock");
        assert!(state.join("directory.snapshot").is_file());
        assert_eq!(cache.manifest_count(), 1);
    }

    #[test]
    fn directory_cache_attach_store_never_overwrites() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let base = unix_ms_now().expect("clock");
        let first_identity = Identity::from_seed([251u8; 32]);
        let second_identity = Identity::from_seed([252u8; 32]);

        let mut first = DirectoryCache::load(Arc::clone(&store), base).expect("load first");
        first
            .observe_manifest(manifest(&first_identity, base, 4_096), base)
            .expect("persist first");
        drop(first);

        let mut second = DirectoryCache::new();
        second
            .observe_manifest(manifest(&second_identity, base, 4_096), base)
            .expect("observe memory second");
        assert!(matches!(
            second.attach_store(Arc::clone(&store)),
            Err(DirectoryCacheError::InvalidState(_))
        ));
        let reloaded = DirectoryCache::load(Arc::clone(&store), base).expect("reload");
        assert_eq!(reloaded.manifest_count(), 1);
        assert!(reloaded.cached_manifest(first_identity.node_id()).is_some());
        assert!(
            reloaded
                .cached_manifest(second_identity.node_id())
                .is_none()
        );

        // Equal state attaches; claim conflicts are rejected.
        let mut equal =
            DirectoryCache::from_state(reloaded.snapshot_state(), base).expect("from state");
        // reloaded still holds the claim; a second claim fails.
        assert!(matches!(
            DirectoryCache::load(Arc::clone(&store), base),
            Err(DirectoryCacheError::Store(StoreError::AlreadyClaimed(_)))
        ));
        assert!(matches!(
            equal.attach_store(Arc::clone(&store)),
            Err(DirectoryCacheError::InvalidState(_))
        ));
        drop(reloaded);
        // After release, equal state can attach.
        equal
            .attach_store(Arc::clone(&store))
            .expect("attach equal");
        // Public Clone detaches: mutating the clone does not write disk.
        let mut detached = equal.clone();
        detached
            .observe_manifest(manifest(&second_identity, base, 4_096), base)
            .expect("clone memory");
        assert_eq!(detached.manifest_count(), 2);
        drop(equal);
        let on_disk = DirectoryCache::load(Arc::clone(&store), base).expect("load after clone");
        assert!(on_disk.cached_manifest(second_identity.node_id()).is_none());
        drop(on_disk);

        // Corrupt snapshot fails closed.
        write_private(&state.join("directory.snapshot"), b"corrupt");
        assert!(DirectoryCache::load(Arc::clone(&store), base).is_err());
    }

    #[test]
    fn directory_cache_attach_store_missing_snapshot_and_claim_cleanup() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let other_temp = TempDir::new();
        let other_store = open_store(&other_temp.state());
        let base = unix_ms_now().expect("clock");
        let identity = Identity::from_seed([253u8; 32]);

        // An empty cache attaches and claims without writing a snapshot.
        let mut empty = DirectoryCache::new();
        empty
            .attach_store(Arc::clone(&store))
            .expect("attach empty");
        assert!(empty.store.is_some());
        assert!(empty.claim.is_some());
        assert!(!state.join("directory.snapshot").exists());
        empty
            .attach_store(Arc::clone(&store))
            .expect("same store idempotent");
        assert!(matches!(
            empty.attach_store(other_store),
            Err(DirectoryCacheError::InvalidState(_))
        ));
        drop(empty);
        let still_empty = DirectoryCache::load(Arc::clone(&store), base).expect("empty reload");
        assert_eq!(still_empty.manifest_count(), 0);
        assert!(!state.join("directory.snapshot").exists());
        drop(still_empty);

        // A non-empty cache attaches and persists its state once.
        let mut cache = DirectoryCache::new();
        cache
            .observe_manifest(manifest(&identity, base, 4_096), base)
            .expect("memory observe");
        assert!(!state.join("directory.snapshot").exists());
        cache
            .attach_store(Arc::clone(&store))
            .expect("attach non-empty");
        assert!(state.join("directory.snapshot").is_file());
        cache
            .attach_store(Arc::clone(&store))
            .expect("same store idempotent");
        drop(cache);
        let reloaded = DirectoryCache::load(Arc::clone(&store), base).expect("reload");
        assert_eq!(reloaded.manifest_count(), 1);
        assert!(reloaded.cached_manifest(identity.node_id()).is_some());
        drop(reloaded);

        // A persist failure during attach releases the claim for a retry.
        let temp_fail = TempDir::new();
        let state_fail = temp_fail.state();
        let store_fail = open_store(&state_fail);
        fs::create_dir(state_fail.join("directory.snapshot")).expect("block snapshot");
        let mut failing = DirectoryCache::new();
        failing
            .observe_manifest(manifest(&identity, base, 4_096), base)
            .expect("memory observe");
        let error = failing
            .attach_store(Arc::clone(&store_fail))
            .expect_err("attach must fail");
        assert!(matches!(error, DirectoryCacheError::Store(_)));
        assert!(failing.store.is_none());
        assert!(failing.claim.is_none());
        fs::remove_dir(state_fail.join("directory.snapshot")).expect("unblock");
        failing
            .attach_store(Arc::clone(&store_fail))
            .expect("retry attach");
        assert!(state_fail.join("directory.snapshot").is_file());
    }

    #[test]
    fn directory_cache_persist_refuses_oversized_snapshot() {
        let temp = TempDir::new();
        let state = temp.state();
        let store = open_store(&state);
        let original = Identity::from_seed([254u8; 32]);
        let mut cache = DirectoryCache::load(Arc::clone(&store), NOW).expect("load");
        cache
            .observe_manifest(manifest(&original, NOW, 4_096), NOW)
            .expect("persist original");

        let huge_identity = Identity::from_seed([255u8; 32]);
        let mut huge = manifest(&huge_identity, NOW, 4_096);
        huge.manifest.models = oversized_models();
        cache.manifests.insert(huge_identity.node_id(), huge);

        let error = cache.persist().expect_err("oversized persist must fail");
        assert!(
            matches!(error, DirectoryCacheError::Encode(ref message) if message.contains("exceeds")),
            "{error:?}"
        );

        let extra = Identity::from_seed([91u8; 32]);
        let count_before = cache.manifest_count();
        let error = cache
            .observe_manifest(manifest(&extra, NOW, 4_096), NOW)
            .expect_err("oversized observe must fail");
        assert!(matches!(error, ManifestError::Persistence(_)), "{error:?}");
        assert_eq!(cache.manifest_count(), count_before);
        assert!(cache.cached_manifest(extra.node_id()).is_none());
        let error = cache
            .observe_revocation(revocation(&extra, NOW, RevocationReason::Retired), NOW)
            .expect_err("oversized revocation must fail");
        assert!(
            matches!(error, RevocationError::Persistence(_)),
            "{error:?}"
        );
        assert_eq!(cache.revocation_count(), 0);

        drop(cache);
        let reloaded = DirectoryCache::load(Arc::clone(&store), NOW).expect("reload");
        assert_eq!(reloaded.manifest_count(), 1);
        assert!(reloaded.cached_manifest(original.node_id()).is_some());
        assert!(reloaded.cached_manifest(huge_identity.node_id()).is_none());
        assert!(reloaded.cached_manifest(extra.node_id()).is_none());
    }
}
