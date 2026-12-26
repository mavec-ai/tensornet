//! Bounded durable audit record store (M6-B).
//!
//! Records are stored in insertion order in a snapshot + WAL pair. The store
//! validates universal envelopes and canonical `audit_id`s on load, dedupes by
//! `audit_id`, enforces record/byte caps with FIFO eviction, and compacts on
//! configurable thresholds. Compute replay is explicit (`verify_record` /
//! `verify_all`) because mismatch records are retained as evidence and a
//! maximal record can cost work comparable to a generation.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensornet_core::{Digest, codec};
use tensornet_store::{
    ClaimGuard, MAX_SNAPSHOT_PAYLOAD_BYTES, Store, StoreError, WAL_HEADER_BYTES, Wal,
};

use crate::record::AuditRecord;
use crate::replay::{AuditError, ReplayReport, ReplayVerifier};

/// Schema version of a persisted audit snapshot payload.
pub const AUDIT_STORE_SCHEMA_V1: u16 = 1;
/// Default maximum retained audit records.
pub const DEFAULT_AUDIT_STORE_MAX_RECORDS: usize = 256;
/// Default maximum retained encoded audit record bytes.
pub const DEFAULT_AUDIT_STORE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum configured retained audit records.
pub const MAX_AUDIT_STORE_RECORDS: usize = 4096;
/// Maximum configured retained audit bytes (leaves snapshot envelope overhead).
pub const MAX_AUDIT_STORE_BYTES: usize = 256 * 1024 * 1024 - 64;
/// Maximum encoded single audit record size.
pub const MAX_AUDIT_STORE_RECORD_BYTES: usize = 8 * 1024 * 1024;
/// Maximum encoded WAL record size (record + schema/vec overhead).
pub const MAX_AUDIT_WAL_RECORD_BYTES: usize = MAX_AUDIT_STORE_RECORD_BYTES + 64;
/// Maximum total audit WAL file size.
pub const MAX_AUDIT_WAL_BYTES: usize = 32 * 1024 * 1024;
/// Default WAL record threshold for compaction.
pub const DEFAULT_AUDIT_COMPACT_RECORDS: usize = 64;
/// Default WAL byte threshold for compaction.
pub const DEFAULT_AUDIT_COMPACT_BYTES: usize = 16 * 1024 * 1024;

const AUDIT_SNAPSHOT_FILE: &str = "audit.snapshot";

/// Audit store retention and compaction configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditStoreConfig {
    pub max_records: usize,
    pub max_bytes: usize,
    pub compact_records: usize,
    pub compact_bytes: usize,
}

impl Default for AuditStoreConfig {
    fn default() -> Self {
        Self {
            max_records: DEFAULT_AUDIT_STORE_MAX_RECORDS,
            max_bytes: DEFAULT_AUDIT_STORE_MAX_BYTES,
            compact_records: DEFAULT_AUDIT_COMPACT_RECORDS,
            compact_bytes: DEFAULT_AUDIT_COMPACT_BYTES,
        }
    }
}

impl AuditStoreConfig {
    /// Validates retention and compaction bounds.
    ///
    /// # Errors
    ///
    /// Returns [`AuditStoreError::Config`] for zero or out-of-range values.
    pub fn validate(&self) -> Result<(), AuditStoreError> {
        if self.max_records == 0 || self.max_records > MAX_AUDIT_STORE_RECORDS {
            return Err(AuditStoreError::Config(format!(
                "max_records {} is outside 1..={MAX_AUDIT_STORE_RECORDS}",
                self.max_records
            )));
        }
        if self.max_bytes == 0 || self.max_bytes > MAX_AUDIT_STORE_BYTES {
            return Err(AuditStoreError::Config(format!(
                "max_bytes {} is outside 1..={MAX_AUDIT_STORE_BYTES}",
                self.max_bytes
            )));
        }
        if self.compact_records == 0 || self.compact_records > MAX_AUDIT_STORE_RECORDS {
            return Err(AuditStoreError::Config(format!(
                "compact_records {} is outside 1..={MAX_AUDIT_STORE_RECORDS}",
                self.compact_records
            )));
        }
        let max_compact_bytes = MAX_AUDIT_WAL_BYTES
            .saturating_sub(MAX_AUDIT_WAL_RECORD_BYTES)
            .saturating_sub(WAL_HEADER_BYTES);
        if self.compact_bytes == 0 || self.compact_bytes > max_compact_bytes {
            return Err(AuditStoreError::Config(format!(
                "compact_bytes {} is outside 1..={max_compact_bytes}",
                self.compact_bytes
            )));
        }
        Ok(())
    }
}

/// Errors from the durable audit record store.
#[derive(Debug, thiserror::Error)]
pub enum AuditStoreError {
    #[error("audit store config error: {0}")]
    Config(String),
    #[error("audit store I/O error: {0}")]
    Store(#[from] StoreError),
    #[error("audit record error: {0}")]
    Audit(#[from] AuditError),
    #[error("audit record encoding failed: {0}")]
    Encode(String),
    #[error("audit record is too large: {size} bytes exceeds limit {limit}")]
    RecordTooLarge { size: usize, limit: usize },
    #[error("audit store is corrupt: {0}")]
    Corrupt(String),
    #[error("audit record {} not found", hex::encode(.0))]
    NotFound(Digest),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AuditSnapshot {
    pub(crate) schema: u16,
    pub(crate) records: Vec<AuditRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AuditWalRecord {
    pub(crate) schema: u16,
    pub(crate) record: AuditRecord,
}

struct AuditPersistence {
    store: Arc<Store>,
    wal: Wal,
    generation: u64,
    _claim: ClaimGuard,
}

/// Bounded durable audit record store.
pub struct AuditStore {
    persistence: AuditPersistence,
    config: AuditStoreConfig,
    records: BTreeMap<Digest, AuditRecord>,
    sizes: BTreeMap<Digest, usize>,
    order: VecDeque<Digest>,
    total_bytes: usize,
    wal_records: usize,
    wal_bytes: u64,
}

impl fmt::Debug for AuditStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuditStore")
            .field("records", &self.records.len())
            .field("total_bytes", &self.total_bytes)
            .field("generation", &self.persistence.generation)
            .finish()
    }
}

fn map_store_error(error: StoreError) -> AuditStoreError {
    if error.is_corruption() {
        AuditStoreError::Corrupt(error.to_string())
    } else {
        AuditStoreError::Store(error)
    }
}

fn parse_wal_generation(name: &str) -> Result<Option<u64>, AuditStoreError> {
    let Some(rest) = name.strip_prefix("audit.") else {
        return Ok(None);
    };
    let Some(generation) = rest.strip_suffix(".wal") else {
        return Ok(None);
    };
    if generation.is_empty() || !generation.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(None);
    }
    let generation = generation.parse::<u64>().map_err(|_| {
        AuditStoreError::Corrupt(format!("invalid audit WAL generation in file name {name}"))
    })?;
    Ok(Some(generation))
}

fn check_higher_generation_wals(
    store: &Store,
    current_generation: Option<u64>,
) -> Result<(), AuditStoreError> {
    let files = store.list_files().map_err(map_store_error)?;
    for name in files {
        let Some(generation) = parse_wal_generation(&name)? else {
            continue;
        };
        let is_higher = match current_generation {
            Some(current) => generation > current,
            None => generation > 0,
        };
        if !is_higher {
            continue;
        }
        let len = store.file_len(&name).map_err(map_store_error)?;
        if len.unwrap_or(0) > 0 {
            return Err(AuditStoreError::Corrupt(format!(
                "audit snapshot is missing or stale for non-empty WAL {name}"
            )));
        }
    }
    Ok(())
}

fn record_limit(config: &AuditStoreConfig) -> usize {
    config.max_bytes.min(MAX_AUDIT_STORE_RECORD_BYTES)
}

impl AuditStore {
    /// Opens a durable audit store from `store`, replaying snapshot + WAL.
    ///
    /// # Errors
    ///
    /// Returns [`AuditStoreError`] for invalid config, corrupt state, or store
    /// I/O/lock/permission errors.
    pub fn open(store: Arc<Store>, config: AuditStoreConfig) -> Result<Self, AuditStoreError> {
        config.validate()?;
        let claim = store.claim(AUDIT_SNAPSHOT_FILE).map_err(map_store_error)?;
        let snapshot = store
            .read_snapshot(AUDIT_SNAPSHOT_FILE, MAX_SNAPSHOT_PAYLOAD_BYTES)
            .map_err(map_store_error)?;
        let (generation, last_seq, mut records, mut sizes, mut order, mut total_bytes) =
            match snapshot {
                Some(data) => {
                    let snapshot: AuditSnapshot = codec::decode(&data.payload).map_err(|err| {
                        AuditStoreError::Corrupt(format!("audit snapshot decode failed: {err}"))
                    })?;
                    if snapshot.schema != AUDIT_STORE_SCHEMA_V1 {
                        return Err(AuditStoreError::Corrupt(format!(
                            "unsupported audit snapshot schema {}",
                            snapshot.schema
                        )));
                    }
                    let mut records = BTreeMap::new();
                    let mut sizes = BTreeMap::new();
                    let mut order = VecDeque::new();
                    let mut total_bytes = 0usize;
                    let limit = record_limit(&config);
                    for record in snapshot.records {
                        record.validate().map_err(|err| {
                            AuditStoreError::Corrupt(format!(
                                "stored audit record envelope invalid: {err}"
                            ))
                        })?;
                        let id = record.audit_id().map_err(|err| {
                            AuditStoreError::Corrupt(format!(
                                "stored audit record id failed: {err}"
                            ))
                        })?;
                        let encoded_len = codec::encode(&record)
                            .map_err(|err| {
                                AuditStoreError::Corrupt(format!(
                                    "stored audit record encode failed: {err}"
                                ))
                            })?
                            .len();
                        if encoded_len > limit {
                            return Err(AuditStoreError::Corrupt(format!(
                                "stored audit record {encoded_len} bytes exceeds record limit {limit}"
                            )));
                        }
                        if records.contains_key(&id) {
                            return Err(AuditStoreError::Corrupt(
                                "duplicate audit id in snapshot".to_owned(),
                            ));
                        }
                        records.insert(id, record);
                        sizes.insert(id, encoded_len);
                        order.push_back(id);
                        total_bytes = total_bytes.checked_add(encoded_len).ok_or_else(|| {
                            AuditStoreError::Corrupt("audit store byte count overflow".to_owned())
                        })?;
                    }
                    check_higher_generation_wals(&store, Some(data.generation))?;
                    (
                        data.generation,
                        data.last_seq,
                        records,
                        sizes,
                        order,
                        total_bytes,
                    )
                }
                None => {
                    check_higher_generation_wals(&store, None)?;
                    (0, 0, BTreeMap::new(), BTreeMap::new(), VecDeque::new(), 0)
                }
            };

        let first_seq = last_seq.checked_add(1).ok_or_else(|| {
            AuditStoreError::Corrupt("audit snapshot last_seq overflow".to_owned())
        })?;
        let wal_name = format!("audit.{generation}.wal");
        let mut wal = store
            .open_wal(
                &wal_name,
                MAX_AUDIT_WAL_RECORD_BYTES,
                MAX_AUDIT_WAL_BYTES,
                first_seq,
            )
            .map_err(map_store_error)?;
        let replay = wal.replay().map_err(map_store_error)?;
        let mut wal_records = 0usize;
        let mut wal_bytes = 0u64;
        let limit = record_limit(&config);
        for record in replay.records {
            let payload_len = record.payload.len() as u64;
            let decoded: AuditWalRecord = codec::decode(&record.payload).map_err(|err| {
                AuditStoreError::Corrupt(format!("audit WAL record decode failed: {err}"))
            })?;
            if decoded.schema != AUDIT_STORE_SCHEMA_V1 {
                return Err(AuditStoreError::Corrupt(format!(
                    "unsupported audit WAL schema {}",
                    decoded.schema
                )));
            }
            decoded.record.validate().map_err(|err| {
                AuditStoreError::Corrupt(format!("audit WAL record envelope invalid: {err}"))
            })?;
            let id = decoded.record.audit_id().map_err(|err| {
                AuditStoreError::Corrupt(format!("audit WAL record id failed: {err}"))
            })?;
            let encoded_len = codec::encode(&decoded.record)
                .map_err(|err| {
                    AuditStoreError::Corrupt(format!("audit WAL record encode failed: {err}"))
                })?
                .len();
            if encoded_len > limit {
                return Err(AuditStoreError::Corrupt(format!(
                    "audit WAL record {encoded_len} bytes exceeds record limit {limit}"
                )));
            }
            if let Some(existing) = records.get(&id) {
                if existing != &decoded.record {
                    return Err(AuditStoreError::Corrupt(
                        "audit id collision in WAL".to_owned(),
                    ));
                }
                // A re-appended record after FIFO eviction must refresh its
                // insertion position so load replay matches live append order.
                if let Some(position) = order.iter().position(|queued| *queued == id) {
                    order.remove(position);
                    order.push_back(id);
                }
            } else {
                records.insert(id, decoded.record);
                sizes.insert(id, encoded_len);
                order.push_back(id);
                total_bytes = total_bytes.checked_add(encoded_len).ok_or_else(|| {
                    AuditStoreError::Corrupt("audit store byte count overflow".to_owned())
                })?;
            }
            wal_records += 1;
            wal_bytes = wal_bytes.saturating_add(payload_len);
        }

        let mut audit = Self {
            persistence: AuditPersistence {
                store,
                wal,
                generation,
                _claim: claim,
            },
            config,
            records,
            sizes,
            order,
            total_bytes,
            wal_records,
            wal_bytes,
        };
        let evicted = audit.enforce_caps();
        if evicted
            || audit.wal_records >= audit.config.compact_records
            || audit.wal_bytes >= audit.config.compact_bytes as u64
        {
            audit.compact()?;
        }
        Ok(audit)
    }

    fn enforce_caps(&mut self) -> bool {
        let mut evicted = false;
        while self.order.len() > self.config.max_records || self.total_bytes > self.config.max_bytes
        {
            let Some(id) = self.order.pop_front() else {
                break;
            };
            if let Some(record) = self.records.remove(&id) {
                let size = self.sizes.remove(&id).unwrap_or(0);
                self.total_bytes = self.total_bytes.saturating_sub(size);
                let _ = record;
                evicted = true;
            }
        }
        evicted
    }

    /// Appends a validated record, deduplicating by canonical `audit_id`.
    ///
    /// # Errors
    ///
    /// Returns [`AuditStoreError`] for invalid/oversize records, id collisions,
    /// compaction failures, or store I/O errors.
    pub fn append(&mut self, record: &AuditRecord) -> Result<Digest, AuditStoreError> {
        record.validate()?;
        let id = record.audit_id()?;
        let encoded =
            codec::encode(record).map_err(|err| AuditStoreError::Encode(err.to_string()))?;
        let limit = record_limit(&self.config);
        if encoded.len() > limit {
            return Err(AuditStoreError::RecordTooLarge {
                size: encoded.len(),
                limit,
            });
        }
        if let Some(existing) = self.records.get(&id) {
            if existing == record {
                return Ok(id);
            }
            return Err(AuditStoreError::Corrupt(
                "audit id collision with a different record".to_owned(),
            ));
        }
        let wal_record = AuditWalRecord {
            schema: AUDIT_STORE_SCHEMA_V1,
            record: record.clone(),
        };
        let wal_payload =
            codec::encode(&wal_record).map_err(|err| AuditStoreError::Encode(err.to_string()))?;
        if wal_payload.len() > MAX_AUDIT_WAL_RECORD_BYTES {
            return Err(AuditStoreError::RecordTooLarge {
                size: wal_payload.len(),
                limit: MAX_AUDIT_WAL_RECORD_BYTES,
            });
        }
        let new_total = self.total_bytes.checked_add(encoded.len()).ok_or_else(|| {
            AuditStoreError::Corrupt("audit store byte count overflow".to_owned())
        })?;
        let projected_wal_bytes = self.wal_bytes.saturating_add(wal_payload.len() as u64);
        let needs_compact = self.wal_records >= self.config.compact_records
            || projected_wal_bytes > self.config.compact_bytes as u64
            || projected_wal_bytes > MAX_AUDIT_WAL_BYTES as u64;
        if needs_compact {
            self.compact()?;
        }
        self.persistence
            .wal
            .append(&wal_payload)
            .map_err(map_store_error)?;
        self.records.insert(id, record.clone());
        self.sizes.insert(id, encoded.len());
        self.order.push_back(id);
        self.total_bytes = new_total;
        self.wal_records += 1;
        self.wal_bytes = self.wal_bytes.saturating_add(wal_payload.len() as u64);
        let _ = self.enforce_caps();
        Ok(id)
    }

    /// Writes a snapshot of retained records and rotates the WAL generation.
    ///
    /// # Errors
    ///
    /// Returns [`AuditStoreError`] for encode/store failures; on failure before
    /// the snapshot rename the previous WAL/generation remains active.
    pub fn compact(&mut self) -> Result<(), AuditStoreError> {
        let records: Vec<AuditRecord> = self
            .order
            .iter()
            .filter_map(|id| self.records.get(id).cloned())
            .collect();
        let snapshot = AuditSnapshot {
            schema: AUDIT_STORE_SCHEMA_V1,
            records,
        };
        let bytes =
            codec::encode(&snapshot).map_err(|err| AuditStoreError::Encode(err.to_string()))?;
        let last_seq = self
            .persistence
            .wal
            .next_seq()
            .checked_sub(1)
            .ok_or_else(|| AuditStoreError::Corrupt("audit WAL sequence underflow".to_owned()))?;
        let new_generation = self
            .persistence
            .generation
            .checked_add(1)
            .ok_or_else(|| AuditStoreError::Corrupt("audit generation overflow".to_owned()))?;
        let first_seq = last_seq
            .checked_add(1)
            .ok_or_else(|| AuditStoreError::Corrupt("audit WAL sequence overflow".to_owned()))?;
        let new_name = format!("audit.{new_generation}.wal");
        let new_wal = self
            .persistence
            .store
            .create_wal(
                &new_name,
                MAX_AUDIT_WAL_RECORD_BYTES,
                MAX_AUDIT_WAL_BYTES,
                first_seq,
            )
            .map_err(map_store_error)?;
        if let Err(error) = self.persistence.store.write_snapshot(
            AUDIT_SNAPSHOT_FILE,
            new_generation,
            last_seq,
            &bytes,
        ) {
            let _ = self.persistence.store.remove_file(&new_name);
            return Err(map_store_error(error));
        }
        let old_name = format!("audit.{}.wal", self.persistence.generation);
        self.persistence.wal = new_wal;
        self.persistence.generation = new_generation;
        self.wal_records = 0;
        self.wal_bytes = 0;
        let _ = self.persistence.store.remove_file(&old_name);
        Ok(())
    }

    /// Number of retained records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no records are retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Sum of encoded retained record sizes.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Active store configuration.
    #[must_use]
    pub const fn config(&self) -> AuditStoreConfig {
        self.config
    }

    /// Current WAL/snapshot generation.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.persistence.generation
    }

    /// Looks up a retained record by canonical audit id.
    #[must_use]
    pub fn get(&self, id: &Digest) -> Option<&AuditRecord> {
        self.records.get(id)
    }

    /// Retained ids in insertion order (oldest first).
    #[must_use]
    pub fn ids(&self) -> Vec<Digest> {
        self.order.iter().copied().collect()
    }

    /// Retained records in insertion order (oldest first).
    pub fn records(&self) -> impl Iterator<Item = &AuditRecord> + '_ {
        self.order.iter().filter_map(|id| self.records.get(id))
    }

    /// Clones retained records in insertion order.
    #[must_use]
    pub fn export(&self) -> Vec<AuditRecord> {
        self.records().cloned().collect()
    }

    /// Replays one retained record with `verifier`.
    ///
    /// # Errors
    ///
    /// Returns [`AuditStoreError::NotFound`] if absent or
    /// [`AuditStoreError::Audit`] if replay fails.
    pub async fn verify_record(
        &self,
        id: &Digest,
        verifier: &dyn ReplayVerifier,
    ) -> Result<ReplayReport, AuditStoreError> {
        let record = self.get(id).ok_or(AuditStoreError::NotFound(*id))?;
        verifier
            .verify(record)
            .await
            .map_err(AuditStoreError::Audit)
    }

    /// Replays every retained record in insertion order.
    pub async fn verify_all(
        &self,
        verifier: &dyn ReplayVerifier,
    ) -> Vec<(Digest, Result<ReplayReport, AuditError>)> {
        let mut results = Vec::with_capacity(self.order.len());
        for id in &self.order {
            let Some(record) = self.records.get(id) else {
                continue;
            };
            results.push((*id, verifier.verify(record).await));
        }
        results
    }
}
