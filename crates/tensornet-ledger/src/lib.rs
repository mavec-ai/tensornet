#![forbid(unsafe_code)]
//! Credit + stake ledger with optional crash-safe local persistence (M6-B).
//!
//! Units are abstract credits (`layer-token` units). There is no cash-out and
//! no transfer between arbitrary accounts: credits move only through
//! [`Ledger::settle_work`] for verified work, and the starter grant is
//! one-time per node. `Ledger::new()` is in-memory; [`Ledger::open`] loads a
//! snapshot + WAL from a [`tensornet_store::Store`] and persists every mutation
//! atomically before it becomes visible in memory. Persistence is local and
//! single-writer; replication, decay, global starter pools and hardware
//! attestation remain protocol work beyond M6-B.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tensornet_core::{NodeId, codec};
use tensornet_store::{ClaimGuard, Store, StoreError, Wal};
use thiserror::Error;

/// Schema version of a persisted ledger snapshot payload.
pub const LEDGER_SNAPSHOT_SCHEMA_V1: u16 = 1;
/// Schema version of a persisted ledger WAL record payload.
pub const LEDGER_WAL_SCHEMA_V1: u16 = 1;
/// Maximum snapshot payload size accepted by [`Ledger::open`].
pub const MAX_LEDGER_SNAPSHOT_BYTES: usize = 256 * 1024 * 1024;
/// Maximum encoded WAL record size (caps `LedgerWalRecord`, not raw entries).
pub const MAX_LEDGER_WAL_RECORD_BYTES: usize = 4 * 1024 * 1024;
/// Maximum total WAL file size passed to the store.
pub const MAX_LEDGER_WAL_BYTES: usize = 16 * 1024 * 1024;
/// Compact before appending when this many WAL records accumulated.
pub const LEDGER_COMPACT_RECORDS_THRESHOLD: usize = 128;
/// Compact before appending when WAL payload bytes would exceed this threshold.
pub const LEDGER_COMPACT_BYTES_THRESHOLD: usize = 64 * 1024;

const LEDGER_SNAPSHOT_FILE: &str = "ledger.snapshot";

/// Balance of one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Account {
    pub earned: u64,
    pub starter: u64,
    pub spent: u64,
    pub stake_locked: u64,
    pub slashed: u64,
}

impl Account {
    /// Credits this account may spend right now.
    #[must_use]
    pub fn available(&self) -> u64 {
        self.earned
            .saturating_add(self.starter)
            .saturating_sub(self.spent)
            .saturating_sub(self.stake_locked)
            .saturating_sub(self.slashed)
    }
}

/// Ledger error.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum LedgerError {
    #[error("amount must be greater than zero")]
    ZeroAmount,
    #[error("starter credit was already granted to {0}")]
    StarterAlreadyGranted(NodeId),
    #[error("insufficient credits: need {needed}, available {available}")]
    InsufficientCredits { available: u64, needed: u64 },
    #[error("stake lock of {amount} exceeds available credits {available}")]
    StakeLockExceedsAvailable { available: u64, amount: u64 },
    #[error("stake unlock of {amount} exceeds locked stake {locked}")]
    UnlockExceedsLocked { locked: u64, amount: u64 },
    #[error("slash of {amount} exceeds locked stake {locked}")]
    SlashExceedsStake { locked: u64, amount: u64 },
    #[error("payer and worker must be different nodes")]
    SelfSettlement,
    #[error("balance overflow")]
    Overflow,
    #[error("ledger persistence error: {0}")]
    Persistence(String),
    #[error("corrupt ledger state: {0}")]
    Corrupt(String),
}

/// Append-only journal entry. Persisted as one WAL record per mutation (or
/// atomic batch of entries for settlement).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JournalEntry {
    StarterGrant { node: NodeId, amount: u64 },
    Earn { node: NodeId, amount: u64 },
    Spend { node: NodeId, amount: u64 },
    LockStake { node: NodeId, amount: u64 },
    UnlockStake { node: NodeId, amount: u64 },
    Slash { node: NodeId, amount: u64 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LedgerSnapshot {
    schema: u16,
    journal: Vec<JournalEntry>,
    slashed_total: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LedgerWalRecord {
    schema: u16,
    entries: Vec<JournalEntry>,
}

struct LedgerPersistence {
    store: Arc<Store>,
    wal: Wal,
    generation: u64,
    wal_records: usize,
    wal_bytes: u64,
    _claim: ClaimGuard,
}

/// Credit + stake ledger, optionally backed by a crash-safe local store.
#[derive(Default)]
pub struct Ledger {
    accounts: BTreeMap<NodeId, Account>,
    journal: Vec<JournalEntry>,
    slashed_total: u64,
    persistence: Option<LedgerPersistence>,
}

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ledger")
            .field("accounts", &self.accounts.len())
            .field("journal_len", &self.journal.len())
            .field("slashed_total", &self.slashed_total)
            .field("persistent", &self.persistence.is_some())
            .finish()
    }
}

fn map_store_error(error: StoreError) -> LedgerError {
    if error.is_corruption() {
        LedgerError::Corrupt(error.to_string())
    } else {
        LedgerError::Persistence(error.to_string())
    }
}

fn parse_wal_generation(name: &str) -> Result<Option<u64>, LedgerError> {
    let Some(rest) = name.strip_prefix("ledger.") else {
        return Ok(None);
    };
    let Some(generation) = rest.strip_suffix(".wal") else {
        return Ok(None);
    };
    if generation.is_empty() || !generation.bytes().all(|byte| byte.is_ascii_digit()) {
        return Ok(None);
    }
    let generation = generation.parse::<u64>().map_err(|_| {
        LedgerError::Corrupt(format!("invalid ledger WAL generation in file name {name}"))
    })?;
    Ok(Some(generation))
}

fn check_higher_generation_wals(
    store: &Store,
    current_generation: Option<u64>,
) -> Result<(), LedgerError> {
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
            return Err(LedgerError::Corrupt(format!(
                "ledger snapshot is missing or stale for non-empty WAL {name}"
            )));
        }
    }
    Ok(())
}

impl Ledger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Opens a durable ledger from `store`, replaying snapshot + WAL.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::Corrupt`] for invalid/corrupt state and
    /// [`LedgerError::Persistence`] for store I/O/lock/permission errors.
    pub fn open(store: Arc<Store>) -> Result<Self, LedgerError> {
        let claim = store.claim(LEDGER_SNAPSHOT_FILE).map_err(map_store_error)?;
        let snapshot = store
            .read_snapshot(LEDGER_SNAPSHOT_FILE, MAX_LEDGER_SNAPSHOT_BYTES)
            .map_err(map_store_error)?;
        let (generation, last_seq, mut ledger) = match snapshot {
            Some(data) => {
                let snapshot: LedgerSnapshot = codec::decode(&data.payload).map_err(|err| {
                    LedgerError::Corrupt(format!("ledger snapshot decode failed: {err}"))
                })?;
                if snapshot.schema != LEDGER_SNAPSHOT_SCHEMA_V1 {
                    return Err(LedgerError::Corrupt(format!(
                        "unsupported ledger snapshot schema {}",
                        snapshot.schema
                    )));
                }
                let mut ledger = Ledger::new();
                for entry in &snapshot.journal {
                    ledger.apply_entry_checked(entry).map_err(|err| {
                        LedgerError::Corrupt(format!("ledger snapshot journal invalid: {err}"))
                    })?;
                }
                if ledger.slashed_total != snapshot.slashed_total {
                    return Err(LedgerError::Corrupt(format!(
                        "ledger snapshot slashed_total {} does not match journal {}",
                        snapshot.slashed_total, ledger.slashed_total
                    )));
                }
                check_higher_generation_wals(&store, Some(data.generation))?;
                (data.generation, data.last_seq, ledger)
            }
            None => {
                check_higher_generation_wals(&store, None)?;
                (0, 0, Ledger::new())
            }
        };

        let first_seq = last_seq
            .checked_add(1)
            .ok_or_else(|| LedgerError::Corrupt("ledger snapshot last_seq overflow".to_owned()))?;
        let wal_name = format!("ledger.{generation}.wal");
        let mut wal = store
            .open_wal(
                &wal_name,
                MAX_LEDGER_WAL_RECORD_BYTES,
                MAX_LEDGER_WAL_BYTES,
                first_seq,
            )
            .map_err(map_store_error)?;
        let replay = wal.replay().map_err(map_store_error)?;
        let mut wal_records = 0usize;
        let mut wal_bytes = 0u64;
        for record in replay.records {
            let payload_len = record.payload.len() as u64;
            let decoded: LedgerWalRecord = codec::decode(&record.payload).map_err(|err| {
                LedgerError::Corrupt(format!("ledger WAL record decode failed: {err}"))
            })?;
            if decoded.schema != LEDGER_WAL_SCHEMA_V1 {
                return Err(LedgerError::Corrupt(format!(
                    "unsupported ledger WAL schema {}",
                    decoded.schema
                )));
            }
            if decoded.entries.is_empty() {
                return Err(LedgerError::Corrupt(
                    "ledger WAL record has no entries".to_owned(),
                ));
            }
            for entry in &decoded.entries {
                ledger.apply_entry_checked(entry).map_err(|err| {
                    LedgerError::Corrupt(format!("ledger WAL entry invalid: {err}"))
                })?;
            }
            wal_records += 1;
            wal_bytes = wal_bytes.saturating_add(payload_len);
        }
        ledger.persistence = Some(LedgerPersistence {
            store,
            wal,
            generation,
            wal_records,
            wal_bytes,
            _claim: claim,
        });
        if wal_records >= LEDGER_COMPACT_RECORDS_THRESHOLD
            || wal_bytes >= LEDGER_COMPACT_BYTES_THRESHOLD as u64
        {
            ledger.compact()?;
        }
        Ok(ledger)
    }

    /// Whether this ledger persists mutations to a store.
    #[must_use]
    pub const fn is_persistent(&self) -> bool {
        self.persistence.is_some()
    }

    /// Writes a snapshot and rotates the WAL generation.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError`] for encode/store failures; on failure before the
    /// snapshot rename the previous WAL/generation remains active.
    pub fn compact(&mut self) -> Result<(), LedgerError> {
        if self.persistence.is_none() {
            return Ok(());
        }
        let snapshot = LedgerSnapshot {
            schema: LEDGER_SNAPSHOT_SCHEMA_V1,
            journal: self.journal.clone(),
            slashed_total: self.slashed_total,
        };
        let bytes = codec::encode(&snapshot).map_err(|err| {
            LedgerError::Persistence(format!("ledger snapshot encode failed: {err}"))
        })?;
        let Some(persistence) = self.persistence.as_mut() else {
            return Ok(());
        };
        let last_seq = persistence
            .wal
            .next_seq()
            .checked_sub(1)
            .ok_or_else(|| LedgerError::Corrupt("ledger WAL sequence underflow".to_owned()))?;
        let new_generation = persistence
            .generation
            .checked_add(1)
            .ok_or_else(|| LedgerError::Corrupt("ledger generation overflow".to_owned()))?;
        let first_seq = last_seq
            .checked_add(1)
            .ok_or_else(|| LedgerError::Corrupt("ledger WAL sequence overflow".to_owned()))?;
        let new_name = format!("ledger.{new_generation}.wal");
        let new_wal = persistence
            .store
            .create_wal(
                &new_name,
                MAX_LEDGER_WAL_RECORD_BYTES,
                MAX_LEDGER_WAL_BYTES,
                first_seq,
            )
            .map_err(map_store_error)?;
        if let Err(error) =
            persistence
                .store
                .write_snapshot(LEDGER_SNAPSHOT_FILE, new_generation, last_seq, &bytes)
        {
            let _ = persistence.store.remove_file(&new_name);
            return Err(map_store_error(error));
        }
        let old_name = format!("ledger.{}.wal", persistence.generation);
        persistence.wal = new_wal;
        persistence.generation = new_generation;
        persistence.wal_records = 0;
        persistence.wal_bytes = 0;
        let _ = persistence.store.remove_file(&old_name);
        Ok(())
    }

    fn persist_entries(&mut self, entries: &[JournalEntry]) -> Result<(), LedgerError> {
        if self.persistence.is_none() {
            return Ok(());
        }
        let record = LedgerWalRecord {
            schema: LEDGER_WAL_SCHEMA_V1,
            entries: entries.to_vec(),
        };
        let bytes = codec::encode(&record).map_err(|err| {
            LedgerError::Persistence(format!("ledger WAL record encode failed: {err}"))
        })?;
        if bytes.len() > MAX_LEDGER_WAL_RECORD_BYTES {
            return Err(LedgerError::Corrupt(format!(
                "ledger WAL record {} bytes exceeds limit {MAX_LEDGER_WAL_RECORD_BYTES}",
                bytes.len()
            )));
        }
        let needs_compact = self.persistence.as_ref().is_some_and(|persistence| {
            persistence.wal_records >= LEDGER_COMPACT_RECORDS_THRESHOLD
                || persistence.wal_bytes.saturating_add(bytes.len() as u64)
                    > LEDGER_COMPACT_BYTES_THRESHOLD as u64
                || persistence.wal_bytes.saturating_add(bytes.len() as u64)
                    > MAX_LEDGER_WAL_BYTES as u64
        });
        if needs_compact {
            self.compact()?;
        }
        let Some(persistence) = self.persistence.as_mut() else {
            return Ok(());
        };
        persistence.wal.append(&bytes).map_err(map_store_error)?;
        persistence.wal_records += 1;
        persistence.wal_bytes = persistence.wal_bytes.saturating_add(bytes.len() as u64);
        Ok(())
    }

    /// Returns a copy of `node`'s account (zero account when unknown).
    #[must_use]
    pub fn account(&self, node: NodeId) -> Account {
        self.accounts.get(&node).copied().unwrap_or_default()
    }

    /// Append-only journal of every operation applied so far.
    #[must_use]
    pub fn journal(&self) -> &[JournalEntry] {
        &self.journal
    }

    /// Total credits burned by slashing.
    #[must_use]
    pub const fn slashed_total(&self) -> u64 {
        self.slashed_total
    }

    fn entry(&mut self, node: NodeId) -> &mut Account {
        self.accounts.entry(node).or_default()
    }

    fn validate_entry(&self, entry: &JournalEntry) -> Result<(), LedgerError> {
        match *entry {
            JournalEntry::StarterGrant { node, amount } => {
                check_amount(amount)?;
                if self.account(node).starter != 0 {
                    return Err(LedgerError::StarterAlreadyGranted(node));
                }
            }
            JournalEntry::Earn { node, amount } => {
                check_amount(amount)?;
                self.account(node)
                    .earned
                    .checked_add(amount)
                    .ok_or(LedgerError::Overflow)?;
            }
            JournalEntry::Spend { node, amount } => {
                check_amount(amount)?;
                let account = self.account(node);
                let available = account.available();
                if available < amount {
                    return Err(LedgerError::InsufficientCredits {
                        available,
                        needed: amount,
                    });
                }
                account
                    .spent
                    .checked_add(amount)
                    .ok_or(LedgerError::Overflow)?;
            }
            JournalEntry::LockStake { node, amount } => {
                check_amount(amount)?;
                let account = self.account(node);
                let available = account.available();
                if available < amount {
                    return Err(LedgerError::StakeLockExceedsAvailable { available, amount });
                }
                account
                    .stake_locked
                    .checked_add(amount)
                    .ok_or(LedgerError::Overflow)?;
            }
            JournalEntry::UnlockStake { node, amount } => {
                check_amount(amount)?;
                let locked = self.account(node).stake_locked;
                if locked < amount {
                    return Err(LedgerError::UnlockExceedsLocked { locked, amount });
                }
            }
            JournalEntry::Slash { node, amount } => {
                check_amount(amount)?;
                let account = self.account(node);
                if account.stake_locked < amount {
                    return Err(LedgerError::SlashExceedsStake {
                        locked: account.stake_locked,
                        amount,
                    });
                }
                self.slashed_total
                    .checked_add(amount)
                    .ok_or(LedgerError::Overflow)?;
                account
                    .slashed
                    .checked_add(amount)
                    .ok_or(LedgerError::Overflow)?;
            }
        }
        Ok(())
    }

    fn apply_entry_unchecked(&mut self, entry: &JournalEntry) {
        match *entry {
            JournalEntry::StarterGrant { node, amount } => {
                self.entry(node).starter = amount;
            }
            JournalEntry::Earn { node, amount } => {
                self.entry(node).earned += amount;
            }
            JournalEntry::Spend { node, amount } => {
                self.entry(node).spent += amount;
            }
            JournalEntry::LockStake { node, amount } => {
                self.entry(node).stake_locked += amount;
            }
            JournalEntry::UnlockStake { node, amount } => {
                self.entry(node).stake_locked -= amount;
            }
            JournalEntry::Slash { node, amount } => {
                {
                    let account = self.entry(node);
                    account.stake_locked -= amount;
                    account.slashed += amount;
                }
                self.slashed_total += amount;
            }
        }
        self.journal.push(entry.clone());
    }

    fn apply_entry_checked(&mut self, entry: &JournalEntry) -> Result<(), LedgerError> {
        self.validate_entry(entry)?;
        self.apply_entry_unchecked(entry);
        Ok(())
    }

    /// Grants one-time starter credit to `node`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::StarterAlreadyGranted`],
    /// [`LedgerError::Overflow`], or a persistence error.
    pub fn grant_starter(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::StarterGrant { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }

    /// Credits verified work to `node`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::Overflow`], or a
    /// persistence error.
    pub fn earn(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::Earn { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }

    /// Spends `amount` from `node`'s available credits.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::InsufficientCredits`],
    /// [`LedgerError::Overflow`], or a persistence error.
    pub fn spend(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::Spend { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }

    /// Atomically pays `worker` for verified work from `payer`.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::SelfSettlement`] when `payer == worker`,
    /// [`LedgerError::ZeroAmount`], [`LedgerError::InsufficientCredits`],
    /// [`LedgerError::Overflow`], or a persistence error. The operation is
    /// atomic: on any error neither account nor the journal is modified.
    pub fn settle_work(
        &mut self,
        payer: NodeId,
        worker: NodeId,
        amount: u64,
    ) -> Result<(), LedgerError> {
        check_amount(amount)?;
        if payer == worker {
            return Err(LedgerError::SelfSettlement);
        }
        let entries = [
            JournalEntry::Spend {
                node: payer,
                amount,
            },
            JournalEntry::Earn {
                node: worker,
                amount,
            },
        ];
        for entry in &entries {
            self.validate_entry(entry)?;
        }
        self.persist_entries(&entries)?;
        for entry in &entries {
            self.apply_entry_unchecked(entry);
        }
        Ok(())
    }

    /// Atomically pays multiple workers for verified work from `payer`.
    ///
    /// Payments are validated in order (zero amount, self-settlement,
    /// duplicate aggregation, total), duplicate workers are aggregated in
    /// first-seen order, and the batch is applied only after all checks
    /// succeed. An empty slice is a no-op. On success one `Spend` entry for
    /// the total is journaled, followed by one `Earn` per unique worker in
    /// first-seen order.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::SelfSettlement`],
    /// [`LedgerError::Overflow`], [`LedgerError::InsufficientCredits`], or a
    /// persistence error without mutating accounts or the journal.
    pub fn settle_work_batch(
        &mut self,
        payer: NodeId,
        payments: &[(NodeId, u64)],
    ) -> Result<(), LedgerError> {
        if payments.is_empty() {
            return Ok(());
        }
        let mut aggregated: Vec<(NodeId, u64)> = Vec::new();
        let mut total = 0u64;
        for &(worker, amount) in payments {
            check_amount(amount)?;
            if payer == worker {
                return Err(LedgerError::SelfSettlement);
            }
            if let Some((_, sum)) = aggregated.iter_mut().find(|(node, _)| *node == worker) {
                *sum = sum.checked_add(amount).ok_or(LedgerError::Overflow)?;
            } else {
                aggregated.push((worker, amount));
            }
            total = total.checked_add(amount).ok_or(LedgerError::Overflow)?;
        }
        let payer_account = self.account(payer);
        let available = payer_account.available();
        if available < total {
            return Err(LedgerError::InsufficientCredits {
                available,
                needed: total,
            });
        }
        payer_account
            .spent
            .checked_add(total)
            .ok_or(LedgerError::Overflow)?;
        for &(worker, amount) in &aggregated {
            self.account(worker)
                .earned
                .checked_add(amount)
                .ok_or(LedgerError::Overflow)?;
        }
        let mut entries = Vec::with_capacity(1 + aggregated.len());
        entries.push(JournalEntry::Spend {
            node: payer,
            amount: total,
        });
        for (worker, amount) in aggregated {
            entries.push(JournalEntry::Earn {
                node: worker,
                amount,
            });
        }
        self.persist_entries(&entries)?;
        for entry in &entries {
            self.apply_entry_unchecked(entry);
        }
        Ok(())
    }

    /// Locks `amount` of `node`'s available credits as stake.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::StakeLockExceedsAvailable`],
    /// [`LedgerError::Overflow`], or a persistence error.
    pub fn lock_stake(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::LockStake { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }

    /// Unlocks `amount` of `node`'s locked stake.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::UnlockExceedsLocked`],
    /// or a persistence error.
    pub fn unlock_stake(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::UnlockStake { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }

    /// Burns `amount` of `node`'s locked stake (slashing).
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::ZeroAmount`], [`LedgerError::SlashExceedsStake`],
    /// [`LedgerError::Overflow`], or a persistence error.
    pub fn slash(&mut self, node: NodeId, amount: u64) -> Result<(), LedgerError> {
        let entry = JournalEntry::Slash { node, amount };
        self.validate_entry(&entry)?;
        self.persist_entries(std::slice::from_ref(&entry))?;
        self.apply_entry_unchecked(&entry);
        Ok(())
    }
}

fn check_amount(amount: u64) -> Result<(), LedgerError> {
    if amount == 0 {
        return Err(LedgerError::ZeroAmount);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(byte: u8) -> NodeId {
        NodeId::new([byte; 32])
    }

    #[test]
    fn starter_is_granted_once() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 1_000).expect("grant");
        assert_eq!(ledger.account(alice).available(), 1_000);
        assert!(matches!(
            ledger.grant_starter(alice, 1_000),
            Err(LedgerError::StarterAlreadyGranted(id)) if id == alice
        ));
        assert_eq!(ledger.journal().len(), 1);
    }

    #[test]
    fn settle_moves_credits_and_records_journal() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.settle_work(payer, worker, 288).expect("settle");

        assert_eq!(
            ledger.account(payer),
            Account {
                earned: 0,
                starter: 1_000,
                spent: 288,
                stake_locked: 0,
                slashed: 0,
            }
        );
        assert_eq!(ledger.account(payer).available(), 712);
        assert_eq!(ledger.account(worker).earned, 288);
        assert_eq!(ledger.account(worker).available(), 288);
        assert_eq!(
            ledger.journal(),
            &[
                JournalEntry::StarterGrant {
                    node: payer,
                    amount: 1_000
                },
                JournalEntry::Spend {
                    node: payer,
                    amount: 288
                },
                JournalEntry::Earn {
                    node: worker,
                    amount: 288
                },
            ]
        );
    }

    #[test]
    fn overspending_is_rejected_without_mutation() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().len();
        assert!(matches!(
            ledger.settle_work(payer, worker, 101),
            Err(LedgerError::InsufficientCredits {
                available: 100,
                needed: 101
            })
        ));
        assert_eq!(ledger.journal().len(), before);
        assert_eq!(ledger.account(worker).earned, 0);
    }

    #[test]
    fn self_settlement_and_zero_amounts_are_rejected() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 100).expect("grant");
        assert_eq!(
            ledger.settle_work(alice, alice, 10),
            Err(LedgerError::SelfSettlement)
        );
        assert_eq!(ledger.spend(alice, 0), Err(LedgerError::ZeroAmount));
        assert_eq!(ledger.earn(alice, 0), Err(LedgerError::ZeroAmount));
    }

    #[test]
    fn locked_stake_is_not_spendable_and_can_be_slashed() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.grant_starter(alice, 1_000).expect("grant");
        ledger.lock_stake(alice, 600).expect("lock");
        assert_eq!(ledger.account(alice).available(), 400);
        assert!(matches!(
            ledger.spend(alice, 401),
            Err(LedgerError::InsufficientCredits {
                available: 400,
                needed: 401
            })
        ));
        ledger.slash(alice, 250).expect("slash");
        assert_eq!(ledger.account(alice).stake_locked, 350);
        assert_eq!(ledger.slashed_total(), 250);
        assert_eq!(ledger.account(alice).available(), 400);

        assert_eq!(
            ledger.unlock_stake(alice, 351),
            Err(LedgerError::UnlockExceedsLocked {
                locked: 350,
                amount: 351
            })
        );
        ledger.unlock_stake(alice, 350).expect("unlock");
        assert_eq!(ledger.account(alice).available(), 750);
    }

    #[test]
    fn overflow_is_reported_not_wrapped() {
        let mut ledger = Ledger::new();
        let alice = node(1);
        ledger.earn(alice, u64::MAX).expect("max earn");
        assert_eq!(ledger.earn(alice, 1), Err(LedgerError::Overflow));
    }

    #[test]
    fn failed_settlement_is_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let worker = node(2);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.earn(worker, u64::MAX).expect("max earn");
        let journal_len = ledger.journal().len();

        // payer can afford it, but crediting the worker would overflow.
        assert_eq!(
            ledger.settle_work(payer, worker, 100),
            Err(LedgerError::Overflow)
        );
        assert_eq!(ledger.account(payer).available(), 1_000);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.account(worker).earned, u64::MAX);
        assert_eq!(ledger.journal().len(), journal_len);
    }

    #[test]
    fn settle_work_batch_aggregates_duplicates_and_journals_exact() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger
            .settle_work_batch(payer, &[(w1, 100), (w2, 50), (w1, 25)])
            .expect("batch");
        assert_eq!(ledger.account(payer).spent, 175);
        assert_eq!(ledger.account(payer).available(), 825);
        assert_eq!(ledger.account(w1).earned, 125);
        assert_eq!(ledger.account(w2).earned, 50);
        assert_eq!(
            ledger.journal(),
            &[
                JournalEntry::StarterGrant {
                    node: payer,
                    amount: 1_000
                },
                JournalEntry::Spend {
                    node: payer,
                    amount: 175
                },
                JournalEntry::Earn {
                    node: w1,
                    amount: 125
                },
                JournalEntry::Earn {
                    node: w2,
                    amount: 50
                },
            ]
        );
    }

    #[test]
    fn settle_work_batch_empty_is_noop() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().to_vec();
        let before_payer = ledger.account(payer);
        ledger.settle_work_batch(payer, &[]).expect("empty");
        assert_eq!(ledger.account(payer), before_payer);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.journal(), before.as_slice());
    }

    #[test]
    fn settle_work_batch_zero_and_self_rejected_atomically() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 100).expect("grant");
        let before_journal = ledger.journal().to_vec();
        let before_payer = ledger.account(payer);
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (w2, 0)]),
            Err(LedgerError::ZeroAmount)
        );
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (payer, 5)]),
            Err(LedgerError::SelfSettlement)
        );
        assert_eq!(ledger.account(payer), before_payer);
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, 0);
        assert_eq!(ledger.journal(), before_journal.as_slice());
    }

    #[test]
    fn settle_work_batch_insufficient_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 100).expect("grant");
        let before = ledger.journal().to_vec();
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 60), (w2, 50), (w1, 1)]),
            Err(LedgerError::InsufficientCredits {
                available: 100,
                needed: 111
            })
        );
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, 0);
        assert_eq!(ledger.journal(), before.as_slice());
    }

    #[test]
    fn settle_work_batch_overflow_aggregate_total_and_earn_atomic() {
        let mut ledger = Ledger::new();
        let payer = node(1);
        let w1 = node(2);
        let w2 = node(3);
        ledger.grant_starter(payer, 1_000).expect("grant");
        ledger.earn(w2, u64::MAX).expect("near max");
        let before = ledger.journal().to_vec();
        // Pre-existing earn overflow for w2 leaves w1 and payer untouched.
        assert_eq!(
            ledger.settle_work_batch(payer, &[(w1, 10), (w2, 5)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(ledger.account(w1).earned, 0);
        assert_eq!(ledger.account(w2).earned, u64::MAX);
        assert_eq!(ledger.account(payer).spent, 0);
        assert_eq!(ledger.journal(), before.as_slice());

        // Duplicate-worker aggregate overflow on a fresh worker: the pair sum
        // itself overflows u64 before any earned balance is considered.
        let mut dup = Ledger::new();
        let payer_d = node(10);
        let worker_d = node(11);
        dup.grant_starter(payer_d, 1_000).expect("grant");
        let dup_before = dup.journal().to_vec();
        assert_eq!(
            dup.settle_work_batch(payer_d, &[(worker_d, u64::MAX), (worker_d, 1)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(dup.account(worker_d).earned, 0);
        assert_eq!(dup.account(payer_d).spent, 0);
        assert_eq!(dup.journal(), dup_before.as_slice());

        // Zero/self errors take precedence over later insufficient credits.
        let mut precedence = Ledger::new();
        let zero_self = node(99);
        let zero_before_self = precedence.settle_work_batch(zero_self, &[(zero_self, 0)]);
        assert_eq!(zero_before_self, Err(LedgerError::ZeroAmount));
        let zero_before_insufficient =
            precedence.settle_work_batch(node(1), &[(node(2), 1), (node(3), 0)]);
        assert_eq!(zero_before_insufficient, Err(LedgerError::ZeroAmount));
        let self_before_insufficient =
            precedence.settle_work_batch(node(1), &[(node(2), 1), (node(1), 1)]);
        assert_eq!(self_before_insufficient, Err(LedgerError::SelfSettlement));
        assert!(precedence.journal().is_empty());

        // Total overflow across distinct workers is checked before credits.
        let mut total = Ledger::new();
        let payer_t = node(20);
        assert_eq!(
            total.settle_work_batch(payer_t, &[(w1, u64::MAX), (w2, 1)]),
            Err(LedgerError::Overflow)
        );
        assert_eq!(total.account(payer_t).spent, 0);
        assert_eq!(total.account(w1).earned, 0);
        assert_eq!(total.account(w2).earned, 0);
        assert!(total.journal().is_empty());
    }
}

#[cfg(test)]
mod persistence_tests;
