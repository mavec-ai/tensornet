use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tensornet_core::{NodeId, codec};
use tensornet_store::{Store, StoreError};

use crate::{
    Account, JournalEntry, LEDGER_COMPACT_BYTES_THRESHOLD, LEDGER_COMPACT_RECORDS_THRESHOLD,
    LEDGER_SNAPSHOT_SCHEMA_V1, LEDGER_WAL_SCHEMA_V1, Ledger, LedgerError, LedgerSnapshot,
    LedgerWalRecord, MAX_LEDGER_WAL_RECORD_BYTES,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "tensornet-ledger-persist-{}-{}-{}",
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

fn node(byte: u8) -> NodeId {
    NodeId::new([byte; 32])
}

fn unique_node(index: u32) -> NodeId {
    let mut bytes = [0u8; 32];
    bytes[0..4].copy_from_slice(&index.to_be_bytes());
    NodeId::new(bytes)
}

fn open_store(path: &Path) -> Arc<Store> {
    Arc::new(Store::open(path).expect("open store"))
}

fn write_private(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).expect("write");
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod");
}

#[test]
fn persistent_ledger_roundtrips_accounts_journal_and_slash() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let worker = node(2);
    let other = node(3);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open ledger");
    assert!(ledger.is_persistent());
    ledger.grant_starter(payer, 10_000).expect("grant");
    ledger.earn(worker, 500).expect("earn");
    ledger.spend(payer, 100).expect("spend");
    ledger.lock_stake(worker, 400).expect("lock");
    ledger.slash(worker, 150).expect("slash");
    ledger.unlock_stake(worker, 100).expect("unlock");
    ledger.settle_work(payer, other, 250).expect("settle");
    ledger
        .settle_work_batch(payer, &[(worker, 25), (other, 75), (worker, 5)])
        .expect("batch");
    let accounts = [payer, worker, other].map(|id| (id, ledger.account(id)));
    let journal = ledger.journal().to_vec();
    let slashed_total = ledger.slashed_total();
    drop(ledger);

    let mut reopened = Ledger::open(Arc::clone(&store)).expect("reopen");
    for (id, account) in accounts {
        assert_eq!(reopened.account(id), account);
    }
    assert_eq!(reopened.journal(), journal.as_slice());
    assert_eq!(reopened.slashed_total(), slashed_total);
    assert_eq!(
        reopened.grant_starter(payer, 10_000),
        Err(LedgerError::StarterAlreadyGranted(payer))
    );
    let before = reopened.journal().to_vec();
    drop(reopened);
    let reopened = Ledger::open(Arc::clone(&store)).expect("reopen again");
    assert_eq!(reopened.journal(), before.as_slice());
    assert_eq!(reopened.account(payer), accounts[0].1);
}

#[test]
fn failed_mutations_are_not_persisted() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let worker = node(2);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 100).expect("grant");
    let before_journal = ledger.journal().to_vec();
    let before_payer = ledger.account(payer);
    assert_eq!(ledger.spend(payer, 0), Err(LedgerError::ZeroAmount));
    assert_eq!(ledger.earn(worker, 0), Err(LedgerError::ZeroAmount));
    assert_eq!(
        ledger.spend(payer, 101),
        Err(LedgerError::InsufficientCredits {
            available: 100,
            needed: 101
        })
    );
    assert_eq!(
        ledger.settle_work(payer, payer, 10),
        Err(LedgerError::SelfSettlement)
    );
    assert_eq!(
        ledger.lock_stake(payer, 101),
        Err(LedgerError::StakeLockExceedsAvailable {
            available: 100,
            amount: 101
        })
    );
    assert_eq!(
        ledger.unlock_stake(payer, 1),
        Err(LedgerError::UnlockExceedsLocked {
            locked: 0,
            amount: 1
        })
    );
    assert_eq!(
        ledger.slash(payer, 1),
        Err(LedgerError::SlashExceedsStake {
            locked: 0,
            amount: 1
        })
    );
    assert_eq!(
        ledger.grant_starter(payer, 100),
        Err(LedgerError::StarterAlreadyGranted(payer))
    );
    ledger.earn(worker, u64::MAX).expect("max earn");
    assert_eq!(ledger.earn(worker, 1), Err(LedgerError::Overflow));
    assert_eq!(ledger.journal().len(), before_journal.len() + 1);
    assert_eq!(ledger.account(payer), before_payer);
    assert_eq!(ledger.account(worker).earned, u64::MAX);
    let journal = ledger.journal().to_vec();
    drop(ledger);

    let reopened = Ledger::open(Arc::clone(&store)).expect("reopen");
    assert_eq!(reopened.account(payer), before_payer);
    assert_eq!(reopened.account(worker).earned, u64::MAX);
    assert_eq!(reopened.journal(), journal.as_slice());
}

#[test]
fn batch_settlement_is_one_atomic_wal_record() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let w1 = node(2);
    let w2 = node(3);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 1_000).expect("grant");
    ledger.settle_work(payer, w1, 100).expect("settle");
    let before_journal = ledger.journal().to_vec();
    let before_payer = ledger.account(payer);
    let before_w1 = ledger.account(w1);
    let before_w2 = ledger.account(w2);
    ledger
        .settle_work_batch(payer, &[(w1, 200), (w2, 300)])
        .expect("batch");
    assert_eq!(ledger.journal().len(), before_journal.len() + 3);
    drop(ledger);

    // Truncate the last WAL record (the batch) and verify no partial Spend/Earn survives.
    let wal_path = state.join("ledger.0.wal");
    let bytes = fs::read(&wal_path).expect("read wal");
    let mut wal = store
        .open_wal(
            "ledger.0.wal",
            MAX_LEDGER_WAL_RECORD_BYTES,
            16 * 1024 * 1024,
            1,
        )
        .expect("open wal");
    let replay = wal.replay().expect("replay");
    assert_eq!(replay.records.len(), 3, "grant + settle + batch");
    let last = replay.records.last().expect("last");
    let last_len = 84 + last.payload.len();
    drop(wal);
    let cut = bytes.len() - last_len;
    fs::OpenOptions::new()
        .write(true)
        .open(&wal_path)
        .expect("open truncate")
        .set_len(cut as u64)
        .expect("truncate");

    let reopened = Ledger::open(Arc::clone(&store)).expect("reopen");
    assert_eq!(reopened.journal(), before_journal.as_slice());
    assert_eq!(reopened.account(payer), before_payer);
    assert_eq!(reopened.account(w1), before_w1);
    assert_eq!(reopened.account(w2), before_w2);
}

#[test]
fn compact_rotates_generation_and_reopen_matches() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let worker = node(2);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 1_000).expect("grant");
    ledger.settle_work(payer, worker, 100).expect("settle");
    let old_wal = fs::read(state.join("ledger.0.wal")).expect("old wal");
    ledger.compact().expect("compact");
    assert!(state.join("ledger.snapshot").exists());
    assert!(state.join("ledger.1.wal").exists());
    assert!(!state.join("ledger.0.wal").exists());
    ledger.settle_work(payer, worker, 50).expect("post compact");
    let expected_payer = ledger.account(payer);
    let expected_worker = ledger.account(worker);
    let expected_journal = ledger.journal().to_vec();
    drop(ledger);

    // Crash simulation: old generation WAL still present alongside new snapshot.
    write_private(&state.join("ledger.0.wal"), &old_wal);
    let mut reopened = Ledger::open(Arc::clone(&store)).expect("reopen with old wal");
    assert_eq!(reopened.account(payer), expected_payer);
    assert_eq!(reopened.account(worker), expected_worker);
    assert_eq!(reopened.journal(), expected_journal.as_slice());
    reopened
        .settle_work(payer, worker, 25)
        .expect("append gen1");
    drop(reopened);

    // Orphan empty new-generation WAL before snapshot is tolerated and reused.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut ledger2 = Ledger::open(Arc::clone(&store2)).expect("open2");
    ledger2.grant_starter(payer, 1_000).expect("grant2");
    write_private(&state2.join("ledger.1.wal"), b"");
    drop(ledger2);
    let mut reopened2 = Ledger::open(Arc::clone(&store2)).expect("reopen orphan");
    assert_eq!(reopened2.account(payer).starter, 1_000);
    reopened2.compact().expect("compact reuses orphan");
    assert!(state2.join("ledger.snapshot").exists());
    assert!(state2.join("ledger.1.wal").exists());
}

#[test]
fn automatic_compaction_bounds_wal() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let worker = node(2);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 1_000_000).expect("grant");
    for _ in 0..(LEDGER_COMPACT_RECORDS_THRESHOLD - 1) {
        ledger.earn(worker, 1).expect("earn");
    }
    assert!(!state.join("ledger.snapshot").exists());
    ledger.earn(worker, 1).expect("trigger compact");
    assert!(state.join("ledger.snapshot").exists());
    assert!(state.join("ledger.1.wal").exists());
    let expected_worker = ledger.account(worker);
    let expected_journal = ledger.journal().to_vec();
    drop(ledger);

    let reopened = Ledger::open(Arc::clone(&store)).expect("reopen");
    assert_eq!(reopened.account(worker), expected_worker);
    assert_eq!(reopened.journal(), expected_journal.as_slice());

    // Byte threshold: a large batch record triggers compaction before the next mutation.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut ledger2 = Ledger::open(Arc::clone(&store2)).expect("open2");
    ledger2.grant_starter(payer, 1_000_000).expect("grant2");
    let payments: Vec<(NodeId, u64)> = (0..2_000).map(|i| (unique_node(i), 1)).collect();
    ledger2.settle_work_batch(payer, &payments).expect("batch");
    // The batch record itself exceeds the byte threshold, so compaction runs
    // before appending it; the next mutation compacts again.
    assert!(state2.join("ledger.snapshot").exists());
    assert!(state2.join("ledger.1.wal").exists());
    assert!(
        fs::metadata(state2.join("ledger.1.wal"))
            .expect("wal meta")
            .len()
            > LEDGER_COMPACT_BYTES_THRESHOLD as u64
    );
    ledger2.earn(worker, 1).expect("trigger byte compact");
    assert!(state2.join("ledger.2.wal").exists());
    assert!(
        fs::metadata(state2.join("ledger.2.wal"))
            .expect("wal2 meta")
            .len()
            < LEDGER_COMPACT_BYTES_THRESHOLD as u64
    );
    let expected = ledger2.account(payer);
    let expected_worker2 = ledger2.account(worker);
    let expected_journal2 = ledger2.journal().to_vec();
    drop(ledger2);
    let reopened2 = Ledger::open(Arc::clone(&store2)).expect("reopen2");
    assert_eq!(reopened2.account(payer), expected);
    assert_eq!(reopened2.account(worker), expected_worker2);
    assert_eq!(reopened2.journal(), expected_journal2.as_slice());
}

#[test]
fn compact_failure_atomicity_and_open_compaction() {
    let payer = node(1);
    let worker = node(2);

    // Explicit compact pre-rename failure leaves state and WAL untouched.
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 1_000).expect("grant");
    ledger.settle_work(payer, worker, 100).expect("settle");
    let expected_payer = ledger.account(payer);
    let expected_worker = ledger.account(worker);
    let expected_journal = ledger.journal().to_vec();
    let wal0_before = fs::read(state.join("ledger.0.wal")).expect("wal0");
    fs::create_dir(state.join("ledger.snapshot")).expect("block snapshot");
    assert!(matches!(ledger.compact(), Err(LedgerError::Persistence(_))));
    assert_eq!(ledger.account(payer), expected_payer);
    assert_eq!(ledger.account(worker), expected_worker);
    assert_eq!(ledger.journal(), expected_journal.as_slice());
    assert!(!state.join("ledger.1.wal").exists());
    assert_eq!(
        fs::read(state.join("ledger.0.wal")).expect("wal0"),
        wal0_before
    );
    fs::remove_dir(state.join("ledger.snapshot")).expect("unblock");
    ledger.compact().expect("compact after unblock");
    let snapshot = store
        .read_snapshot("ledger.snapshot", 1024 * 1024)
        .expect("read snapshot")
        .expect("snapshot present");
    assert_eq!(snapshot.generation, 1);
    assert_eq!(snapshot.last_seq, 2);
    drop(ledger);

    // Threshold-crossing mutation compacts first; failure leaves no mutation
    // and no new WAL, and retry succeeds.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut ledger2 = Ledger::open(Arc::clone(&store2)).expect("open2");
    ledger2.grant_starter(payer, 1_000_000).expect("grant2");
    for _ in 0..(LEDGER_COMPACT_RECORDS_THRESHOLD - 1) {
        ledger2.earn(worker, 1).expect("earn2");
    }
    assert_eq!(ledger2.journal().len(), LEDGER_COMPACT_RECORDS_THRESHOLD);
    let before_account = ledger2.account(worker);
    let before_journal = ledger2.journal().to_vec();
    let wal_before = fs::read(state2.join("ledger.0.wal")).expect("wal0-2");
    fs::create_dir(state2.join("ledger.snapshot")).expect("block snapshot2");
    assert!(matches!(
        ledger2.earn(worker, 1),
        Err(LedgerError::Persistence(_))
    ));
    assert_eq!(ledger2.account(worker), before_account);
    assert_eq!(ledger2.journal(), before_journal.as_slice());
    assert!(!state2.join("ledger.1.wal").exists());
    assert_eq!(
        fs::read(state2.join("ledger.0.wal")).expect("wal0-2"),
        wal_before
    );
    fs::remove_dir(state2.join("ledger.snapshot")).expect("unblock2");
    ledger2.earn(worker, 1).expect("retry earn");
    assert!(state2.join("ledger.snapshot").exists());
    assert!(state2.join("ledger.1.wal").exists());
    assert_eq!(
        ledger2.journal().len(),
        LEDGER_COMPACT_RECORDS_THRESHOLD + 1
    );
    let expected_worker = ledger2.account(worker);
    let expected_journal = ledger2.journal().to_vec();
    drop(ledger2);
    let reopened_after_retry = Ledger::open(Arc::clone(&store2)).expect("reopen after retry");
    assert_eq!(reopened_after_retry.account(worker), expected_worker);
    assert_eq!(reopened_after_retry.journal(), expected_journal.as_slice());
    drop(reopened_after_retry);

    // Reopening at the threshold compacts on open.
    let temp3 = TempDir::new();
    let state3 = temp3.state();
    let store3 = open_store(&state3);
    let mut ledger3 = Ledger::open(Arc::clone(&store3)).expect("open3");
    ledger3.grant_starter(payer, 1_000_000).expect("grant3");
    for _ in 0..(LEDGER_COMPACT_RECORDS_THRESHOLD - 1) {
        ledger3.earn(worker, 1).expect("earn3");
    }
    let expected_journal3 = ledger3.journal().to_vec();
    let expected_worker3 = ledger3.account(worker);
    drop(ledger3);
    let reopened = Ledger::open(Arc::clone(&store3)).expect("reopen3");
    assert_eq!(reopened.journal(), expected_journal3.as_slice());
    assert_eq!(reopened.account(worker), expected_worker3);
    let snapshot3 = store3
        .read_snapshot("ledger.snapshot", 1024 * 1024)
        .expect("read snapshot3")
        .expect("snapshot present");
    assert_eq!(snapshot3.generation, 1);
    assert_eq!(snapshot3.last_seq, LEDGER_COMPACT_RECORDS_THRESHOLD as u64);
    drop(reopened);

    // Same-process claim blocks a second ledger on the same store.
    let mut first = Ledger::open(Arc::clone(&store3)).expect("first claim");
    assert!(matches!(
        Ledger::open(Arc::clone(&store3)),
        Err(LedgerError::Persistence(_))
    ));
    drop(first);
    first = Ledger::open(Arc::clone(&store3)).expect("claim after drop");
    drop(first);
}

#[test]
fn corrupt_snapshot_and_wal_fail_closed() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let payer = node(1);
    let worker = node(2);

    let mut ledger = Ledger::open(Arc::clone(&store)).expect("open");
    ledger.grant_starter(payer, 1_000).expect("grant");
    ledger.settle_work(payer, worker, 100).expect("settle");
    ledger.compact().expect("compact");
    ledger.settle_work(payer, worker, 50).expect("post compact");
    drop(ledger);

    let snapshot = fs::read(state.join("ledger.snapshot")).expect("snapshot");
    let wal = fs::read(state.join("ledger.1.wal")).expect("wal");

    // Tampered snapshot magic/version/reserved/length/checksum/payload.
    for (label, mutate) in [
        ("magic", 0usize),
        ("version_hi", 4usize),
        ("version_lo", 5usize),
        ("reserved", 6usize),
        ("length", 27usize),
        ("checksum", 28usize),
        ("payload", snapshot.len() - 1),
    ] {
        let mut tampered = snapshot.clone();
        tampered[mutate] ^= 0xff;
        write_private(&state.join("ledger.snapshot"), &tampered);
        let error = Ledger::open(Arc::clone(&store)).expect_err(label);
        assert!(
            matches!(error, LedgerError::Corrupt(_)),
            "{label}: {error:?}"
        );
        assert_eq!(
            fs::read(state.join("ledger.snapshot")).expect("unchanged"),
            tampered
        );
    }
    write_private(&state.join("ledger.snapshot"), &snapshot);

    // Tampered WAL magic/version/reserved/seq/length/header/frame/payload.
    for offset in [0usize, 4, 5, 7, 8, 16, 20, 52, 84] {
        let mut tampered = wal.clone();
        tampered[offset] ^= 0xff;
        write_private(&state.join("ledger.1.wal"), &tampered);
        let error = Ledger::open(Arc::clone(&store)).expect_err("tampered wal");
        assert!(
            matches!(error, LedgerError::Corrupt(_)),
            "offset {offset}: {error:?}"
        );
        assert_eq!(
            fs::read(state.join("ledger.1.wal")).expect("unchanged"),
            tampered
        );
    }
    write_private(&state.join("ledger.1.wal"), &wal);

    // Semantic invalid snapshot: Spend without credits.
    let bad_snapshot = LedgerSnapshot {
        schema: LEDGER_SNAPSHOT_SCHEMA_V1,
        journal: vec![JournalEntry::Spend {
            node: payer,
            amount: 10,
        }],
        slashed_total: 0,
    };
    let bytes = codec::encode(&bad_snapshot).expect("encode bad snapshot");
    store
        .write_snapshot("ledger.snapshot", 2, 0, &bytes)
        .expect("write bad snapshot");
    assert!(matches!(
        Ledger::open(Arc::clone(&store)),
        Err(LedgerError::Corrupt(_))
    ));
    // Restore valid snapshot and WAL.
    write_private(&state.join("ledger.snapshot"), &snapshot);
    write_private(&state.join("ledger.1.wal"), &wal);

    // Semantic invalid WAL record: Spend without credits.
    let bad_wal = LedgerWalRecord {
        schema: LEDGER_WAL_SCHEMA_V1,
        entries: vec![JournalEntry::Spend {
            node: node(99),
            amount: 10,
        }],
    };
    let bytes = codec::encode(&bad_wal).expect("encode bad wal");
    let mut wal_handle = store
        .open_wal(
            "ledger.1.wal",
            MAX_LEDGER_WAL_RECORD_BYTES,
            16 * 1024 * 1024,
            3,
        )
        .expect("open wal");
    wal_handle.replay().expect("replay");
    wal_handle.append(&bytes).expect("append bad record");
    drop(wal_handle);
    assert!(matches!(
        Ledger::open(Arc::clone(&store)),
        Err(LedgerError::Corrupt(_))
    ));

    // Invalid snapshot schema.
    let temp_schema = TempDir::new();
    let state_schema = temp_schema.state();
    let store_schema = open_store(&state_schema);
    let bad_schema_snapshot = LedgerSnapshot {
        schema: 2,
        journal: Vec::new(),
        slashed_total: 0,
    };
    store_schema
        .write_snapshot(
            "ledger.snapshot",
            0,
            0,
            &codec::encode(&bad_schema_snapshot).expect("encode"),
        )
        .expect("write schema snapshot");
    assert!(matches!(
        Ledger::open(Arc::clone(&store_schema)),
        Err(LedgerError::Corrupt(_))
    ));

    // Invalid WAL schema and empty entries.
    for bad_record in [
        LedgerWalRecord {
            schema: 2,
            entries: vec![JournalEntry::StarterGrant {
                node: payer,
                amount: 100,
            }],
        },
        LedgerWalRecord {
            schema: LEDGER_WAL_SCHEMA_V1,
            entries: Vec::new(),
        },
    ] {
        let temp_bad = TempDir::new();
        let state_bad = temp_bad.state();
        let store_bad = open_store(&state_bad);
        let mut handle = store_bad
            .open_wal(
                "ledger.0.wal",
                MAX_LEDGER_WAL_RECORD_BYTES,
                16 * 1024 * 1024,
                1,
            )
            .expect("open bad wal");
        handle.replay().expect("replay bad wal");
        handle
            .append(&codec::encode(&bad_record).expect("encode bad record"))
            .expect("append bad record");
        drop(handle);
        assert!(matches!(
            Ledger::open(Arc::clone(&store_bad)),
            Err(LedgerError::Corrupt(_))
        ));
    }

    // Sequence gap: first WAL record is seq 2 while first_seq is 1.
    let temp_gap = TempDir::new();
    let state_gap = temp_gap.state();
    let store_gap = open_store(&state_gap);
    let mut gap_handle = store_gap
        .open_wal(
            "ledger.0.wal",
            MAX_LEDGER_WAL_RECORD_BYTES,
            16 * 1024 * 1024,
            2,
        )
        .expect("open gap wal");
    gap_handle.replay().expect("replay gap wal");
    let valid_record = LedgerWalRecord {
        schema: LEDGER_WAL_SCHEMA_V1,
        entries: vec![JournalEntry::StarterGrant {
            node: payer,
            amount: 100,
        }],
    };
    gap_handle
        .append(&codec::encode(&valid_record).expect("encode"))
        .expect("append");
    drop(gap_handle);
    assert!(matches!(
        Ledger::open(Arc::clone(&store_gap)),
        Err(LedgerError::Corrupt(_))
    ));

    // Missing snapshot with a non-empty higher-generation WAL fails closed.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut wal2 = store2
        .open_wal(
            "ledger.1.wal",
            MAX_LEDGER_WAL_RECORD_BYTES,
            16 * 1024 * 1024,
            1,
        )
        .expect("open wal2");
    wal2.replay().expect("replay2");
    let valid = LedgerWalRecord {
        schema: LEDGER_WAL_SCHEMA_V1,
        entries: vec![JournalEntry::StarterGrant {
            node: payer,
            amount: 100,
        }],
    };
    wal2.append(&codec::encode(&valid).expect("encode"))
        .expect("append");
    drop(wal2);
    assert!(matches!(
        Ledger::open(Arc::clone(&store2)),
        Err(LedgerError::Corrupt(_))
    ));

    // Sequence overflow in snapshot last_seq fails closed without panic.
    let temp3 = TempDir::new();
    let state3 = temp3.state();
    let store3 = open_store(&state3);
    let snap = LedgerSnapshot {
        schema: LEDGER_SNAPSHOT_SCHEMA_V1,
        journal: Vec::new(),
        slashed_total: 0,
    };
    store3
        .write_snapshot(
            "ledger.snapshot",
            0,
            u64::MAX,
            &codec::encode(&snap).expect("encode"),
        )
        .expect("write max snapshot");
    assert!(matches!(
        Ledger::open(Arc::clone(&store3)),
        Err(LedgerError::Corrupt(_))
    ));
}

#[test]
fn locked_store_is_rejected() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let error = Store::open(&state).expect_err("second store must be locked");
    assert!(matches!(error, StoreError::Locked(_)));
    let _ = Ledger::open(store).expect("ledger opens on held store");
}

#[test]
fn ledger_accounts_and_journal_are_unchanged_without_persistence() {
    let mut ledger = Ledger::new();
    let payer = node(1);
    let worker = node(2);
    ledger.grant_starter(payer, 100).expect("grant");
    ledger.settle_work(payer, worker, 25).expect("settle");
    assert_eq!(
        ledger.account(payer),
        Account {
            earned: 0,
            starter: 100,
            spent: 25,
            stake_locked: 0,
            slashed: 0,
        }
    );
    assert_eq!(ledger.account(worker).earned, 25);
    assert!(!ledger.is_persistent());
}
