use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tensornet_core::{
    ChatMessage, Digest, GenerateRequest, RECEIPT_SCHEMA_V1, ReceiptBody, RequestId, codec,
};
use tensornet_crypto::{Identity, digest, messages_digest, sign_receipt};
use tensornet_engine::{Engine, MockEngine, mock_model};
use tensornet_store::{
    Store, StoreError, WAL_FRAME_CHECKSUM_DOMAIN, WAL_HEADER_BYTES, WAL_HEADER_CHECKSUM_DOMAIN,
    WAL_KIND_RECORD, WAL_MAGIC, WAL_VERSION,
};
use tensornet_trust::AuditSeed;

use crate::{
    AUDIT_RECORD_SCHEMA_V1, AUDIT_STORE_SCHEMA_V1, AuditError, AuditRecord, AuditStage, AuditStore,
    AuditStoreConfig, AuditStoreError, AuditTrace, AuditWalRecord, DeterministicReplay,
    MAX_AUDIT_STORE_RECORD_BYTES, MAX_AUDIT_STORE_RECORDS, MAX_AUDIT_WAL_BYTES,
    MAX_AUDIT_WAL_RECORD_BYTES, ReplayKind,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "tensornet-audit-store-{}-{}-{}",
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

fn request_id(index: u32) -> RequestId {
    RequestId::parse(format!("req-audit-{index}")).expect("request id")
}

fn mock_record(index: u32, max_tokens: u32) -> AuditRecord {
    let identity = Identity::from_seed([31u8; 32]);
    let model = mock_model();
    let messages = vec![ChatMessage::new("user", "hello tensornet")];
    let request_id = request_id(index);
    let engine = MockEngine::new();
    let request = GenerateRequest {
        request_id: request_id.clone(),
        model: model.id.clone(),
        messages: messages.clone(),
        max_tokens,
        context_tokens: 16,
    };
    let generation = futures_lite_block_on(engine.generate(&request)).expect("generate");
    let body = ReceiptBody {
        schema: RECEIPT_SCHEMA_V1,
        request_id: request_id.clone(),
        chunk: 0,
        layer_lo: 0,
        layer_hi: model.layers,
        model_digest: model.digest,
        engine_digest: Engine::engine_digest(&engine),
        input_digest: messages_digest(&messages).expect("messages digest"),
        output_digest: digest(generation.text.as_bytes()),
        accepted_tokens: generation.completion_tokens,
        nonce: [7u8; 16],
        issued_unix_ms: 1_000,
    };
    let receipt = sign_receipt(&identity, body).expect("sign receipt");
    let cost = u64::from(generation.completion_tokens) * u64::from(model.layers);
    AuditRecord {
        schema: AUDIT_RECORD_SCHEMA_V1,
        request_id: request_id.clone(),
        model,
        messages,
        context_tokens: 16,
        max_tokens,
        output: generation.text,
        prompt_tokens: generation.prompt_tokens,
        completion_tokens: generation.completion_tokens,
        cost,
        stages: vec![AuditStage {
            node: identity.node_id(),
            layer_lo: 0,
            layer_hi: mock_model().layers,
            cost,
            receipt,
        }],
        trace: AuditTrace::Whole,
        seed: AuditSeed::demo(&request_id),
    }
}

fn futures_lite_block_on<F: std::future::Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(future)
}

fn default_config() -> AuditStoreConfig {
    AuditStoreConfig {
        max_records: 16,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    }
}

#[test]
fn audit_store_roundtrips_dedupes_and_queries() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let record = mock_record(1, 5);
    let id = record.audit_id().expect("id");

    let mut audit = AuditStore::open(Arc::clone(&store), default_config()).expect("open");
    assert!(audit.is_empty());
    assert_eq!(audit.append(&record).expect("append"), id);
    assert_eq!(audit.len(), 1);
    assert_eq!(audit.get(&id), Some(&record));
    assert_eq!(audit.ids(), vec![id]);
    assert_eq!(
        audit.records().cloned().collect::<Vec<_>>(),
        vec![record.clone()]
    );
    assert_eq!(audit.export(), vec![record.clone()]);
    let wal_len = store.file_len("audit.0.wal").expect("len").unwrap();
    assert_eq!(audit.append(&record).expect("dedupe"), id);
    assert_eq!(audit.len(), 1);
    assert_eq!(
        store.file_len("audit.0.wal").expect("len").unwrap(),
        wal_len,
        "duplicate append must not grow the WAL"
    );
    drop(audit);

    let audit = AuditStore::open(Arc::clone(&store), default_config()).expect("reopen");
    assert_eq!(audit.len(), 1);
    assert_eq!(audit.get(&id), Some(&record));
    assert_eq!(audit.ids(), vec![id]);
    let report = futures_lite_block_on(audit.verify_record(&id, &DeterministicReplay))
        .expect("verify record");
    assert_eq!(report.kind, ReplayKind::WholeMock);
    let all = futures_lite_block_on(audit.verify_all(&DeterministicReplay));
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].0, id);
    assert_eq!(
        all[0].1.as_ref().expect("verify all").kind,
        ReplayKind::WholeMock
    );
    let missing: Digest = [0u8; 32];
    assert!(matches!(
        futures_lite_block_on(audit.verify_record(&missing, &DeterministicReplay)),
        Err(AuditStoreError::NotFound(_))
    ));
}

#[test]
fn audit_store_enforces_record_and_byte_caps_with_fifo_eviction() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();

    let config = AuditStoreConfig {
        max_records: 2,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), config).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    assert_eq!(audit.len(), 2);
    assert!(audit.get(&ids[0]).is_none());
    assert_eq!(audit.get(&ids[1]), Some(&records[1]));
    assert_eq!(audit.get(&ids[2]), Some(&records[2]));
    assert_eq!(audit.generation(), 0, "eviction alone must not compact");
    drop(audit);

    let audit = AuditStore::open(Arc::clone(&store), config).expect("reopen");
    assert_eq!(audit.len(), 2);
    assert_eq!(audit.ids(), vec![ids[1], ids[2]]);
    assert_eq!(audit.generation(), 1, "load eviction compacts");
    drop(audit);

    // Oversized record and invalid config (fresh store).
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let tiny = AuditStoreConfig {
        max_records: 2,
        max_bytes: 16,
        compact_records: 64,
        compact_bytes: 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store2), tiny).expect("open tiny");
    assert!(matches!(
        audit.append(&records[0]),
        Err(AuditStoreError::RecordTooLarge { .. })
    ));
    for bad in [
        AuditStoreConfig {
            max_records: 0,
            ..default_config()
        },
        AuditStoreConfig {
            max_bytes: 0,
            ..default_config()
        },
        AuditStoreConfig {
            compact_records: 0,
            ..default_config()
        },
        AuditStoreConfig {
            compact_bytes: 0,
            ..default_config()
        },
        AuditStoreConfig {
            max_bytes: usize::MAX,
            ..default_config()
        },
    ] {
        assert!(matches!(
            AuditStore::open(Arc::clone(&store2), bad),
            Err(AuditStoreError::Config(_))
        ));
    }
    const { assert!(MAX_AUDIT_STORE_RECORD_BYTES >= 8 * 1024 * 1024) };
}

#[test]
fn audit_store_compacts_on_threshold_not_every_eviction() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let config = AuditStoreConfig {
        max_records: 2,
        max_bytes: 1024 * 1024,
        compact_records: 4,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), config).expect("open");
    let records: Vec<AuditRecord> = (0..5).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    for record in &records[..4] {
        audit.append(record).expect("append");
    }
    assert_eq!(audit.generation(), 0);
    assert_eq!(audit.len(), 2);
    audit.append(&records[4]).expect("append 5");
    assert_eq!(audit.generation(), 1, "5th append compacts before writing");
    assert_eq!(audit.ids(), vec![ids[3], ids[4]]);
    assert!(state.join("audit.snapshot").exists());
    assert!(state.join("audit.1.wal").exists());
    assert!(!state.join("audit.0.wal").exists());
    drop(audit);
    let audit = AuditStore::open(Arc::clone(&store), config).expect("reopen");
    assert_eq!(audit.ids(), vec![ids[3], ids[4]]);
}

#[test]
fn audit_store_config_shrink_evicts_and_compacts() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    let large = AuditStoreConfig {
        max_records: 10,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), large).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    audit.compact().expect("compact");
    drop(audit);

    let small = AuditStoreConfig {
        max_records: 1,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let audit = AuditStore::open(Arc::clone(&store), small).expect("reopen small");
    assert_eq!(audit.len(), 1);
    assert_eq!(audit.ids(), vec![ids[2]]);
    assert_eq!(audit.generation(), 2, "load eviction compacts");
    drop(audit);

    // A single stored record larger than the new max_bytes fails closed.
    let too_small = AuditStoreConfig {
        max_records: 10,
        max_bytes: 64,
        compact_records: 64,
        compact_bytes: 1024,
    };
    assert!(matches!(
        AuditStore::open(Arc::clone(&store), too_small),
        Err(AuditStoreError::Corrupt(_))
    ));
}

#[test]
fn audit_store_persists_mismatch_evidence_and_reports_verify_error() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let mut record = mock_record(1, 5);
    record.output.push_str(" tampered");
    let id = record.audit_id().expect("id");
    let mut audit = AuditStore::open(Arc::clone(&store), default_config()).expect("open");
    audit.append(&record).expect("append mismatch evidence");
    drop(audit);

    let audit = AuditStore::open(Arc::clone(&store), default_config()).expect("reopen");
    assert_eq!(audit.get(&id), Some(&record));
    let error = futures_lite_block_on(audit.verify_record(&id, &DeterministicReplay))
        .expect_err("mismatch must be reported");
    assert!(matches!(
        error,
        AuditStoreError::Audit(AuditError::Mismatch { .. } | AuditError::ReplayMismatch(_))
    ));
    let all = futures_lite_block_on(audit.verify_all(&DeterministicReplay));
    assert_eq!(all.len(), 1);
    assert!(all[0].1.is_err());
}

#[test]
fn audit_store_corruption_torn_tail_and_overflow() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..2).map(|i| mock_record(i, 5)).collect();
    let mut audit = AuditStore::open(Arc::clone(&store), default_config()).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    audit.compact().expect("compact");
    let third = mock_record(2, 5);
    audit.append(&third).expect("append post compact");
    drop(audit);

    let snapshot = fs::read(state.join("audit.snapshot")).expect("snapshot");
    let wal = fs::read(state.join("audit.1.wal")).expect("wal");
    assert!(wal.len() > WAL_HEADER_BYTES);

    // Torn tail: truncate the last WAL record and recover prior records.
    let mut wal_handle = store
        .open_wal(
            "audit.1.wal",
            crate::MAX_AUDIT_WAL_RECORD_BYTES,
            crate::MAX_AUDIT_WAL_BYTES,
            3,
        )
        .expect("open wal");
    let replay = wal_handle.replay().expect("replay");
    assert_eq!(replay.records.len(), 1);
    let last_len = WAL_HEADER_BYTES + replay.records[0].payload.len();
    drop(wal_handle);
    let cut = wal.len() - last_len;
    fs::OpenOptions::new()
        .write(true)
        .open(state.join("audit.1.wal"))
        .expect("open truncate")
        .set_len(cut as u64)
        .expect("truncate");
    let audit = AuditStore::open(Arc::clone(&store), default_config()).expect("recover torn");
    assert_eq!(audit.len(), 2);
    drop(audit);
    write_private(&state.join("audit.1.wal"), &wal);

    // Tampered snapshot/WAL fail closed unchanged.
    for (name, bytes, offsets) in [
        (
            "audit.snapshot",
            snapshot.as_slice(),
            vec![0usize, 28, snapshot.len() - 1],
        ),
        ("audit.1.wal", wal.as_slice(), vec![0usize, 20, 52, 84]),
    ] {
        for offset in offsets {
            let mut tampered = bytes.to_vec();
            tampered[offset] ^= 0xff;
            write_private(&state.join(name), &tampered);
            let error = AuditStore::open(Arc::clone(&store), default_config())
                .expect_err("tampered state must fail");
            assert!(
                matches!(
                    error,
                    AuditStoreError::Corrupt(_) | AuditStoreError::Store(_)
                ),
                "{name} offset {offset}: {error:?}"
            );
            assert_eq!(fs::read(state.join(name)).expect("unchanged"), tampered);
        }
        write_private(&state.join(name), bytes);
    }

    // Duplicate audit id in snapshot is corruption.
    let duplicate = crate::AuditSnapshot {
        schema: AUDIT_STORE_SCHEMA_V1,
        records: vec![records[0].clone(), records[0].clone()],
    };
    store
        .write_snapshot(
            "audit.snapshot",
            2,
            0,
            &codec::encode(&duplicate).expect("encode duplicate"),
        )
        .expect("write duplicate");
    assert!(matches!(
        AuditStore::open(Arc::clone(&store), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));
    write_private(&state.join("audit.snapshot"), &snapshot);
    write_private(&state.join("audit.1.wal"), &wal);

    // Missing snapshot with non-empty higher-generation WAL fails closed.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut wal2 = store2
        .open_wal(
            "audit.1.wal",
            crate::MAX_AUDIT_WAL_RECORD_BYTES,
            crate::MAX_AUDIT_WAL_BYTES,
            1,
        )
        .expect("open wal2");
    wal2.replay().expect("replay2");
    let wal_record = AuditWalRecord {
        schema: AUDIT_STORE_SCHEMA_V1,
        record: records[0].clone(),
    };
    wal2.append(&codec::encode(&wal_record).expect("encode"))
        .expect("append");
    drop(wal2);
    assert!(matches!(
        AuditStore::open(Arc::clone(&store2), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));

    // Snapshot last_seq u64::MAX fails closed without panic.
    let temp3 = TempDir::new();
    let state3 = temp3.state();
    let store3 = open_store(&state3);
    let empty = crate::AuditSnapshot {
        schema: AUDIT_STORE_SCHEMA_V1,
        records: Vec::new(),
    };
    store3
        .write_snapshot(
            "audit.snapshot",
            0,
            u64::MAX,
            &codec::encode(&empty).expect("encode"),
        )
        .expect("write max snapshot");
    assert!(matches!(
        AuditStore::open(Arc::clone(&store3), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));
}

#[test]
fn audit_store_compaction_generation_rotation() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    let mut audit = AuditStore::open(Arc::clone(&store), default_config()).expect("open");
    audit.append(&records[0]).expect("append 0");
    audit.append(&records[1]).expect("append 1");
    let old_wal = fs::read(state.join("audit.0.wal")).expect("old wal");
    audit.compact().expect("compact");
    assert!(state.join("audit.snapshot").exists());
    assert!(state.join("audit.1.wal").exists());
    assert!(!state.join("audit.0.wal").exists());
    audit.append(&records[2]).expect("append 2");
    drop(audit);

    // Crash simulation: old WAL still present alongside new snapshot.
    write_private(&state.join("audit.0.wal"), &old_wal);
    let audit = AuditStore::open(Arc::clone(&store), default_config()).expect("reopen");
    assert_eq!(audit.ids(), ids);
    drop(audit);

    // Orphan empty new-generation WAL before snapshot is tolerated and reused.
    let temp2 = TempDir::new();
    let state2 = temp2.state();
    let store2 = open_store(&state2);
    let mut audit2 = AuditStore::open(Arc::clone(&store2), default_config()).expect("open2");
    audit2.append(&records[0]).expect("append2");
    write_private(&state2.join("audit.1.wal"), b"");
    drop(audit2);
    let mut audit2 = AuditStore::open(Arc::clone(&store2), default_config()).expect("reopen2");
    assert_eq!(audit2.len(), 1);
    audit2.compact().expect("compact reuses orphan");
    assert!(state2.join("audit.snapshot").exists());
    assert!(state2.join("audit.1.wal").exists());
}

#[test]
fn audit_store_claim_blocks_second_open() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let first = AuditStore::open(Arc::clone(&store), default_config()).expect("first open");
    assert!(matches!(
        AuditStore::open(Arc::clone(&store), default_config()),
        Err(AuditStoreError::Store(StoreError::AlreadyClaimed(_)))
    ));
    drop(first);
    let second = AuditStore::open(Arc::clone(&store), default_config()).expect("after drop");
    assert!(second.is_empty());
}

#[test]
fn audit_store_append_compaction_failure_leaves_state_unchanged() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..2).map(|i| mock_record(i, 5)).collect();
    let config = AuditStoreConfig {
        max_records: 1,
        max_bytes: 1024 * 1024,
        compact_records: 1,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), config).expect("open");
    audit.append(&records[0]).expect("first append");
    let wal_before = fs::read(state.join("audit.0.wal")).expect("wal");
    fs::create_dir(state.join("audit.snapshot")).expect("block snapshot path");
    let error = audit.append(&records[1]).expect_err("compaction must fail");
    assert!(matches!(
        error,
        AuditStoreError::Store(_) | AuditStoreError::Corrupt(_)
    ));
    assert_eq!(audit.len(), 1);
    assert_eq!(audit.ids(), vec![records[0].audit_id().expect("id")]);
    assert_eq!(
        fs::read(state.join("audit.0.wal")).expect("wal"),
        wal_before
    );
    assert!(!state.join("audit.1.wal").exists());
}

#[test]
fn audit_store_reevicted_duplicate_preserves_fifo_order() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let config = AuditStoreConfig {
        max_records: 2,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    let mut audit = AuditStore::open(Arc::clone(&store), config).expect("open");
    for record in &records {
        audit.append(record).expect("append first");
    }
    audit.append(&records[0]).expect("re-append evicted A");
    assert_eq!(audit.ids(), vec![ids[2], ids[0]]);
    drop(audit);

    let audit = AuditStore::open(Arc::clone(&store), config).expect("reopen");
    assert_eq!(audit.ids(), vec![ids[2], ids[0]]);
}

#[test]
fn audit_store_byte_cap_and_config_upper_bounds() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    let record_size = codec::encode(&records[0]).expect("encode").len();
    assert_eq!(
        codec::encode(&records[1]).expect("encode").len(),
        record_size
    );
    let config = AuditStoreConfig {
        max_records: 10,
        max_bytes: record_size * 2,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), config).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    assert_eq!(audit.ids(), vec![ids[1], ids[2]]);
    assert_eq!(audit.total_bytes(), record_size * 2);
    drop(audit);

    let audit = AuditStore::open(Arc::clone(&store), config).expect("reopen");
    assert_eq!(audit.ids(), vec![ids[1], ids[2]]);
    assert_eq!(audit.total_bytes(), record_size * 2);
    drop(audit);

    let max_compact_bytes = MAX_AUDIT_WAL_BYTES - MAX_AUDIT_WAL_RECORD_BYTES - WAL_HEADER_BYTES;
    for bad in [
        AuditStoreConfig {
            max_records: MAX_AUDIT_STORE_RECORDS + 1,
            ..default_config()
        },
        AuditStoreConfig {
            compact_records: MAX_AUDIT_STORE_RECORDS + 1,
            ..default_config()
        },
        AuditStoreConfig {
            compact_bytes: max_compact_bytes + 1,
            ..default_config()
        },
    ] {
        assert!(matches!(
            AuditStore::open(Arc::clone(&store), bad),
            Err(AuditStoreError::Config(_))
        ));
    }
}

#[test]
fn audit_store_config_shrink_with_global_snapshot_read_cap() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..3).map(|i| mock_record(i, 5)).collect();
    let ids: Vec<Digest> = records.iter().map(|r| r.audit_id().expect("id")).collect();
    let record_size = codec::encode(&records[0]).expect("encode").len();
    let large = AuditStoreConfig {
        max_records: 10,
        max_bytes: 1024 * 1024,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    let mut audit = AuditStore::open(Arc::clone(&store), large).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    audit.compact().expect("compact");
    let snapshot_len = store
        .file_len("audit.snapshot")
        .expect("len")
        .expect("present");
    let small = AuditStoreConfig {
        max_records: 10,
        max_bytes: record_size * 2,
        compact_records: 64,
        compact_bytes: 1024 * 1024,
    };
    assert!(
        snapshot_len > small.max_bytes as u64,
        "snapshot must exceed new max_bytes for global-cap coverage"
    );
    drop(audit);
    let audit = AuditStore::open(Arc::clone(&store), small).expect("shrink open");
    assert_eq!(audit.ids(), vec![ids[1], ids[2]]);
    assert_eq!(audit.total_bytes(), record_size * 2);
    drop(audit);
    let audit = AuditStore::open(Arc::clone(&store), large).expect("large reopen");
    assert_eq!(audit.ids(), vec![ids[1], ids[2]]);
}

fn wal_frame(seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut header = [0u8; WAL_HEADER_BYTES];
    header[0..4].copy_from_slice(&WAL_MAGIC);
    header[4..6].copy_from_slice(&WAL_VERSION.to_be_bytes());
    header[6] = WAL_KIND_RECORD;
    header[7] = 0;
    header[8..16].copy_from_slice(&seq.to_be_bytes());
    header[16..20].copy_from_slice(&(payload.len() as u32).to_be_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(WAL_HEADER_CHECKSUM_DOMAIN);
    hasher.update(&header[..20]);
    header[20..52].copy_from_slice(hasher.finalize().as_bytes());
    let mut hasher = blake3::Hasher::new();
    hasher.update(WAL_FRAME_CHECKSUM_DOMAIN);
    hasher.update(&header[..52]);
    hasher.update(payload);
    header[52..84].copy_from_slice(hasher.finalize().as_bytes());
    let mut frame = Vec::with_capacity(WAL_HEADER_BYTES + payload.len());
    frame.extend_from_slice(&header);
    frame.extend_from_slice(payload);
    frame
}

#[test]
fn audit_store_torn_tail_partial_frames() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let records: Vec<AuditRecord> = (0..2).map(|i| mock_record(i, 5)).collect();
    let mut audit = AuditStore::open(Arc::clone(&store), default_config()).expect("open");
    for record in &records {
        audit.append(record).expect("append");
    }
    drop(audit);
    let wal = fs::read(state.join("audit.0.wal")).expect("wal");
    let mut handle = store
        .open_wal(
            "audit.0.wal",
            MAX_AUDIT_WAL_RECORD_BYTES,
            MAX_AUDIT_WAL_BYTES,
            1,
        )
        .expect("open wal");
    let replay = handle.replay().expect("replay");
    assert_eq!(replay.records.len(), 2);
    let first_frame = WAL_HEADER_BYTES + replay.records[0].payload.len();
    drop(handle);
    for cut in [
        first_frame + WAL_HEADER_BYTES / 2,
        first_frame + WAL_HEADER_BYTES + 5,
    ] {
        write_private(&state.join("audit.0.wal"), &wal[..cut]);
        let audit = AuditStore::open(Arc::clone(&store), default_config()).expect("recover");
        assert_eq!(audit.len(), 1);
        assert_eq!(
            fs::metadata(state.join("audit.0.wal")).expect("meta").len(),
            first_frame as u64
        );
    }
}

#[test]
fn audit_store_schema_sequence_overflow_and_higher_generation() {
    let temp = TempDir::new();
    let state = temp.state();
    let store = open_store(&state);
    let record = mock_record(1, 5);

    // Unsupported snapshot schema.
    store
        .write_snapshot(
            "audit.snapshot",
            0,
            0,
            &codec::encode(&crate::AuditSnapshot {
                schema: 2,
                records: Vec::new(),
            })
            .expect("encode"),
        )
        .expect("write schema snapshot");
    assert!(matches!(
        AuditStore::open(Arc::clone(&store), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));
    store
        .remove_file("audit.snapshot")
        .expect("remove snapshot");

    // Unsupported WAL schema and invalid stored record envelope.
    let invalid_record = {
        let mut record = record.clone();
        record.completion_tokens = record.max_tokens + 1;
        record
    };
    for wal_record in [
        AuditWalRecord {
            schema: 2,
            record: record.clone(),
        },
        AuditWalRecord {
            schema: AUDIT_STORE_SCHEMA_V1,
            record: invalid_record,
        },
    ] {
        let temp_bad = TempDir::new();
        let state_bad = temp_bad.state();
        let store_bad = open_store(&state_bad);
        let mut handle = store_bad
            .open_wal(
                "audit.0.wal",
                MAX_AUDIT_WAL_RECORD_BYTES,
                MAX_AUDIT_WAL_BYTES,
                1,
            )
            .expect("open wal");
        handle.replay().expect("replay");
        handle
            .append(&codec::encode(&wal_record).expect("encode"))
            .expect("append");
        drop(handle);
        assert!(matches!(
            AuditStore::open(Arc::clone(&store_bad), default_config()),
            Err(AuditStoreError::Corrupt(_))
        ));
    }

    // Valid-checksum sequence gap through the audit store loader.
    let temp_gap = TempDir::new();
    let state_gap = temp_gap.state();
    let store_gap = open_store(&state_gap);
    let mut handle = store_gap
        .open_wal(
            "audit.0.wal",
            MAX_AUDIT_WAL_RECORD_BYTES,
            MAX_AUDIT_WAL_BYTES,
            2,
        )
        .expect("open gap wal");
    handle.replay().expect("replay gap");
    handle
        .append(
            &codec::encode(&AuditWalRecord {
                schema: AUDIT_STORE_SCHEMA_V1,
                record: record.clone(),
            })
            .expect("encode"),
        )
        .expect("append gap");
    drop(handle);
    assert!(matches!(
        AuditStore::open(Arc::clone(&store_gap), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));

    // Snapshot gen 1 plus a non-empty higher-generation WAL fails closed.
    let temp_gen = TempDir::new();
    let state_gen = temp_gen.state();
    let store_gen = open_store(&state_gen);
    let mut audit = AuditStore::open(Arc::clone(&store_gen), default_config()).expect("open gen");
    audit.append(&record).expect("append gen");
    audit.compact().expect("compact gen");
    drop(audit);
    let mut higher = store_gen
        .open_wal(
            "audit.2.wal",
            MAX_AUDIT_WAL_RECORD_BYTES,
            MAX_AUDIT_WAL_BYTES,
            2,
        )
        .expect("open higher wal");
    higher.replay().expect("replay higher");
    higher
        .append(
            &codec::encode(&AuditWalRecord {
                schema: AUDIT_STORE_SCHEMA_V1,
                record: record.clone(),
            })
            .expect("encode"),
        )
        .expect("append higher");
    drop(higher);
    assert!(matches!(
        AuditStore::open(Arc::clone(&store_gen), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));

    // WAL sequence overflow at u64::MAX fails closed without panic.
    let temp_max = TempDir::new();
    let state_max = temp_max.state();
    let store_max = open_store(&state_max);
    store_max
        .write_snapshot(
            "audit.snapshot",
            0,
            u64::MAX - 1,
            &codec::encode(&crate::AuditSnapshot {
                schema: AUDIT_STORE_SCHEMA_V1,
                records: Vec::new(),
            })
            .expect("encode"),
        )
        .expect("write max snapshot");
    let wal_record = AuditWalRecord {
        schema: AUDIT_STORE_SCHEMA_V1,
        record,
    };
    let frame = wal_frame(u64::MAX, &codec::encode(&wal_record).expect("encode"));
    write_private(&state_max.join("audit.0.wal"), &frame);
    assert!(matches!(
        AuditStore::open(Arc::clone(&store_max), default_config()),
        Err(AuditStoreError::Corrupt(_))
    ));
}
