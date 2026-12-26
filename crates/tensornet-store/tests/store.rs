#![cfg(unix)]
//! Integration tests for the crash-safe local state store primitives.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use tensornet_store::{
    MAX_FILE_NAME_BYTES, MAX_SNAPSHOT_PAYLOAD_BYTES, SNAPSHOT_HEADER_BYTES, SnapshotData,
    SnapshotWrite, Store, StoreError, WAL_HEADER_BYTES, WAL_MAGIC, WAL_VERSION, WalRecord,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let unique = format!(
            "tensornet-store-test-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp dir");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn mode_of(path: &Path) -> u32 {
    fs::symlink_metadata(path)
        .expect("metadata")
        .permissions()
        .mode()
        & 0o777
}

fn write_private(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).expect("write");
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod 600");
}

fn open_store(path: &Path) -> Arc<Store> {
    Arc::new(Store::open(path).expect("open store"))
}

#[test]
fn open_creates_private_dir_and_locks_exclusively() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = open_store(&state);
    assert_eq!(mode_of(&state), 0o700);
    assert_eq!(mode_of(&state.join("LOCK")), 0o600);
    assert_eq!(store.path(), state.as_path());

    let second = Store::open(&state).expect_err("second writer must be locked");
    assert!(matches!(second, StoreError::Locked(path) if path == state.join("LOCK")));

    drop(store);
    let reopened = Store::open(&state).expect("lock released after drop");
    drop(reopened);

    // Symlink to a directory and dangling symlink are rejected.
    let real = temp.path().join("real");
    fs::create_dir(&real).expect("real dir");
    fs::set_permissions(&real, fs::Permissions::from_mode(0o700)).expect("chmod real");
    let link = temp.path().join("link");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    assert!(matches!(
        Store::open(&link),
        Err(StoreError::InsecureDirectory { .. })
    ));
    let dangling = temp.path().join("dangling");
    std::os::unix::fs::symlink(temp.path().join("missing"), &dangling).expect("dangling");
    assert!(matches!(
        Store::open(&dangling),
        Err(StoreError::InsecureDirectory { .. })
    ));
}

#[test]
fn rejects_insecure_dirs_files_symlinks_and_non_regular() {
    let temp = TempDir::new();

    // Loose directory modes.
    for mode in [0o755, 0o777] {
        let loose = temp.path().join(format!("loose-{mode:o}"));
        fs::create_dir(&loose).expect("loose dir");
        fs::set_permissions(&loose, fs::Permissions::from_mode(mode)).expect("chmod loose");
        assert!(matches!(
            Store::open(&loose),
            Err(StoreError::InsecureDirectory { .. })
        ));
    }

    // Loose lock file mode.
    let state = temp.path().join("state");
    fs::create_dir(&state).expect("state dir");
    fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod 700");
    write_private(&state.join("LOCK"), b"");
    fs::set_permissions(state.join("LOCK"), fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert!(matches!(
        Store::open(&state),
        Err(StoreError::InsecurePermissions { .. })
    ));
    fs::remove_file(state.join("LOCK")).expect("remove lock");

    let store = open_store(&state);
    store
        .write_snapshot("snap", 1, 2, b"payload")
        .expect("write snapshot");
    let snap_path = state.join("snap");
    assert_eq!(mode_of(&snap_path), 0o600);

    // Loose snapshot permissions.
    fs::set_permissions(&snap_path, fs::Permissions::from_mode(0o644)).expect("chmod 644");
    assert!(matches!(
        store.read_snapshot("snap", 1024),
        Err(StoreError::InsecurePermissions { .. })
    ));
    fs::set_permissions(&snap_path, fs::Permissions::from_mode(0o600)).expect("chmod 600");

    // Symlink snapshot.
    let real = temp.path().join("real-snap");
    write_private(&real, b"not a snapshot");
    let link = state.join("link-snap");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    assert!(matches!(
        store.read_snapshot("link-snap", 1024),
        Err(StoreError::NotRegularFile(_))
    ));

    // Directory at snapshot path: write fails before/at rename and leaves no temp.
    fs::create_dir(state.join("dir-snap")).expect("dir snap");
    assert!(matches!(
        store.write_snapshot("dir-snap", 1, 2, b"x"),
        Err(StoreError::Io { .. })
    ));
    assert!(fs::read_dir(&state).expect("read dir").all(|entry| {
        !entry
            .expect("entry")
            .file_name()
            .to_string_lossy()
            .starts_with(".tmp-")
    }));

    // Loose WAL permissions and symlinked WAL/LOCK.
    write_private(&state.join("loose.wal"), b"");
    fs::set_permissions(state.join("loose.wal"), fs::Permissions::from_mode(0o644))
        .expect("chmod 644");
    assert!(matches!(
        store.open_wal("loose.wal", 1024, 4096, 1),
        Err(StoreError::InsecurePermissions { .. })
    ));
    let real_wal = temp.path().join("real-wal");
    write_private(&real_wal, b"");
    std::os::unix::fs::symlink(&real_wal, state.join("link.wal")).expect("symlink wal");
    assert!(matches!(
        store.open_wal("link.wal", 1024, 4096, 1),
        Err(StoreError::NotRegularFile(_))
    ));
    assert!(matches!(
        store.file_len("link.wal"),
        Err(StoreError::NotRegularFile(_))
    ));
    let lock_state = temp.path().join("lock-symlink-state");
    fs::create_dir(&lock_state).expect("lock state");
    fs::set_permissions(&lock_state, fs::Permissions::from_mode(0o700)).expect("chmod 700");
    let real_lock = temp.path().join("real-lock");
    write_private(&real_lock, b"");
    std::os::unix::fs::symlink(&real_lock, lock_state.join("LOCK")).expect("symlink lock");
    assert!(matches!(
        Store::open(&lock_state),
        Err(StoreError::NotRegularFile(_))
    ));

    // FIFO is not a regular file and must not block.
    let fifo_path = state.join("fifo");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo failed");
    assert!(matches!(
        store.read_snapshot("fifo", 1024),
        Err(StoreError::NotRegularFile(_))
    ));
    assert!(matches!(
        store.open_wal("fifo", 1024, 4096, 1),
        Err(StoreError::NotRegularFile(_))
    ));
}

#[test]
fn snapshot_roundtrip_tamper_and_commit_point() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = open_store(&state);

    assert_eq!(store.read_snapshot("snap", 1024).expect("missing"), None);
    let outcome = store
        .write_snapshot("snap", 7, 42, b"hello")
        .expect("write");
    assert!(outcome.is_durable());
    assert!(matches!(outcome, SnapshotWrite::Durable));
    assert_eq!(
        store.read_snapshot("snap", 1024).expect("read"),
        Some(SnapshotData {
            generation: 7,
            last_seq: 42,
            payload: b"hello".to_vec(),
        })
    );

    // Atomic overwrite.
    store
        .write_snapshot("snap", 8, 43, b"world!")
        .expect("overwrite");
    assert_eq!(
        store.read_snapshot("snap", 1024).expect("read").unwrap(),
        SnapshotData {
            generation: 8,
            last_seq: 43,
            payload: b"world!".to_vec(),
        }
    );
    assert!(fs::read_dir(&state).expect("read dir").all(|entry| {
        !entry
            .expect("entry")
            .file_name()
            .to_string_lossy()
            .starts_with(".tmp-")
    }));

    // Payload cap is enforced before allocation/read.
    assert!(matches!(
        store.read_snapshot("snap", 3),
        Err(StoreError::TooLarge { .. })
    ));

    let good = fs::read(state.join("snap")).expect("read bytes");
    assert_eq!(good.len(), SNAPSHOT_HEADER_BYTES + 6);

    // Tamper every field and checksum; all must fail closed.
    let mut mutations: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut bytes = good.clone();
    bytes[0] ^= 0xff;
    mutations.push(("magic", bytes));
    let mut bytes = good.clone();
    bytes[4..6].copy_from_slice(&2u16.to_be_bytes());
    mutations.push(("version", bytes));
    let mut bytes = good.clone();
    bytes[6] ^= 1;
    mutations.push(("reserved", bytes));
    let mut bytes = good.clone();
    bytes[8] ^= 1;
    mutations.push(("generation", bytes));
    let mut bytes = good.clone();
    bytes[16] ^= 1;
    mutations.push(("last_seq", bytes));
    let mut bytes = good.clone();
    bytes[24..28].copy_from_slice(&5u32.to_be_bytes());
    mutations.push(("payload_len", bytes));
    let mut bytes = good.clone();
    bytes[28] ^= 1;
    mutations.push(("checksum", bytes));
    let mut bytes = good.clone();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    mutations.push(("payload", bytes));
    let mut bytes = good.clone();
    bytes.push(0);
    mutations.push(("trailing", bytes));
    let mut bytes = good.clone();
    bytes.pop();
    mutations.push(("truncated", bytes));

    for (label, tampered) in mutations {
        write_private(&state.join("snap"), &tampered);
        let error = store
            .read_snapshot("snap", 1024)
            .expect_err(&format!("tampered {label} must fail"));
        assert!(
            matches!(
                error,
                StoreError::Corrupt { .. }
                    | StoreError::UnsupportedVersion { .. }
                    | StoreError::TooLarge { .. }
            ),
            "unexpected error for {label}: {error:?}"
        );
    }

    // Restore a valid snapshot, then force a pre-rename failure: previous snapshot stays intact.
    write_private(&state.join("snap"), &good);
    fs::create_dir(state.join("blocked")).expect("blocked dir");
    assert!(matches!(
        store.write_snapshot("blocked", 1, 1, b"x"),
        Err(StoreError::Io { .. })
    ));
    assert_eq!(
        store
            .read_snapshot("snap", 1024)
            .expect("read")
            .unwrap()
            .payload,
        b"world!"
    );
    // Failed overwrite of an existing snapshot leaves the old snapshot intact
    // (when running non-root; root ignores directory mode bits).
    let is_root = std::process::Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .is_some_and(|uid| uid.trim() == "0");
    if !is_root {
        fs::set_permissions(&state, fs::Permissions::from_mode(0o500)).expect("chmod 500");
        let overwrite = store.write_snapshot("snap", 99, 99, b"new");
        fs::set_permissions(&state, fs::Permissions::from_mode(0o700)).expect("chmod 700");
        assert!(matches!(overwrite, Err(StoreError::Io { .. })));
        let after = store
            .read_snapshot("snap", 1024)
            .expect("read")
            .expect("present");
        assert_eq!(after.generation, 8);
        assert_eq!(after.last_seq, 43);
        assert_eq!(after.payload, b"world!");
        assert!(fs::read_dir(&state).expect("read dir").all(|entry| {
            !entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .starts_with(".tmp-")
        }));
    }
}

#[test]
fn wal_append_replay_sequence_and_limits() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = open_store(&state);

    let mut wal = store.open_wal("test.wal", 1024, 4096, 1).expect("open wal");
    assert!(matches!(
        wal.append(b"before replay"),
        Err(StoreError::WalNotReplayed(_))
    ));
    let replay = wal.replay().expect("empty replay");
    assert!(replay.records.is_empty());
    assert_eq!(replay.torn_tail_bytes, 0);
    assert_eq!(wal.next_seq(), 1);

    assert_eq!(wal.append(b"a").expect("append a"), 1);
    assert_eq!(wal.append(b"bb").expect("append bb"), 2);
    assert_eq!(wal.append(b"ccc").expect("append ccc"), 3);
    assert_eq!(wal.next_seq(), 4);
    let valid_len = wal.valid_len();
    drop(wal);

    let mut wal = store
        .open_wal("test.wal", 1024, 4096, 1)
        .expect("reopen wal");
    let replay = wal.replay().expect("replay");
    assert_eq!(replay.torn_tail_bytes, 0);
    assert_eq!(
        replay.records,
        vec![
            WalRecord {
                seq: 1,
                payload: b"a".to_vec()
            },
            WalRecord {
                seq: 2,
                payload: b"bb".to_vec()
            },
            WalRecord {
                seq: 3,
                payload: b"ccc".to_vec()
            },
        ]
    );
    assert_eq!(wal.valid_len(), valid_len);
    assert_eq!(wal.append(b"dddd").expect("append 4"), 4);
    drop(wal);

    // Wrong first sequence fails closed.
    let mut wal = store
        .open_wal("test.wal", 1024, 4096, 2)
        .expect("open wrong seq");
    assert!(matches!(
        wal.replay(),
        Err(StoreError::Sequence {
            expected: 2,
            found: 1,
            ..
        })
    ));
    drop(wal);

    // Record and total caps.
    let mut wal = store
        .open_wal("limits.wal", 2, 100, 1)
        .expect("open limits");
    wal.replay().expect("replay limits");
    assert!(matches!(
        wal.append(b"abc"),
        Err(StoreError::TooLarge { .. })
    ));
    assert_eq!(wal.append(b"ab").expect("append 2"), 1);
    // 84-byte header + 2-byte payload = 86; a second 2-byte record would exceed 100.
    assert!(matches!(
        wal.append(b"cd"),
        Err(StoreError::TooLarge { .. })
    ));
    drop(wal);

    // create_wal accepts an empty orphan but rejects non-empty existing data.
    let mut created = store
        .create_wal("new.wal", 1024, 4096, 1)
        .expect("create new");
    assert_eq!(created.replay().expect("replay new").records.len(), 0);
    assert_eq!(created.append(b"x").expect("append new"), 1);
    drop(created);
    assert!(matches!(
        store.create_wal("new.wal", 1024, 4096, 1),
        Err(StoreError::Corrupt { .. })
    ));
    write_private(&state.join("empty.wal"), b"");
    let mut empty = store
        .create_wal("empty.wal", 1024, 4096, 1)
        .expect("reuse empty orphan");
    assert!(empty.replay().expect("replay empty").records.is_empty());
    drop(empty);

    // Sequence overflow is rejected without panic.
    let mut max = store
        .open_wal("max.wal", 1024, 4096, u64::MAX)
        .expect("open max");
    max.replay().expect("replay max");
    assert!(matches!(max.append(b"x"), Err(StoreError::Corrupt { .. })));
}

#[test]
fn wal_torn_tail_is_truncated_but_corruption_fails_closed() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = open_store(&state);

    let mut wal = store.open_wal("torn.wal", 1024, 8192, 1).expect("open");
    wal.replay().expect("replay");
    wal.append(b"first").expect("append 1");
    wal.append(b"second").expect("append 2");
    wal.append(b"third").expect("append 3");
    drop(wal);
    let good = fs::read(state.join("torn.wal")).expect("read wal");
    let frame1 = WAL_HEADER_BYTES + b"first".len();
    let frame2 = WAL_HEADER_BYTES + b"second".len();
    let frame3 = WAL_HEADER_BYTES + b"third".len();
    assert_eq!(good.len(), frame1 + frame2 + frame3);

    // Truncation at every boundary recovers the prior complete records.
    let boundaries = [
        0,
        1,
        WAL_HEADER_BYTES - 1,
        WAL_HEADER_BYTES,
        WAL_HEADER_BYTES + 1,
        frame1 - 1,
        frame1,
        frame1 + 1,
        frame1 + WAL_HEADER_BYTES - 1,
        frame1 + WAL_HEADER_BYTES,
        frame1 + frame2 - 1,
        frame1 + frame2,
        frame1 + frame2 + WAL_HEADER_BYTES,
        frame1 + frame2 + frame3 - 1,
    ];
    for cut in boundaries {
        write_private(&state.join("torn.wal"), &good[..cut]);
        let mut wal = store
            .open_wal("torn.wal", 1024, 8192, 1)
            .expect("open torn");
        let replay = wal.replay().expect("torn replay");
        let expected_records = if cut >= frame1 + frame2 {
            2
        } else if cut >= frame1 {
            1
        } else {
            0
        };
        assert_eq!(replay.records.len(), expected_records, "cut {cut} records");
        let valid_len = replay.records.iter().fold(0u64, |acc, record| {
            acc + WAL_HEADER_BYTES as u64 + record.payload.len() as u64
        });
        assert_eq!(wal.valid_len(), valid_len, "cut {cut} valid_len");
        assert_eq!(
            replay.torn_tail_bytes,
            cut as u64 - valid_len,
            "cut {cut} torn bytes"
        );
        assert_eq!(
            fs::metadata(state.join("torn.wal")).expect("meta").len(),
            valid_len,
            "cut {cut} truncated file"
        );
        let next = wal.append(b"next").expect("append after recovery");
        assert_eq!(next, expected_records as u64 + 1);
    }

    // Flip every byte of the middle frame header and payload/checksum: fail closed, file unchanged.
    let middle_start = frame1;
    let middle_end = frame1 + frame2;
    let mut offsets: Vec<usize> = (middle_start..middle_end).collect();
    offsets.push(frame1 + frame2 + 5); // payload of third frame
    for offset in offsets {
        let mut tampered = good.clone();
        tampered[offset] ^= 0x01;
        write_private(&state.join("torn.wal"), &tampered);
        let mut wal = store
            .open_wal("torn.wal", 1024, 8192, 1)
            .expect("open tampered");
        let error = wal
            .replay()
            .expect_err(&format!("offset {offset} must fail"));
        assert!(
            matches!(
                error,
                StoreError::Corrupt { .. }
                    | StoreError::UnsupportedVersion { .. }
                    | StoreError::TooLarge { .. }
                    | StoreError::Sequence { .. }
            ),
            "offset {offset}: {error:?}"
        );
        assert_eq!(
            fs::read(state.join("torn.wal")).expect("read tampered"),
            tampered,
            "corruption must not rewrite the WAL (offset {offset})"
        );
    }

    // Header with a valid checksum but a payload length over the configured record cap.
    let mut wal = store.open_wal("cap.wal", 1024, 8192, 1).expect("open cap");
    wal.replay().expect("replay cap");
    wal.append(&[7u8; 100]).expect("append 100");
    drop(wal);
    let mut wal = store
        .open_wal("cap.wal", 50, 8192, 1)
        .expect("open small cap");
    assert!(matches!(
        wal.replay(),
        Err(StoreError::Corrupt { .. } | StoreError::TooLarge { .. })
    ));

    // Bad magic/version/kind header bytes fail closed.
    for (offset, value) in [
        (0usize, WAL_MAGIC[0] ^ 0xff),
        (4, WAL_VERSION as u8 ^ 0xff),
        (6, 9),
    ] {
        let mut tampered = good.clone();
        tampered[offset] = value;
        write_private(&state.join("torn.wal"), &tampered);
        let mut wal = store
            .open_wal("torn.wal", 1024, 8192, 1)
            .expect("open bad header");
        assert!(wal.replay().is_err(), "offset {offset} must fail");
    }
}

#[test]
fn claims_and_file_listing() {
    let temp = TempDir::new();
    let state = temp.path().join("state");
    let store = open_store(&state);

    let guard = store.claim("directory.snapshot").expect("claim");
    assert!(matches!(
        store.claim("directory.snapshot"),
        Err(StoreError::AlreadyClaimed(name)) if name == "directory.snapshot"
    ));
    drop(guard);
    let guard = store.claim("directory.snapshot").expect("reclaim");
    drop(guard);

    store
        .write_snapshot("snap", 1, 2, b"payload")
        .expect("snapshot");
    let mut wal = store.open_wal("x.wal", 1024, 4096, 1).expect("wal");
    wal.replay().expect("replay");
    drop(wal);
    write_private(&state.join("notes.txt"), b"notes");
    write_private(&state.join(".tmp-stale"), b"stale");
    fs::create_dir(state.join("ledger.1.wal")).expect("dir named like wal");

    let files = store.list_files().expect("list");
    assert!(files.contains(&"snap".to_owned()));
    assert!(files.contains(&"x.wal".to_owned()));
    assert!(files.contains(&"notes.txt".to_owned()));
    assert!(files.contains(&"ledger.1.wal".to_owned()));
    assert!(!files.contains(&"LOCK".to_owned()));
    assert!(!files.contains(&".tmp-stale".to_owned()));
    assert!(files.iter().all(|name| !name.starts_with(".tmp-")));

    assert_eq!(
        store.file_len("snap").expect("len"),
        Some((SNAPSHOT_HEADER_BYTES + 7) as u64)
    );
    assert_eq!(store.file_len("missing").expect("missing"), None);
    assert!(matches!(
        store.file_len("ledger.1.wal"),
        Err(StoreError::NotRegularFile(_))
    ));
    assert!(store.file_exists("snap").expect("exists"));
    assert!(!store.file_exists("missing").expect("missing"));
    store.remove_file("notes.txt").expect("remove");
    assert!(!store.file_exists("notes.txt").expect("removed"));
    store
        .remove_file("notes.txt")
        .expect("remove missing is ok");

    for bad in [
        String::new(),
        ".".to_owned(),
        "..".to_owned(),
        "a/b".to_owned(),
        "a\\b".to_owned(),
        "a\0b".to_owned(),
        "x".repeat(MAX_FILE_NAME_BYTES + 1),
    ] {
        assert!(
            matches!(store.file_exists(&bad), Err(StoreError::InvalidName(_))),
            "name {bad:?} must be rejected"
        );
    }
    const { assert!(MAX_SNAPSHOT_PAYLOAD_BYTES >= 256 * 1024 * 1024) };

    // Non-UTF-8 directory entry makes listing fail closed.
    let temp2 = TempDir::new();
    let state2 = temp2.path().join("state");
    let store2 = open_store(&state2);
    use std::os::unix::ffi::OsStringExt;
    let bad_name = std::ffi::OsString::from_vec(vec![0xff, b'x']);
    if fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(state2.join(&bad_name))
        .is_ok()
    {
        assert!(matches!(
            store2.list_files(),
            Err(StoreError::Corrupt { .. })
        ));
    }
}
