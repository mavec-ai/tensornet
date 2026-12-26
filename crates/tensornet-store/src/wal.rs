//! Checksummed framed append-only log.

use std::fmt;
use std::fs::File;
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::StoreError;
use crate::store::Store;

/// Magic bytes at the start of every WAL frame.
pub const WAL_MAGIC: [u8; 4] = *b"TNWL";
/// Current WAL frame version.
pub const WAL_VERSION: u16 = 1;
/// Record frame kind.
pub const WAL_KIND_RECORD: u8 = 0;
/// Size of a WAL frame header in bytes.
pub const WAL_HEADER_BYTES: usize = 84;
/// Domain separator for WAL header checksums.
pub const WAL_HEADER_CHECKSUM_DOMAIN: &[u8] = b"tensornet.store.wal.header.v1";
/// Domain separator for WAL frame checksums.
pub const WAL_FRAME_CHECKSUM_DOMAIN: &[u8] = b"tensornet.store.wal.v1";

/// One decoded WAL record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalRecord {
    pub seq: u64,
    pub payload: Vec<u8>,
}

/// Result of replaying a WAL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WalReplay {
    pub records: Vec<WalRecord>,
    pub torn_tail_bytes: u64,
}

/// Append-only checksummed WAL handle.
pub struct Wal {
    _store: Arc<Store>,
    path: PathBuf,
    file: File,
    max_record_bytes: usize,
    max_total_bytes: usize,
    first_seq: u64,
    next_seq: u64,
    valid_len: u64,
    replayed: bool,
    poisoned: bool,
}

impl fmt::Debug for Wal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Wal")
            .field("path", &self.path)
            .field("next_seq", &self.next_seq)
            .field("valid_len", &self.valid_len)
            .field("replayed", &self.replayed)
            .field("poisoned", &self.poisoned)
            .finish()
    }
}

fn io_error(path: &Path, source: io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn header_checksum(prefix: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(WAL_HEADER_CHECKSUM_DOMAIN);
    hasher.update(prefix);
    *hasher.finalize().as_bytes()
}

fn frame_checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(WAL_FRAME_CHECKSUM_DOMAIN);
    hasher.update(header_prefix);
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

impl Wal {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        store: Arc<Store>,
        path: PathBuf,
        file: File,
        max_record_bytes: usize,
        max_total_bytes: usize,
        first_seq: u64,
        valid_len: u64,
        replayed: bool,
    ) -> Self {
        Self {
            _store: store,
            path,
            file,
            max_record_bytes,
            max_total_bytes,
            first_seq,
            next_seq: first_seq,
            valid_len,
            replayed,
            poisoned: false,
        }
    }

    /// Replays and validates all complete frames, truncating an incomplete torn tail.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for corruption, sequence errors, oversize files, or I/O errors.
    pub fn replay(&mut self) -> Result<WalReplay, StoreError> {
        self.replayed = false;
        if self.poisoned {
            return Err(StoreError::Poisoned(
                "WAL is poisoned after a failed write rollback".to_owned(),
            ));
        }
        let file_len = self
            .file
            .metadata()
            .map_err(|err| io_error(&self.path, err))?
            .len();
        if file_len > self.max_total_bytes as u64 {
            return Err(StoreError::TooLarge {
                path: self.path.clone(),
                limit: self.max_total_bytes,
            });
        }
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|err| io_error(&self.path, err))?;

        let mut records = Vec::new();
        let mut offset = 0u64;
        let mut expected_seq = self.first_seq;
        let mut torn_tail_bytes = 0u64;

        loop {
            let remaining = file_len.saturating_sub(offset);
            if remaining < WAL_HEADER_BYTES as u64 {
                if remaining > 0 {
                    torn_tail_bytes = remaining;
                }
                break;
            }
            let mut header = [0u8; WAL_HEADER_BYTES];
            match self.file.read_exact(&mut header) {
                Ok(()) => {}
                Err(err) if err.kind() == ErrorKind::UnexpectedEof => {
                    torn_tail_bytes = file_len.saturating_sub(offset);
                    break;
                }
                Err(err) => return Err(io_error(&self.path, err)),
            }
            if header[0..4] != WAL_MAGIC {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "bad WAL magic".to_owned(),
                });
            }
            let version = u16::from_be_bytes([header[4], header[5]]);
            if version != WAL_VERSION {
                return Err(StoreError::UnsupportedVersion {
                    path: self.path.clone(),
                    version,
                    expected: WAL_VERSION,
                });
            }
            if header[6] != WAL_KIND_RECORD {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: format!("unsupported WAL frame kind {}", header[6]),
                });
            }
            if header[7] != 0 {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "reserved WAL header byte is non-zero".to_owned(),
                });
            }
            let expected_header_checksum = header_checksum(&header[..20]);
            if header[20..52] != expected_header_checksum {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "WAL header checksum mismatch".to_owned(),
                });
            }
            let seq = u64::from_be_bytes(header[8..16].try_into().expect("8 bytes"));
            let payload_len = u32::from_be_bytes(header[16..20].try_into().expect("4 bytes"));
            if payload_len as usize > self.max_record_bytes {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: format!(
                        "WAL payload length {payload_len} exceeds maximum {}",
                        self.max_record_bytes
                    ),
                });
            }
            let frame_end = offset
                .checked_add(WAL_HEADER_BYTES as u64)
                .and_then(|value| value.checked_add(u64::from(payload_len)))
                .ok_or_else(|| StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "WAL frame offset overflow".to_owned(),
                })?;
            if frame_end > file_len {
                torn_tail_bytes = file_len.saturating_sub(offset);
                break;
            }
            let mut payload = vec![0u8; payload_len as usize];
            match self.file.read_exact(&mut payload) {
                Ok(()) => {}
                Err(err) if err.kind() == ErrorKind::UnexpectedEof => {
                    torn_tail_bytes = file_len.saturating_sub(offset);
                    break;
                }
                Err(err) => return Err(io_error(&self.path, err)),
            }
            let expected_frame_checksum = frame_checksum(&header[..52], &payload);
            if header[52..84] != expected_frame_checksum {
                return Err(StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "WAL frame checksum mismatch".to_owned(),
                });
            }
            if seq != expected_seq {
                return Err(StoreError::Sequence {
                    path: self.path.clone(),
                    expected: expected_seq,
                    found: seq,
                });
            }
            expected_seq = expected_seq
                .checked_add(1)
                .ok_or_else(|| StoreError::Corrupt {
                    path: self.path.clone(),
                    offset,
                    reason: "WAL sequence overflow".to_owned(),
                })?;
            records.push(WalRecord { seq, payload });
            offset = frame_end;
        }

        if torn_tail_bytes > 0 {
            self.file
                .set_len(offset)
                .map_err(|err| io_error(&self.path, err))?;
            self.file
                .sync_all()
                .map_err(|err| io_error(&self.path, err))?;
        }
        self.valid_len = offset;
        self.next_seq = expected_seq;
        self.replayed = true;
        Ok(WalReplay {
            records,
            torn_tail_bytes,
        })
    }

    /// Appends one checksummed record and fsyncs it.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for unreplayed/poisoned WALs, oversize records/totals, sequence
    /// overflow, or I/O errors.
    pub fn append(&mut self, payload: &[u8]) -> Result<u64, StoreError> {
        self.append_inner(payload, |file, frame, start| {
            file.seek(SeekFrom::Start(start))?;
            file.write_all(frame)?;
            file.sync_all()
        })
    }

    fn append_inner<F>(&mut self, payload: &[u8], write_frame: F) -> Result<u64, StoreError>
    where
        F: FnOnce(&mut File, &[u8], u64) -> io::Result<()>,
    {
        if self.poisoned {
            return Err(StoreError::Poisoned(
                "WAL is poisoned after a failed write rollback".to_owned(),
            ));
        }
        if !self.replayed {
            return Err(StoreError::WalNotReplayed(self.path.clone()));
        }
        if payload.len() > self.max_record_bytes {
            return Err(StoreError::TooLarge {
                path: self.path.clone(),
                limit: self.max_record_bytes,
            });
        }
        if payload.len() > u32::MAX as usize {
            return Err(StoreError::TooLarge {
                path: self.path.clone(),
                limit: u32::MAX as usize,
            });
        }
        if self.next_seq == u64::MAX {
            return Err(StoreError::Corrupt {
                path: self.path.clone(),
                offset: self.valid_len,
                reason: "WAL sequence overflow".to_owned(),
            });
        }
        let frame_len =
            WAL_HEADER_BYTES
                .checked_add(payload.len())
                .ok_or_else(|| StoreError::TooLarge {
                    path: self.path.clone(),
                    limit: self.max_total_bytes,
                })?;
        let end = self
            .valid_len
            .checked_add(frame_len as u64)
            .ok_or_else(|| StoreError::TooLarge {
                path: self.path.clone(),
                limit: self.max_total_bytes,
            })?;
        if end > self.max_total_bytes as u64 {
            return Err(StoreError::TooLarge {
                path: self.path.clone(),
                limit: self.max_total_bytes,
            });
        }

        let mut header = [0u8; WAL_HEADER_BYTES];
        header[0..4].copy_from_slice(&WAL_MAGIC);
        header[4..6].copy_from_slice(&WAL_VERSION.to_be_bytes());
        header[6] = WAL_KIND_RECORD;
        header[7] = 0;
        header[8..16].copy_from_slice(&self.next_seq.to_be_bytes());
        header[16..20].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        let header_checksum = header_checksum(&header[..20]);
        header[20..52].copy_from_slice(&header_checksum);
        let frame_checksum = frame_checksum(&header[..52], payload);
        header[52..84].copy_from_slice(&frame_checksum);

        let mut frame = Vec::with_capacity(frame_len);
        frame.extend_from_slice(&header);
        frame.extend_from_slice(payload);

        if let Err(err) = write_frame(&mut self.file, &frame, self.valid_len) {
            let rollback = (|| -> io::Result<()> {
                self.file.set_len(self.valid_len)?;
                self.file.sync_all()
            })();
            if rollback.is_ok() {
                return Err(io_error(&self.path, err));
            }
            self.poisoned = true;
            return Err(StoreError::Poisoned(format!(
                "WAL append failed and rollback failed: {err}"
            )));
        }
        let seq = self.next_seq;
        self.valid_len = end;
        self.next_seq += 1;
        Ok(seq)
    }

    /// Next sequence number that will be assigned.
    #[must_use]
    pub const fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// WAL file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Length of the valid prefix in bytes.
    #[must_use]
    pub const fn valid_len(&self) -> u64 {
        self.valid_len
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tensornet-wal-unit-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("temp dir");
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).expect("chmod");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn frame(seq: u64, payload: &[u8]) -> Vec<u8> {
        let mut header = [0u8; WAL_HEADER_BYTES];
        header[0..4].copy_from_slice(&WAL_MAGIC);
        header[4..6].copy_from_slice(&WAL_VERSION.to_be_bytes());
        header[6] = WAL_KIND_RECORD;
        header[7] = 0;
        header[8..16].copy_from_slice(&seq.to_be_bytes());
        header[16..20].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        let hc = header_checksum(&header[..20]);
        header[20..52].copy_from_slice(&hc);
        let fc = frame_checksum(&header[..52], payload);
        header[52..84].copy_from_slice(&fc);
        let mut out = Vec::with_capacity(WAL_HEADER_BYTES + payload.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn failed_write_with_successful_rollback_preserves_wal() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Arc::new(Store::open(&state).expect("open"));
        let mut wal = store.open_wal("rollback.wal", 1024, 4096, 1).expect("open");
        wal.replay().expect("replay");
        assert_eq!(wal.append(b"ok").expect("append"), 1);
        let valid_len = wal.valid_len();
        let error = wal
            .append_inner(b"fail", |file, frame, start| {
                file.seek(SeekFrom::Start(start))?;
                file.write_all(&frame[..frame.len() / 2])?;
                Err(io::Error::other("simulated partial write"))
            })
            .expect_err("append must fail");
        assert!(matches!(error, StoreError::Io { .. }), "{error:?}");
        assert_eq!(wal.valid_len(), valid_len);
        assert_eq!(
            fs::metadata(wal.path()).expect("meta").len(),
            valid_len,
            "rollback must truncate the partial frame"
        );
        assert_eq!(wal.append(b"next").expect("append after rollback"), 2);
        drop(wal);
        let mut wal = store
            .open_wal("rollback.wal", 1024, 4096, 1)
            .expect("reopen");
        let replay = wal.replay().expect("replay");
        assert_eq!(replay.records.len(), 2);
        assert_eq!(replay.records[1].payload, b"next");
    }

    #[test]
    fn replay_rejects_sequence_gap_and_overflow_with_valid_checksums() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Arc::new(Store::open(&state).expect("open"));
        let mut gap = frame(1, b"a");
        gap.extend_from_slice(&frame(3, b"c"));
        fs::write(state.join("gap.wal"), &gap).expect("write gap");
        fs::set_permissions(state.join("gap.wal"), fs::Permissions::from_mode(0o600))
            .expect("chmod");
        let mut wal = store.open_wal("gap.wal", 1024, 4096, 1).expect("open gap");
        assert!(matches!(
            wal.replay(),
            Err(StoreError::Sequence {
                expected: 2,
                found: 3,
                ..
            })
        ));
        assert_eq!(fs::read(state.join("gap.wal")).expect("unchanged"), gap);

        let max = frame(u64::MAX, b"x");
        fs::write(state.join("max.wal"), &max).expect("write max");
        fs::set_permissions(state.join("max.wal"), fs::Permissions::from_mode(0o600))
            .expect("chmod");
        let mut wal = store
            .open_wal("max.wal", 1024, 4096, u64::MAX)
            .expect("open max");
        assert!(matches!(wal.replay(), Err(StoreError::Corrupt { .. })));
        assert_eq!(fs::read(state.join("max.wal")).expect("unchanged"), max);
    }

    #[test]
    fn replay_rejects_bad_header_checksum_with_missing_payload() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Arc::new(Store::open(&state).expect("open"));
        let mut header_only = frame(1, b"abc");
        header_only.truncate(WAL_HEADER_BYTES);
        header_only[20] ^= 0xff;
        fs::write(state.join("bad.wal"), &header_only).expect("write bad");
        fs::set_permissions(state.join("bad.wal"), fs::Permissions::from_mode(0o600))
            .expect("chmod");
        let mut wal = store.open_wal("bad.wal", 1024, 4096, 1).expect("open bad");
        assert!(matches!(wal.replay(), Err(StoreError::Corrupt { .. })));
        assert_eq!(
            fs::read(state.join("bad.wal")).expect("unchanged"),
            header_only
        );
    }

    #[test]
    fn replay_rejects_file_over_total_cap_and_failed_rereplay_blocks_append() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Arc::new(Store::open(&state).expect("open"));
        let bytes = frame(1, b"abc");
        fs::write(state.join("cap.wal"), &bytes).expect("write cap");
        fs::set_permissions(state.join("cap.wal"), fs::Permissions::from_mode(0o600))
            .expect("chmod");
        let mut wal = store
            .open_wal("cap.wal", 1024, WAL_HEADER_BYTES, 1)
            .expect("open cap");
        assert!(matches!(wal.replay(), Err(StoreError::TooLarge { .. })));
        assert_eq!(fs::read(state.join("cap.wal")).expect("unchanged"), bytes);

        let mut wal = store.open_wal("cap.wal", 1024, 4096, 1).expect("open ok");
        wal.replay().expect("replay ok");
        // Corrupt the file after a successful replay; a failed re-replay must
        // clear appendability so a stale valid_len cannot be reused.
        let mut corrupted = bytes.clone();
        corrupted[0] ^= 0xff;
        fs::write(state.join("cap.wal"), &corrupted).expect("corrupt");
        assert!(wal.replay().is_err());
        assert!(matches!(
            wal.append(b"x"),
            Err(StoreError::WalNotReplayed(_))
        ));
    }

    #[test]
    fn failed_write_with_failed_rollback_poisons_wal() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Arc::new(Store::open(&state).expect("open"));
        let mut wal = store
            .open_wal("poison.wal", 1024, 4096, 1)
            .expect("open wal");
        wal.replay().expect("replay");
        assert_eq!(wal.append(b"ok").expect("append"), 1);
        let valid_len = wal.valid_len();
        // Replace the handle with a read-only descriptor: write fails and rollback
        // (set_len) also fails, so the WAL must become poisoned.
        let readonly = OpenOptions::new()
            .read(true)
            .open(wal.path())
            .expect("open readonly");
        wal.file = readonly;
        let error = wal.append(b"fail").expect_err("append must fail");
        assert!(matches!(error, StoreError::Poisoned(_)), "{error:?}");
        assert!(matches!(wal.append(b"again"), Err(StoreError::Poisoned(_))));
        assert_eq!(
            fs::metadata(wal.path()).expect("meta").len(),
            valid_len,
            "read-only failed append must not change the file"
        );
    }
}
