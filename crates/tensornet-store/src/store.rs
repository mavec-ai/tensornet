//! Private state directory, single-writer lock, snapshot claims, and file helpers.

use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::io::Write;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::{SystemTime, UNIX_EPOCH};

use crate::MAX_SNAPSHOT_PAYLOAD_BYTES;
use crate::error::StoreError;
#[cfg(unix)]
use crate::snapshot::build_snapshot_envelope;
use crate::snapshot::{
    SNAPSHOT_HEADER_BYTES, SnapshotData, SnapshotWrite, parse_snapshot_header,
    verify_snapshot_payload,
};
use crate::wal::Wal;

/// Lock file name inside a state directory.
pub const STORE_LOCK_FILE: &str = "LOCK";
/// Maximum accepted state file name length.
pub const MAX_FILE_NAME_BYTES: usize = 128;

#[cfg(unix)]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn io_error(path: &Path, source: io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn map_open_error(path: &Path, error: io::Error) -> StoreError {
    #[cfg(unix)]
    if error.raw_os_error() == Some(libc::ELOOP) {
        return StoreError::NotRegularFile(path.to_path_buf());
    }
    io_error(path, error)
}

fn validate_name(name: &str) -> Result<(), StoreError> {
    if name.is_empty() || name.len() > MAX_FILE_NAME_BYTES || name == "." || name == ".." {
        return Err(StoreError::InvalidName(name.to_owned()));
    }
    if !name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(StoreError::InvalidName(name.to_owned()));
    }
    Ok(())
}

#[cfg(unix)]
fn check_metadata(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if !metadata.is_file() {
        return Err(StoreError::NotRegularFile(path.to_path_buf()));
    }
    let uid = metadata.uid();
    let expected = rustix::process::geteuid().as_raw();
    if uid != expected {
        return Err(StoreError::WrongOwner {
            path: path.to_path_buf(),
            uid,
            expected,
        });
    }
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(StoreError::InsecurePermissions {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_metadata(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    if !metadata.is_file() {
        return Err(StoreError::NotRegularFile(path.to_path_buf()));
    }
    Ok(())
}

fn check_open_file(path: &Path, file: &File) -> Result<(), StoreError> {
    let metadata = file.metadata().map_err(|err| io_error(path, err))?;
    check_metadata(path, &metadata)
}

#[cfg(unix)]
fn check_private_directory(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(StoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: "path is not a real directory".to_owned(),
        });
    }
    let expected = rustix::process::geteuid().as_raw();
    let uid = metadata.uid();
    if uid != expected {
        return Err(StoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: format!("owned by uid {uid}, expected {expected}"),
        });
    }
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(StoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: format!("mode {mode:#o} has group/other permission bits; use chmod 700"),
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_private_directory(path: &Path, metadata: &fs::Metadata) -> Result<(), StoreError> {
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(StoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: "path is not a real directory".to_owned(),
        });
    }
    Ok(())
}

fn open_or_create_private_file(
    path: &Path,
    read: bool,
    write: bool,
) -> Result<(File, bool), StoreError> {
    let mut create = OpenOptions::new();
    create.read(read).write(write).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        create
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    match create.open(path) {
        Ok(file) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                file.set_permissions(fs::Permissions::from_mode(0o600))
                    .map_err(|err| io_error(path, err))?;
            }
            check_open_file(path, &file)?;
            Ok((file, true))
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            let mut open = OpenOptions::new();
            open.read(read).write(write);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
            }
            let file = open.open(path).map_err(|err| map_open_error(path, err))?;
            check_open_file(path, &file)?;
            Ok((file, false))
        }
        Err(err) => Err(map_open_error(path, err)),
    }
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

#[cfg(unix)]
fn unique_temp_path(dir: &Path) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{}-{}", std::process::id(), counter, nanos))
}

/// Opaque guard for a claimed snapshot name.
pub struct ClaimGuard {
    store: Arc<Store>,
    name: String,
}

impl fmt::Debug for ClaimGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ClaimGuard(..)")
    }
}

impl Drop for ClaimGuard {
    fn drop(&mut self) {
        let mut claims = self
            .store
            .claims
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        claims.remove(&self.name);
    }
}

/// Crash-safe local state directory handle.
pub struct Store {
    dir: PathBuf,
    _lock: File,
    claims: Mutex<BTreeSet<String>>,
    #[cfg(test)]
    fail_before_rename: bool,
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store").field("dir", &self.dir).finish()
    }
}

impl Store {
    /// Opens or creates a private state directory and takes the single-writer lock.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for insecure directories/files, lock contention, or I/O errors.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        match fs::symlink_metadata(path) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(StoreError::InsecureDirectory {
                        path: path.to_path_buf(),
                        reason: "path is a symlink".to_owned(),
                    });
                }
                if !metadata.is_dir() {
                    return Err(StoreError::InsecureDirectory {
                        path: path.to_path_buf(),
                        reason: "path is not a directory".to_owned(),
                    });
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
                    fs::DirBuilder::new()
                        .recursive(true)
                        .mode(0o700)
                        .create(path)
                        .map_err(|err| io_error(path, err))?;
                    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
                        .map_err(|err| io_error(path, err))?;
                }
                #[cfg(not(unix))]
                {
                    fs::create_dir_all(path).map_err(|err| io_error(path, err))?;
                }
                let metadata = fs::symlink_metadata(path).map_err(|err| io_error(path, err))?;
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return Err(StoreError::InsecureDirectory {
                        path: path.to_path_buf(),
                        reason: "created path is not a real directory".to_owned(),
                    });
                }
            }
            Err(err) => return Err(io_error(path, err)),
        }
        let metadata = fs::symlink_metadata(path).map_err(|err| io_error(path, err))?;
        check_private_directory(path, &metadata)?;

        let lock_path = path.join(STORE_LOCK_FILE);
        let (lock, _created) = open_or_create_private_file(&lock_path, true, true)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(StoreError::Locked(lock_path));
            }
            Err(std::fs::TryLockError::Error(err)) => return Err(io_error(&lock_path, err)),
        }
        Ok(Self {
            dir: path.to_path_buf(),
            _lock: lock,
            claims: Mutex::new(BTreeSet::new()),
            #[cfg(test)]
            fail_before_rename: false,
        })
    }

    /// State directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Claims a snapshot name for this process; dropping the guard releases it.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::InvalidName`] or [`StoreError::AlreadyClaimed`].
    pub fn claim(self: &Arc<Self>, name: &str) -> Result<ClaimGuard, StoreError> {
        validate_name(name)?;
        let mut claims = self
            .claims
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !claims.insert(name.to_owned()) {
            return Err(StoreError::AlreadyClaimed(name.to_owned()));
        }
        Ok(ClaimGuard {
            store: Arc::clone(self),
            name: name.to_owned(),
        })
    }

    /// Opens or creates a WAL file; the caller must replay before appending.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names/limits, insecure files, or I/O errors.
    pub fn open_wal(
        self: &Arc<Self>,
        name: &str,
        max_record_bytes: usize,
        max_total_bytes: usize,
        first_seq: u64,
    ) -> Result<Wal, StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        let (file, created) = open_or_create_private_file(&path, true, true)?;
        if created {
            sync_dir(&self.dir).map_err(|err| io_error(&self.dir, err))?;
        }
        let len = file.metadata().map_err(|err| io_error(&path, err))?.len();
        Ok(Wal::new(
            Arc::clone(self),
            path,
            file,
            max_record_bytes,
            max_total_bytes,
            first_seq,
            len,
            false,
        ))
    }

    /// Creates a new empty WAL file (or reuses an existing empty orphan).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names/limits, non-empty existing data, or I/O errors.
    pub fn create_wal(
        self: &Arc<Self>,
        name: &str,
        max_record_bytes: usize,
        max_total_bytes: usize,
        first_seq: u64,
    ) -> Result<Wal, StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        let mut create = OpenOptions::new();
        create.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            create
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        match create.open(&path) {
            Ok(file) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    file.set_permissions(fs::Permissions::from_mode(0o600))
                        .map_err(|err| io_error(&path, err))?;
                }
                check_open_file(&path, &file)?;
                sync_dir(&self.dir).map_err(|err| io_error(&self.dir, err))?;
                Ok(Wal::new(
                    Arc::clone(self),
                    path,
                    file,
                    max_record_bytes,
                    max_total_bytes,
                    first_seq,
                    0,
                    true,
                ))
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                let mut open = OpenOptions::new();
                open.read(true).write(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
                }
                let file = open.open(&path).map_err(|err| map_open_error(&path, err))?;
                check_open_file(&path, &file)?;
                let len = file.metadata().map_err(|err| io_error(&path, err))?.len();
                if len != 0 {
                    return Err(StoreError::Corrupt {
                        path,
                        offset: 0,
                        reason: "new WAL already has data".to_owned(),
                    });
                }
                Ok(Wal::new(
                    Arc::clone(self),
                    path,
                    file,
                    max_record_bytes,
                    max_total_bytes,
                    first_seq,
                    0,
                    true,
                ))
            }
            Err(err) => Err(map_open_error(&path, err)),
        }
    }

    /// Reads and validates a snapshot envelope.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for insecure files, oversize/corrupt data, or I/O errors.
    pub fn read_snapshot(
        &self,
        name: &str,
        max_payload_bytes: usize,
    ) -> Result<Option<SnapshotData>, StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        let lstat = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(io_error(&path, err)),
        };
        if lstat.file_type().is_symlink() || !lstat.is_file() {
            return Err(StoreError::NotRegularFile(path));
        }
        let mut open = OpenOptions::new();
        open.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let mut file = open.open(&path).map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                io_error(&path, err)
            } else {
                map_open_error(&path, err)
            }
        })?;
        let metadata = file.metadata().map_err(|err| io_error(&path, err))?;
        if !metadata.is_file() {
            return Err(StoreError::NotRegularFile(path));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if metadata.dev() != lstat.dev() || metadata.ino() != lstat.ino() {
                return Err(StoreError::NotRegularFile(path));
            }
        }
        check_metadata(&path, &metadata)?;
        let max_payload = max_payload_bytes.min(MAX_SNAPSHOT_PAYLOAD_BYTES);
        let limit = SNAPSHOT_HEADER_BYTES
            .checked_add(max_payload)
            .ok_or_else(|| StoreError::TooLarge {
                path: path.clone(),
                limit: max_payload,
            })?;
        let len = metadata.len();
        if len > limit as u64 {
            return Err(StoreError::TooLarge { path, limit });
        }
        if len < SNAPSHOT_HEADER_BYTES as u64 {
            return Err(StoreError::Corrupt {
                path,
                offset: 0,
                reason: "snapshot is shorter than its header".to_owned(),
            });
        }
        let mut header = [0u8; SNAPSHOT_HEADER_BYTES];
        file.read_exact(&mut header)
            .map_err(|err| io_error(&path, err))?;
        let (_, _, payload_len) = parse_snapshot_header(&path, &header, max_payload)?;
        let expected_len = SNAPSHOT_HEADER_BYTES
            .checked_add(payload_len)
            .ok_or_else(|| StoreError::Corrupt {
                path: path.clone(),
                offset: 24,
                reason: "snapshot length overflow".to_owned(),
            })?;
        if len != expected_len as u64 {
            return Err(StoreError::Corrupt {
                path,
                offset: len,
                reason: format!(
                    "snapshot length {len} does not match header length {expected_len}"
                ),
            });
        }
        let mut payload = vec![0u8; payload_len];
        file.read_exact(&mut payload)
            .map_err(|err| io_error(&path, err))?;
        let data = verify_snapshot_payload(&path, &header, &payload)?;
        Ok(Some(data))
    }

    /// Atomically writes a snapshot envelope; rename is the commit point.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names, oversize payloads, or pre-rename I/O errors.
    /// A directory fsync failure after rename is returned as
    /// `Ok(SnapshotWrite::PublishedUnsynced { .. })`.
    pub fn write_snapshot(
        &self,
        name: &str,
        generation: u64,
        last_seq: u64,
        payload: &[u8],
    ) -> Result<SnapshotWrite, StoreError> {
        self.write_snapshot_with_sync(
            name,
            generation,
            last_seq,
            payload,
            MAX_SNAPSHOT_PAYLOAD_BYTES,
            sync_dir,
        )
    }

    fn write_snapshot_with_sync<F>(
        &self,
        name: &str,
        generation: u64,
        last_seq: u64,
        payload: &[u8],
        max_payload_bytes: usize,
        sync_directory: F,
    ) -> Result<SnapshotWrite, StoreError>
    where
        F: FnOnce(&Path) -> io::Result<()>,
    {
        validate_name(name)?;
        if payload.len() > max_payload_bytes {
            return Err(StoreError::TooLarge {
                path: self.dir.join(name),
                limit: max_payload_bytes,
            });
        }
        #[cfg(not(unix))]
        {
            let _ = (generation, last_seq, payload, sync_directory);
            return Err(StoreError::UnsupportedPlatform(
                "atomic snapshot replace requires Unix rename semantics",
            ));
        }
        #[cfg(unix)]
        {
            let path = self.dir.join(name);
            let envelope = build_snapshot_envelope(generation, last_seq, payload).map_err(
                |err| match err {
                    StoreError::TooLarge { limit, .. } => StoreError::TooLarge {
                        path: path.clone(),
                        limit,
                    },
                    other => other,
                },
            )?;
            let mut last_error: Option<StoreError> = None;
            for _ in 0..16 {
                let temp_path = unique_temp_path(&self.dir);
                let mut create = OpenOptions::new();
                create.write(true).create_new(true);
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    create
                        .mode(0o600)
                        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
                }
                let mut file = match create.open(&temp_path) {
                    Ok(file) => file,
                    Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                    Err(err) => return Err(io_error(&temp_path, err)),
                };
                let write_result = (|| -> Result<(), StoreError> {
                    use std::os::unix::fs::PermissionsExt;
                    file.set_permissions(fs::Permissions::from_mode(0o600))
                        .map_err(|err| io_error(&temp_path, err))?;
                    check_open_file(&temp_path, &file)?;
                    file.write_all(&envelope)
                        .map_err(|err| io_error(&temp_path, err))?;
                    file.sync_all().map_err(|err| io_error(&temp_path, err))?;
                    Ok(())
                })();
                if let Err(err) = write_result {
                    let _ = fs::remove_file(&temp_path);
                    return Err(err);
                }
                drop(file);
                #[cfg(test)]
                if self.fail_before_rename {
                    let _ = fs::remove_file(&temp_path);
                    return Err(StoreError::Io {
                        path,
                        source: io::Error::other("simulated pre-rename failure"),
                    });
                }
                match fs::rename(&temp_path, &path) {
                    Ok(()) => {
                        return match sync_directory(&self.dir) {
                            Ok(()) => Ok(SnapshotWrite::Durable),
                            Err(source) => Ok(SnapshotWrite::PublishedUnsynced {
                                path: path.clone(),
                                source,
                            }),
                        };
                    }
                    Err(err) => {
                        let _ = fs::remove_file(&temp_path);
                        last_error = Some(io_error(&path, err));
                        break;
                    }
                }
            }
            Err(last_error.unwrap_or_else(|| StoreError::Io {
                path: self.dir.clone(),
                source: io::Error::new(
                    ErrorKind::AlreadyExists,
                    "could not allocate a unique temporary snapshot file",
                ),
            }))
        }
    }

    /// Removes a state file; a missing file is treated as success.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names or I/O errors.
    pub fn remove_file(&self, name: &str) -> Result<(), StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
            Err(err) => Err(io_error(&path, err)),
        }
    }

    /// Whether a state file exists.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names or I/O errors.
    pub fn file_exists(&self, name: &str) -> Result<bool, StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        match fs::symlink_metadata(&path) {
            Ok(_) => Ok(true),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
            Err(err) => Err(io_error(&path, err)),
        }
    }

    /// Length of a regular state file, or `None` if it does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for invalid names, non-regular paths, or I/O errors.
    pub fn file_len(&self, name: &str) -> Result<Option<u64>, StoreError> {
        validate_name(name)?;
        let path = self.dir.join(name);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(io_error(&path, err)),
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return Err(StoreError::NotRegularFile(path));
        }
        Ok(Some(metadata.len()))
    }

    /// Lists UTF-8 entry names in the state directory (excluding temp files and `LOCK`).
    ///
    /// # Errors
    ///
    /// Returns [`StoreError`] for non-UTF-8 names or I/O errors.
    pub fn list_files(&self) -> Result<Vec<String>, StoreError> {
        let mut names = Vec::new();
        let entries = fs::read_dir(&self.dir).map_err(|err| io_error(&self.dir, err))?;
        for entry in entries {
            let entry = entry.map_err(|err| io_error(&self.dir, err))?;
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                return Err(StoreError::Corrupt {
                    path: self.dir.clone(),
                    offset: 0,
                    reason: "state directory contains a non-UTF-8 file name".to_owned(),
                });
            };
            if name == STORE_LOCK_FILE || name.starts_with(".tmp-") {
                continue;
            }
            names.push(name.to_owned());
        }
        names.sort();
        Ok(names)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tensornet-store-unit-{}-{}",
                std::process::id(),
                TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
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

    #[test]
    fn pre_rename_failure_preserves_existing_snapshot() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let mut store = Store::open(&state).expect("open");
        store
            .write_snapshot("snap", 7, 42, b"old")
            .expect("initial snapshot");
        store.fail_before_rename = true;
        assert!(matches!(
            store.write_snapshot("snap", 8, 43, b"new"),
            Err(StoreError::Io { .. })
        ));
        store.fail_before_rename = false;
        let data = store
            .read_snapshot("snap", 1024)
            .expect("read")
            .expect("present");
        assert_eq!(data.generation, 7);
        assert_eq!(data.last_seq, 42);
        assert_eq!(data.payload, b"old");
        assert!(fs::read_dir(&state).expect("read dir").all(|entry| {
            !entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .starts_with(".tmp-")
        }));
    }

    #[test]
    fn write_snapshot_rejects_payload_over_limit() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Store::open(&state).expect("open");
        let error = store
            .write_snapshot_with_sync("snap", 0, 0, b"12345", 4, |_dir| Ok(()))
            .expect_err("payload over limit");
        assert!(matches!(error, StoreError::TooLarge { limit: 4, .. }));
        assert!(!state.join("snap").exists());
    }

    #[test]
    fn post_rename_directory_sync_failure_is_published_unsynced() {
        let temp = TempDir::new();
        let state = temp.path.join("state");
        let store = Store::open(&state).expect("open");
        let outcome = store
            .write_snapshot_with_sync(
                "snap",
                3,
                9,
                b"payload",
                MAX_SNAPSHOT_PAYLOAD_BYTES,
                |_dir| Err(io::Error::other("simulated dir sync failure")),
            )
            .expect("rename committed");
        assert!(matches!(outcome, SnapshotWrite::PublishedUnsynced { .. }));
        assert!(!outcome.is_durable());
        let data = store
            .read_snapshot("snap", 1024)
            .expect("read")
            .expect("present");
        assert_eq!(data.generation, 3);
        assert_eq!(data.last_seq, 9);
        assert_eq!(data.payload, b"payload");
    }
}
