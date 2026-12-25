#![forbid(unsafe_code)]
//! File-backed Ed25519 identity store for TensorNet nodes.
//!
//! Key files are tiny, exact-length binary files:
//!
//! ```text
//! offset  size  value
//! 0       4     magic "TNID"
//! 4       2     format version, u16 big-endian (1)
//! 6       32    Ed25519 seed
//! ```
//!
//! Total: 38 bytes. On Unix, loading requires the file to be a regular file
//! (not a symlink) with no group/other permission bits; creating publishes the
//! file atomically with a hard link so concurrent creators converge on one
//! key instead of overwriting each other. The seed is never included in
//! errors or `Debug` output.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use tensornet_crypto::Identity;
use thiserror::Error;
use zeroize::Zeroizing;

/// Magic bytes at the start of every identity key file.
pub const KEY_FILE_MAGIC: [u8; 4] = *b"TNID";
/// Current identity key file format version.
pub const KEY_FILE_VERSION: u16 = 1;
/// Exact size of an identity key file in bytes.
pub const KEY_FILE_BYTES: usize = 4 + 2 + 32;

/// Opaque 32-byte secret for binding the node identity to a transport
/// endpoint (for example an iroh `SecretKey`).
///
/// This is the same Ed25519 seed stored in the key file. It is exposed only
/// through this zeroizing, redacted wrapper; `Identity` itself never exposes
/// its seed. `Debug` never prints secret bytes and dropping zeroizes them.
pub struct TransportSecret(Zeroizing<[u8; 32]>);

impl TransportSecret {
    /// Raw 32 bytes for constructing a transport key.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Debug for TransportSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TransportSecret(..)")
    }
}

/// Signing identity plus the transport-bound view of the same Ed25519 seed.
pub struct NodeKey {
    pub identity: Identity,
    pub transport_secret: TransportSecret,
}

impl fmt::Debug for NodeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let node_id = self.identity.node_id().to_string();
        f.debug_struct("NodeKey")
            .field("node_id", &node_id)
            .finish_non_exhaustive()
    }
}

fn node_key_from_seed(seed: Zeroizing<[u8; 32]>) -> NodeKey {
    let identity = Identity::from_seed(*seed);
    NodeKey {
        identity,
        transport_secret: TransportSecret(seed),
    }
}

/// Errors from loading or creating identity key files.
#[derive(Debug, Error)]
pub enum IdentityStoreError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid identity file: {0}")]
    InvalidFormat(String),
    #[error(
        "identity file {path} has insecure permissions {mode:#o}; expected 0600 (run: chmod 600 {path})"
    )]
    InsecurePermissions { path: PathBuf, mode: u32 },
    #[error("identity directory {path} is not private: {reason}")]
    InsecureDirectory { path: PathBuf, reason: String },
    #[error("identity file {path} is owned by uid {uid}, expected effective uid {expected}")]
    WrongOwner {
        path: PathBuf,
        uid: u32,
        expected: u32,
    },
    #[error("identity path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    #[error("identity file already exists: {0}")]
    AlreadyExists(PathBuf),
    #[error("identity path has no file name: {0}")]
    MissingFileName(PathBuf),
    #[error("OS random source unavailable: {0}")]
    Random(String),
}

fn io_error(path: &Path, source: std::io::Error) -> IdentityStoreError {
    IdentityStoreError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn encode_seed(seed: &[u8; 32]) -> Zeroizing<[u8; KEY_FILE_BYTES]> {
    let mut out = Zeroizing::new([0u8; KEY_FILE_BYTES]);
    out[..4].copy_from_slice(&KEY_FILE_MAGIC);
    out[4..6].copy_from_slice(&KEY_FILE_VERSION.to_be_bytes());
    out[6..].copy_from_slice(seed);
    out
}

fn decode_seed(bytes: &[u8]) -> Result<Zeroizing<[u8; 32]>, IdentityStoreError> {
    if bytes.len() != KEY_FILE_BYTES {
        return Err(IdentityStoreError::InvalidFormat(format!(
            "expected {KEY_FILE_BYTES} bytes, got {}",
            bytes.len()
        )));
    }
    if bytes[..4] != KEY_FILE_MAGIC {
        return Err(IdentityStoreError::InvalidFormat(
            "bad magic (not a TensorNet identity file)".to_owned(),
        ));
    }
    let version = u16::from_be_bytes([bytes[4], bytes[5]]);
    if version != KEY_FILE_VERSION {
        return Err(IdentityStoreError::InvalidFormat(format!(
            "unsupported identity file version {version} (expected {KEY_FILE_VERSION})"
        )));
    }
    let mut seed = Zeroizing::new([0u8; 32]);
    seed.copy_from_slice(&bytes[6..]);
    Ok(seed)
}

fn parent_dir(path: &Path) -> Result<PathBuf, IdentityStoreError> {
    if path.file_name().is_none() {
        return Err(IdentityStoreError::MissingFileName(path.to_path_buf()));
    }
    match path.parent() {
        Some(parent) if parent.as_os_str().is_empty() => Ok(PathBuf::from(".")),
        Some(parent) => Ok(parent.to_path_buf()),
        None => Err(IdentityStoreError::MissingFileName(path.to_path_buf())),
    }
}

#[cfg(unix)]
fn check_permissions(path: &Path, metadata: &fs::Metadata) -> Result<(), IdentityStoreError> {
    use std::os::unix::fs::PermissionsExt;
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(IdentityStoreError::InsecurePermissions {
            path: path.to_path_buf(),
            mode,
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_permissions(_path: &Path, _metadata: &fs::Metadata) -> Result<(), IdentityStoreError> {
    Ok(())
}

#[cfg(unix)]
fn effective_uid() -> u32 {
    rustix::process::geteuid().as_raw()
}

/// Requires the effective user to own the key file.
#[cfg(unix)]
fn check_owner(path: &Path, metadata: &fs::Metadata) -> Result<(), IdentityStoreError> {
    use std::os::unix::fs::MetadataExt;
    let uid = metadata.uid();
    let expected = effective_uid();
    if uid != expected {
        return Err(IdentityStoreError::WrongOwner {
            path: path.to_path_buf(),
            uid,
            expected,
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_owner(_path: &Path, _metadata: &fs::Metadata) -> Result<(), IdentityStoreError> {
    Ok(())
}

/// Requires a directory to be owned by the effective user and not writable by
/// group or other users, so nobody else can swap key files or temp paths.
#[cfg(unix)]
fn check_private_directory(path: &Path, metadata: &fs::Metadata) -> Result<(), IdentityStoreError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let expected = effective_uid();
    let uid = metadata.uid();
    if uid != expected {
        return Err(IdentityStoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: format!("owned by uid {uid}, expected {expected}"),
        });
    }
    let mode = metadata.permissions().mode() & 0o777;
    if mode & 0o022 != 0 {
        return Err(IdentityStoreError::InsecureDirectory {
            path: path.to_path_buf(),
            reason: format!(
                "mode {mode:#o} is group/other writable; use a private directory (chmod 700)"
            ),
        });
    }
    Ok(())
}

#[cfg(not(unix))]
fn check_private_directory(
    _path: &Path,
    _metadata: &fs::Metadata,
) -> Result<(), IdentityStoreError> {
    Ok(())
}

fn check_parent_directory(path: &Path) -> Result<PathBuf, IdentityStoreError> {
    let parent = parent_dir(path)?;
    let meta = fs::metadata(&parent).map_err(|err| io_error(&parent, err))?;
    if !meta.is_dir() {
        return Err(IdentityStoreError::Io {
            path: parent,
            source: std::io::Error::from(ErrorKind::NotADirectory),
        });
    }
    check_private_directory(&parent, &meta)?;
    Ok(parent)
}

/// Loads an existing identity from `path`.
///
/// Rejects symlinks, non-regular files, Unix files with group/other permission
/// bits, oversized files, wrong magic, unsupported versions, and non-exact
/// lengths.
///
/// # Errors
///
/// Returns [`IdentityStoreError::Io`] (including `NotFound` when the file does
/// not exist), [`IdentityStoreError::NotRegularFile`],
/// [`IdentityStoreError::InsecurePermissions`], or
/// [`IdentityStoreError::InvalidFormat`].
pub fn load(path: &Path) -> Result<Identity, IdentityStoreError> {
    load_node_key(path).map(|key| key.identity)
}

/// Loads an existing key file and returns both the signing identity and the
/// transport-bound secret for the same seed.
///
/// # Errors
///
/// Returns the same errors as [`load`].
pub fn load_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError> {
    let metadata = fs::symlink_metadata(path).map_err(|err| io_error(path, err))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(IdentityStoreError::NotRegularFile(path.to_path_buf()));
    }
    check_permissions(path, &metadata)?;
    check_owner(path, &metadata)?;
    check_parent_directory(path)?;

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Never follow a symlink and never block opening a swapped-in FIFO;
        // the handle metadata check below rejects non-regular files.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        #[cfg(unix)]
        Err(err) if err.raw_os_error() == Some(libc::ELOOP) => {
            return Err(IdentityStoreError::NotRegularFile(path.to_path_buf()));
        }
        Err(err) => return Err(io_error(path, err)),
    };
    let handle_metadata = file.metadata().map_err(|err| io_error(path, err))?;
    if !handle_metadata.is_file() {
        return Err(IdentityStoreError::NotRegularFile(path.to_path_buf()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        // Defend against a swap between lstat and open even inside a private
        // directory: the opened descriptor must be the inspected inode.
        if handle_metadata.dev() != metadata.dev() || handle_metadata.ino() != metadata.ino() {
            return Err(IdentityStoreError::NotRegularFile(path.to_path_buf()));
        }
    }
    check_permissions(path, &handle_metadata)?;
    check_owner(path, &handle_metadata)?;

    let mut bytes = Zeroizing::new(Vec::with_capacity(KEY_FILE_BYTES + 1));
    file.take((KEY_FILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|err| io_error(path, err))?;
    if bytes.len() > KEY_FILE_BYTES {
        return Err(IdentityStoreError::InvalidFormat(format!(
            "file is larger than {KEY_FILE_BYTES} bytes"
        )));
    }
    let seed = decode_seed(&bytes)?;
    Ok(node_key_from_seed(seed))
}

fn ensure_parent_dir(parent: &Path) -> Result<(), IdentityStoreError> {
    let existing = match fs::metadata(parent) {
        Ok(meta) => Some(meta),
        Err(err) if err.kind() == ErrorKind::NotFound => None,
        Err(err) => return Err(io_error(parent, err)),
    };
    let meta = match existing {
        Some(meta) => meta,
        None => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .map_err(|err| io_error(parent, err))?;
            }
            #[cfg(not(unix))]
            {
                fs::create_dir_all(parent).map_err(|err| io_error(parent, err))?;
            }
            fs::metadata(parent).map_err(|err| io_error(parent, err))?
        }
    };
    if !meta.is_dir() {
        return Err(IdentityStoreError::Io {
            path: parent.to_path_buf(),
            source: std::io::Error::from(ErrorKind::NotADirectory),
        });
    }
    check_private_directory(parent, &meta)
}

fn create_temp_file(parent: &Path) -> Result<(PathBuf, File), IdentityStoreError> {
    for _ in 0..16 {
        let name = format!(
            ".tensornet-id-{}-{}.tmp",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let tmp_path = parent.join(name);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&tmp_path) {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(io_error(&tmp_path, err)),
        }
    }
    Err(IdentityStoreError::Io {
        path: parent.to_path_buf(),
        source: std::io::Error::new(
            ErrorKind::AlreadyExists,
            "could not allocate a unique temporary key file",
        ),
    })
}

fn write_new_key_file(mut file: File, path: &Path, bytes: &[u8]) -> Result<(), IdentityStoreError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(fs::Permissions::from_mode(0o600))
            .map_err(|err| io_error(path, err))?;
    }
    file.write_all(bytes).map_err(|err| io_error(path, err))?;
    file.sync_all().map_err(|err| io_error(path, err))?;
    Ok(())
}

/// Creates a new identity key file at `path`.
///
/// Fails with [`IdentityStoreError::AlreadyExists`] if `path` already exists;
/// never overwrites an existing file. Missing parent directories are created
/// with mode `0700` (Unix). The key is published atomically via a hard link so
/// two racing creators cannot replace each other's key.
///
/// # Errors
///
/// Returns [`IdentityStoreError::AlreadyExists`], [`IdentityStoreError::Random`],
/// or an I/O/format error.
pub fn create(path: &Path) -> Result<Identity, IdentityStoreError> {
    create_node_key(path).map(|key| key.identity)
}

/// Creates a new key file and returns both the signing identity and the
/// transport-bound secret for the same seed.
///
/// # Errors
///
/// Returns the same errors as [`create`].
pub fn create_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError> {
    if path.file_name().is_none() {
        return Err(IdentityStoreError::MissingFileName(path.to_path_buf()));
    }
    match fs::symlink_metadata(path) {
        Ok(_) => return Err(IdentityStoreError::AlreadyExists(path.to_path_buf())),
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(io_error(path, err)),
    }
    let parent = parent_dir(path)?;
    ensure_parent_dir(&parent)?;

    let mut seed = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut seed[..]).map_err(|err| IdentityStoreError::Random(err.to_string()))?;
    let bytes = encode_seed(&seed);
    let (tmp_path, file) = create_temp_file(&parent)?;
    let result =
        write_new_key_file(file, &tmp_path, &bytes[..]).and_then(|()| {
            match fs::hard_link(&tmp_path, path) {
                Ok(()) => {
                    let _ = File::open(&parent).and_then(|dir| dir.sync_all());
                    Ok(node_key_from_seed(seed))
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                    Err(IdentityStoreError::AlreadyExists(path.to_path_buf()))
                }
                Err(err) => Err(io_error(path, err)),
            }
        });
    let _ = fs::remove_file(&tmp_path);
    result
}

/// Loads `path`, creating a fresh identity if (and only if) it does not exist.
///
/// Concurrent callers converge on a single key: if another process wins the
/// creation race, this returns the winner's identity after reloading.
///
/// # Errors
///
/// Returns the same errors as [`load`] and [`create`]; existing files are
/// never overwritten or permission-repaired.
pub fn load_or_create(path: &Path) -> Result<Identity, IdentityStoreError> {
    load_or_create_node_key(path).map(|key| key.identity)
}

/// Loads or creates a key file, returning both the signing identity and the
/// transport-bound secret for the same seed.
///
/// # Errors
///
/// Returns the same errors as [`load_or_create`].
pub fn load_or_create_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError> {
    match load_node_key(path) {
        Ok(key) => Ok(key),
        Err(IdentityStoreError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
            match create_node_key(path) {
                Ok(key) => Ok(key),
                Err(IdentityStoreError::AlreadyExists(_)) => load_node_key(path),
                Err(err) => Err(err),
            }
        }
        Err(err) => Err(err),
    }
}

/// Generates a fresh ephemeral key pair (signing identity + transport secret)
/// without touching the filesystem.
///
/// # Errors
///
/// Returns [`IdentityStoreError::Random`] when the OS random source fails.
pub fn generate_node_key() -> Result<NodeKey, IdentityStoreError> {
    let mut seed = Zeroizing::new([0u8; 32]);
    getrandom::fill(&mut seed[..]).map_err(|err| IdentityStoreError::Random(err.to_string()))?;
    Ok(node_key_from_seed(seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    use tensornet_crypto::Identity;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "tensornet-identity-test-{}",
                uuid::Uuid::new_v4().simple()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&path, fs::Permissions::from_mode(0o700))
                    .expect("chmod temp dir");
            }
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::symlink_metadata(path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777
    }

    #[test]
    fn create_writes_exact_format_with_private_permissions() {
        let dir = TempDir::new();
        let path = dir.path.join("identity.key");
        let identity = create(&path).expect("create");
        assert_eq!(identity.node_id(), load(&path).expect("load").node_id());

        let bytes = fs::read(&path).expect("read");
        assert_eq!(bytes.len(), KEY_FILE_BYTES);
        assert_eq!(&bytes[..4], b"TNID");
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), KEY_FILE_VERSION);
        #[cfg(unix)]
        assert_eq!(mode_of(&path), 0o600);
    }

    #[test]
    fn create_never_overwrites_existing_key() {
        let dir = TempDir::new();
        let path = dir.path.join("identity.key");
        let first = create(&path).expect("first create");
        let original = fs::read(&path).expect("read");
        let error = create(&path).expect_err("second create must fail");
        assert!(matches!(error, IdentityStoreError::AlreadyExists(p) if p == path));
        assert_eq!(fs::read(&path).expect("read"), original);
        assert_eq!(
            load(&path).expect("load").node_id(),
            first.node_id(),
            "existing key must stay untouched"
        );
    }

    #[test]
    fn load_or_create_is_idempotent() {
        let dir = TempDir::new();
        let path = dir.path.join("nested").join("identity.key");
        let first = load_or_create(&path).expect("first");
        let second = load_or_create(&path).expect("second");
        assert_eq!(first.node_id(), second.node_id());
        #[cfg(unix)]
        assert_eq!(mode_of(&path), 0o600);
    }

    #[test]
    fn concurrent_load_or_create_converges_on_one_key() {
        let dir = TempDir::new();
        let path = dir.path.join("race.key");
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let path = path.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                load_or_create(&path)
            }));
        }
        let mut ids = Vec::new();
        for handle in handles {
            let identity = handle.join().expect("thread panicked").expect("identity");
            ids.push(identity.node_id());
        }
        assert!(
            ids.windows(2).all(|pair| pair[0] == pair[1]),
            "all concurrent callers must see the same identity"
        );
        assert_eq!(load(&path).expect("load").node_id(), ids[0]);
        assert_eq!(fs::read(&path).expect("read").len(), KEY_FILE_BYTES);
    }

    #[test]
    fn rejects_loose_permissions() {
        let dir = TempDir::new();
        let path = dir.path.join("identity.key");
        create(&path).expect("create");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("chmod");
            let error = load(&path).expect_err("must reject");
            assert!(
                matches!(
                    error,
                    IdentityStoreError::InsecurePermissions { mode: 0o644, .. }
                ),
                "got {error:?}"
            );
            // Never silently repair permissions.
            let error = load_or_create(&path).expect_err("must reject");
            assert!(matches!(
                error,
                IdentityStoreError::InsecurePermissions { .. }
            ));
            assert_eq!(mode_of(&path), 0o644);
        }
        #[cfg(not(unix))]
        let _ = path;
    }

    fn write_raw(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("write raw key");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o600)).expect("chmod");
        }
    }

    #[test]
    fn rejects_malformed_files() {
        let dir = TempDir::new();
        let identity = Identity::from_seed([7u8; 32]);
        let valid = encode_seed(&[7u8; 32]);
        assert_eq!(Identity::from_seed([7u8; 32]).node_id(), identity.node_id());

        let mut wrong_magic = valid.clone();
        wrong_magic[0] = b'X';
        let mut wrong_version = valid.clone();
        wrong_version[4..6].copy_from_slice(&2u16.to_be_bytes());
        let mut too_long = valid.to_vec();
        too_long.push(0);

        let cases: [(&str, &[u8]); 5] = [
            ("wrong-magic", &wrong_magic[..]),
            ("wrong-version", &wrong_version[..]),
            ("truncated", &valid[..KEY_FILE_BYTES - 1]),
            ("too-long", &too_long),
            ("empty", &[]),
        ];
        for (name, bytes) in cases {
            let path = dir.path.join(format!("{name}.key"));
            write_raw(&path, bytes);
            let error = load(&path).expect_err("malformed key must fail");
            assert!(
                matches!(error, IdentityStoreError::InvalidFormat(_)),
                "{name}: got {error:?}"
            );
        }
    }

    #[test]
    fn debug_and_error_messages_do_not_leak_seed() {
        fn hex(bytes: &[u8]) -> String {
            bytes.iter().map(|byte| format!("{byte:02x}")).collect()
        }

        let dir = TempDir::new();
        let seed = [0xABu8; 32];
        let path = dir.path.join("identity.key");
        write_raw(&path, &encode_seed(&seed)[..]);
        let identity = load(&path).expect("load");
        let seed_hex = hex(&seed);
        let debug = format!("{identity:?}");
        assert!(debug.contains(&identity.node_id().to_string()));
        assert!(
            !debug.contains(&seed_hex),
            "Debug must not contain seed bytes: {debug}"
        );

        // Even a malformed file that carries the seed bytes must not surface
        // the seed through Display or Debug of the error.
        let mut wrong_version = encode_seed(&seed);
        wrong_version[4..6].copy_from_slice(&2u16.to_be_bytes());
        let bad = dir.path.join("bad.key");
        write_raw(&bad, &wrong_version[..]);
        let error = load(&bad).expect_err("wrong version must fail");
        let rendered = format!("{error} {error:?}");
        assert!(
            !rendered.contains(&seed_hex),
            "error must not contain seed bytes: {rendered}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_and_directories() {
        let dir = TempDir::new();
        let real = dir.path.join("real.key");
        create(&real).expect("create");
        let link = dir.path.join("link.key");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        assert!(matches!(
            load(&link),
            Err(IdentityStoreError::NotRegularFile(path)) if path == link
        ));
        assert!(matches!(
            load_or_create(&link),
            Err(IdentityStoreError::NotRegularFile(path)) if path == link
        ));

        let subdir = dir.path.join("subdir");
        fs::create_dir(&subdir).expect("dir");
        assert!(matches!(
            load(&subdir),
            Err(IdentityStoreError::NotRegularFile(_))
        ));
        assert!(matches!(
            create(&subdir),
            Err(IdentityStoreError::AlreadyExists(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_shared_or_group_writable_parent_directories() {
        use std::os::unix::fs::PermissionsExt;

        for mode in [0o777, 0o770, 0o722] {
            let dir = TempDir::new();
            let shared = dir.path.join(format!("shared-{mode:o}"));
            fs::create_dir(&shared).expect("shared dir");
            fs::set_permissions(&shared, fs::Permissions::from_mode(mode)).expect("chmod shared");
            let path = shared.join("identity.key");

            let error = create(&path).expect_err("shared parent must be rejected");
            assert!(
                matches!(error, IdentityStoreError::InsecureDirectory { .. }),
                "mode {mode:o}: got {error:?}"
            );
            assert!(!path.exists(), "create must not leave a key behind");

            // Even a pre-existing 0600 key is rejected when the parent is
            // shared, because another user could have planted or swap it.
            let planted = shared.join("planted.key");
            write_raw(&planted, &encode_seed(&[5u8; 32])[..]);
            let error = load(&planted).expect_err("shared parent load must fail");
            assert!(
                matches!(error, IdentityStoreError::InsecureDirectory { .. }),
                "mode {mode:o}: got {error:?}"
            );
            let error = load_or_create(&planted).expect_err("shared parent load_or_create");
            assert!(
                matches!(error, IdentityStoreError::InsecureDirectory { .. }),
                "mode {mode:o}: got {error:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn missing_parent_directories_are_private() {
        let dir = TempDir::new();
        let nested = dir.path.join("a").join("b");
        let path = nested.join("identity.key");
        load_or_create(&path).expect("create nested");
        assert_eq!(mode_of(&dir.path.join("a")), 0o700);
        assert_eq!(mode_of(&nested), 0o700);
        assert_eq!(mode_of(&path), 0o600);
    }

    #[test]
    fn missing_file_name_is_reported() {
        let error = create(Path::new("/")).expect_err("must fail");
        assert!(matches!(error, IdentityStoreError::MissingFileName(_)));
    }

    #[test]
    fn node_key_shares_seed_with_transport_secret() {
        let dir = TempDir::new();
        let path = dir.path.join("node.key");
        let key = create_node_key(&path).expect("create node key");
        let bytes = fs::read(&path).expect("read key file");
        assert_eq!(bytes.len(), KEY_FILE_BYTES);
        assert_eq!(&bytes[..4], &KEY_FILE_MAGIC);
        assert_eq!(u16::from_be_bytes([bytes[4], bytes[5]]), KEY_FILE_VERSION);
        assert_eq!(
            key.transport_secret.as_bytes().as_slice(),
            &bytes[6..],
            "transport secret must be the same seed stored in the file"
        );

        let loaded = load_node_key(&path).expect("load node key");
        assert_eq!(loaded.identity.node_id(), key.identity.node_id());
        assert_eq!(
            loaded.transport_secret.as_bytes(),
            key.transport_secret.as_bytes()
        );
        assert_eq!(
            load(&path).expect("load identity").node_id(),
            key.identity.node_id()
        );
        assert_eq!(
            load_or_create_node_key(&path)
                .expect("load or create")
                .identity
                .node_id(),
            key.identity.node_id()
        );
    }

    #[test]
    fn node_key_debug_redacts_secret() {
        let dir = TempDir::new();
        let path = dir.path.join("node.key");
        let key = create_node_key(&path).expect("create node key");
        let seed_hex: String = key
            .transport_secret
            .as_bytes()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let key_debug = format!("{key:?}");
        assert!(key_debug.contains(&key.identity.node_id().to_string()));
        assert!(!key_debug.contains(&seed_hex));
        assert_eq!(format!("{:?}", key.transport_secret), "TransportSecret(..)");
    }

    #[test]
    fn generate_node_key_is_random_and_valid() {
        let first = generate_node_key().expect("generate first");
        let second = generate_node_key().expect("generate second");
        assert_ne!(first.identity.node_id(), second.identity.node_id());
        assert_ne!(
            first.transport_secret.as_bytes(),
            second.transport_secret.as_bytes()
        );
        let debug = format!("{first:?}");
        assert!(debug.contains(&first.identity.node_id().to_string()));
        assert!(!debug.contains("TransportSecret"));
    }
}
