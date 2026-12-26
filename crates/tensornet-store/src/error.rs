//! Store error types.

use std::path::PathBuf;

/// Errors from the crash-safe local state store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("state directory {path} is not private: {reason}")]
    InsecureDirectory { path: PathBuf, reason: String },
    #[error("state file {path} has insecure permissions {mode:#o}; expected 0600")]
    InsecurePermissions { path: PathBuf, mode: u32 },
    #[error("state file {path} is owned by uid {uid}, expected effective uid {expected}")]
    WrongOwner {
        path: PathBuf,
        uid: u32,
        expected: u32,
    },
    #[error("state path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    #[error("state directory is already locked by another writer: {0}")]
    Locked(PathBuf),
    #[error("state snapshot is already attached: {0}")]
    AlreadyClaimed(String),
    #[error("invalid state file name: {0}")]
    InvalidName(String),
    #[error("corrupt state file {path} at offset {offset}: {reason}")]
    Corrupt {
        path: PathBuf,
        offset: u64,
        reason: String,
    },
    #[error("state file {path} has unsupported version {version} (expected {expected})")]
    UnsupportedVersion {
        path: PathBuf,
        version: u16,
        expected: u16,
    },
    #[error("WAL sequence error at {path}: expected {expected}, found {found}")]
    Sequence {
        path: PathBuf,
        expected: u64,
        found: u64,
    },
    #[error("state file {path} exceeds maximum size {limit} bytes")]
    TooLarge { path: PathBuf, limit: usize },
    #[error("state file already exists: {0}")]
    AlreadyExists(PathBuf),
    #[error("WAL must be replayed before appending: {0}")]
    WalNotReplayed(PathBuf),
    #[error("WAL is poisoned after a failed write: {0}")]
    Poisoned(String),
    #[error("operation is not supported on this platform: {0}")]
    UnsupportedPlatform(&'static str),
}

impl StoreError {
    /// True for integrity/format/size failures that must fail closed.
    #[must_use]
    pub fn is_corruption(&self) -> bool {
        matches!(
            self,
            Self::Corrupt { .. }
                | Self::UnsupportedVersion { .. }
                | Self::Sequence { .. }
                | Self::TooLarge { .. }
        )
    }
}
