#![forbid(unsafe_code)]
//! Crash-safe local state store primitives for TensorNet (M6-B).
//!
//! This crate provides a private state directory with a single-writer lock,
//! per-snapshot claim guards, checksummed framed WAL files with header and
//! frame checksums, and atomic checksummed snapshots with generation rotation.
//! Payloads are opaque bytes; domain crates encode their own versioned state.

pub mod error;
pub mod snapshot;
pub mod store;
pub mod wal;

pub use error::StoreError;
pub use snapshot::{
    SNAPSHOT_CHECKSUM_DOMAIN, SNAPSHOT_HEADER_BYTES, SNAPSHOT_MAGIC, SNAPSHOT_VERSION,
    SnapshotData, SnapshotWrite,
};
pub use store::{ClaimGuard, MAX_FILE_NAME_BYTES, STORE_LOCK_FILE, Store};
pub use wal::{
    WAL_FRAME_CHECKSUM_DOMAIN, WAL_HEADER_BYTES, WAL_HEADER_CHECKSUM_DOMAIN, WAL_KIND_RECORD,
    WAL_MAGIC, WAL_VERSION, Wal, WalRecord, WalReplay,
};

/// Maximum snapshot payload accepted by [`Store`] snapshots.
pub const MAX_SNAPSHOT_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
