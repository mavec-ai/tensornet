//! Atomic checksummed snapshot envelope.

use std::path::{Path, PathBuf};

use crate::error::StoreError;

/// Magic bytes at the start of every snapshot file.
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"TNSN";
/// Current snapshot envelope version.
pub const SNAPSHOT_VERSION: u16 = 1;
/// Size of the snapshot envelope header in bytes.
pub const SNAPSHOT_HEADER_BYTES: usize = 60;
/// Domain separator for snapshot checksums.
pub const SNAPSHOT_CHECKSUM_DOMAIN: &[u8] = b"tensornet.store.snapshot.v1";

/// Decoded snapshot envelope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotData {
    pub generation: u64,
    pub last_seq: u64,
    pub payload: Vec<u8>,
}

/// Outcome of an atomic snapshot write.
#[derive(Debug)]
pub enum SnapshotWrite {
    /// Snapshot was renamed and the directory entry was synced.
    Durable,
    /// Snapshot was renamed (visible/committed for process-crash recovery) but
    /// the directory fsync failed, so power-loss durability is uncertain.
    PublishedUnsynced {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl SnapshotWrite {
    /// Whether the directory entry was synced.
    #[must_use]
    pub const fn is_durable(&self) -> bool {
        matches!(self, Self::Durable)
    }
}

fn checksum(header_prefix: &[u8], payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(SNAPSHOT_CHECKSUM_DOMAIN);
    hasher.update(header_prefix);
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

#[cfg(unix)]
pub(crate) fn build_snapshot_envelope(
    generation: u64,
    last_seq: u64,
    payload: &[u8],
) -> Result<Vec<u8>, StoreError> {
    let payload_len = u32::try_from(payload.len()).map_err(|_| StoreError::TooLarge {
        path: PathBuf::from("<snapshot>"),
        limit: u32::MAX as usize,
    })?;
    let mut header = [0u8; SNAPSHOT_HEADER_BYTES];
    header[0..4].copy_from_slice(&SNAPSHOT_MAGIC);
    header[4..6].copy_from_slice(&SNAPSHOT_VERSION.to_be_bytes());
    header[6..8].copy_from_slice(&0u16.to_be_bytes());
    header[8..16].copy_from_slice(&generation.to_be_bytes());
    header[16..24].copy_from_slice(&last_seq.to_be_bytes());
    header[24..28].copy_from_slice(&payload_len.to_be_bytes());
    let checksum = checksum(&header[..28], payload);
    header[28..60].copy_from_slice(&checksum);
    let mut out = Vec::with_capacity(SNAPSHOT_HEADER_BYTES + payload.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    Ok(out)
}

pub(crate) fn parse_snapshot_header(
    path: &Path,
    header: &[u8],
    max_payload_bytes: usize,
) -> Result<(u64, u64, usize), StoreError> {
    if header.len() != SNAPSHOT_HEADER_BYTES {
        return Err(StoreError::Corrupt {
            path: path.to_path_buf(),
            offset: 0,
            reason: "snapshot is shorter than its header".to_owned(),
        });
    }
    if header[0..4] != SNAPSHOT_MAGIC {
        return Err(StoreError::Corrupt {
            path: path.to_path_buf(),
            offset: 0,
            reason: "bad snapshot magic".to_owned(),
        });
    }
    let version = u16::from_be_bytes([header[4], header[5]]);
    if version != SNAPSHOT_VERSION {
        return Err(StoreError::UnsupportedVersion {
            path: path.to_path_buf(),
            version,
            expected: SNAPSHOT_VERSION,
        });
    }
    let reserved = u16::from_be_bytes([header[6], header[7]]);
    if reserved != 0 {
        return Err(StoreError::Corrupt {
            path: path.to_path_buf(),
            offset: 6,
            reason: "reserved snapshot header field is non-zero".to_owned(),
        });
    }
    let generation = u64::from_be_bytes(header[8..16].try_into().expect("8 bytes"));
    let last_seq = u64::from_be_bytes(header[16..24].try_into().expect("8 bytes"));
    let payload_len = u32::from_be_bytes(header[24..28].try_into().expect("4 bytes")) as usize;
    if payload_len > max_payload_bytes {
        return Err(StoreError::TooLarge {
            path: path.to_path_buf(),
            limit: max_payload_bytes,
        });
    }
    Ok((generation, last_seq, payload_len))
}

pub(crate) fn verify_snapshot_payload(
    path: &Path,
    header: &[u8],
    payload: &[u8],
) -> Result<SnapshotData, StoreError> {
    let (generation, last_seq, payload_len) = parse_snapshot_header(path, header, payload.len())?;
    if payload_len != payload.len() {
        return Err(StoreError::Corrupt {
            path: path.to_path_buf(),
            offset: SNAPSHOT_HEADER_BYTES as u64,
            reason: format!(
                "snapshot payload length {} does not match header length {payload_len}",
                payload.len()
            ),
        });
    }
    let expected_checksum = checksum(&header[..28], payload);
    if header[28..60] != expected_checksum {
        return Err(StoreError::Corrupt {
            path: path.to_path_buf(),
            offset: 28,
            reason: "snapshot checksum mismatch".to_owned(),
        });
    }
    Ok(SnapshotData {
        generation,
        last_seq,
        payload: payload.to_vec(),
    })
}
