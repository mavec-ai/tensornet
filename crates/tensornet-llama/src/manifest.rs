//! Content-addressed model manifests.
//!
//! A manifest pins the BLAKE3 digest and byte size of a GGUF file together
//! with the placement metadata extracted from its header. `ModelProfile.digest`
//! (and therefore every signed receipt) carries this file digest.

use std::path::Path;

use serde::{Deserialize, Serialize};
use tensornet_core::{Digest, ModelProfile};

use crate::LlamaError;
use crate::gguf::{GgufScan, MAX_LAYERS, scan_gguf};

/// Current manifest format version.
pub const MODEL_MANIFEST_FORMAT: u16 = 1;
/// Maximum model id length in bytes.
pub const MAX_MODEL_ID_BYTES: usize = 64;
/// Maximum file name length in bytes.
pub const MAX_FILE_NAME_BYTES: usize = 255;

/// Content-addressed model manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub format: u16,
    pub id: String,
    /// Base file name only (no directory components).
    pub file_name: String,
    /// BLAKE3 digest of the GGUF file bytes.
    pub digest: Digest,
    pub size_bytes: u64,
    pub architecture: String,
    pub layers: u32,
    pub weights_mb: u64,
    pub kv_kb_per_token: u64,
}

/// Validates a model id: 1..=64 ASCII bytes of `[A-Za-z0-9._-]`.
///
/// # Errors
///
/// Returns [`LlamaError::Manifest`] when the id is empty, too long, or has
/// disallowed characters.
pub fn validate_model_id(id: &str) -> Result<(), LlamaError> {
    if id.is_empty() || id.len() > MAX_MODEL_ID_BYTES {
        return Err(LlamaError::Manifest(format!(
            "model id must be 1..={MAX_MODEL_ID_BYTES} bytes"
        )));
    }
    if !id
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(LlamaError::Manifest(format!(
            "model id has disallowed characters: {id:?}"
        )));
    }
    Ok(())
}

fn validate_file_name(file_name: &str) -> Result<(), LlamaError> {
    if file_name.is_empty() || file_name.len() > MAX_FILE_NAME_BYTES {
        return Err(LlamaError::Manifest(format!(
            "file name must be 1..={MAX_FILE_NAME_BYTES} bytes"
        )));
    }
    if file_name == "." || file_name == ".." {
        return Err(LlamaError::Manifest(
            "file name must not be . or ..".to_owned(),
        ));
    }
    if file_name
        .chars()
        .any(|ch| ch == '/' || ch == '\\' || ch == '\0' || ch.is_control())
    {
        return Err(LlamaError::Manifest(
            "file name must be a single base name with no path separators or control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_architecture(architecture: &str) -> Result<(), LlamaError> {
    if architecture.is_empty()
        || architecture.len() > 32
        || !architecture
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        return Err(LlamaError::Manifest(format!(
            "invalid architecture name: {architecture:?}"
        )));
    }
    Ok(())
}

/// Derives a model id from a GGUF file name.
///
/// Lowercases ASCII alphanumerics, collapses every other run of characters to
/// `-`, drops `.gguf`, and truncates to 64 bytes. Never returns an empty id.
#[must_use]
pub fn derive_model_id(file_name: &str) -> String {
    let bytes = file_name.as_bytes();
    let stem = if bytes.len() >= 5 && bytes[bytes.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        // The last 5 bytes are ASCII, so this slice is on a char boundary.
        &file_name[..file_name.len() - 5]
    } else {
        file_name
    };
    let mut id = String::new();
    let mut last_dash = true;
    for ch in stem.chars() {
        if ch.is_ascii_alphanumeric() {
            id.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if !last_dash {
            id.push('-');
            last_dash = true;
        }
        if id.len() >= MAX_MODEL_ID_BYTES {
            break;
        }
    }
    let trimmed = id.trim_matches('-');
    let trimmed = if trimmed.len() > MAX_MODEL_ID_BYTES {
        trimmed[..MAX_MODEL_ID_BYTES].trim_matches('-')
    } else {
        trimmed
    };
    if trimmed.is_empty() {
        "model".to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl ModelManifest {
    /// Builds a manifest from a completed scan.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaError::Manifest`] for invalid ids or file names.
    pub fn from_scan(id: &str, file_name: &str, scan: &GgufScan) -> Result<Self, LlamaError> {
        validate_model_id(id)?;
        validate_file_name(file_name)?;
        validate_architecture(&scan.info.architecture)?;
        if scan.info.layers == 0 || scan.info.layers > MAX_LAYERS {
            return Err(LlamaError::Manifest(format!(
                "layers {} outside 1..={MAX_LAYERS}",
                scan.info.layers
            )));
        }
        let weights_mb = scan.size_bytes.div_ceil(1_048_576).max(1);
        if scan.info.kv_kb_per_token == 0 {
            return Err(LlamaError::Manifest(
                "kv_kb_per_token must be positive".to_owned(),
            ));
        }
        Ok(Self {
            format: MODEL_MANIFEST_FORMAT,
            id: id.to_owned(),
            file_name: file_name.to_owned(),
            digest: scan.digest,
            size_bytes: scan.size_bytes,
            architecture: scan.info.architecture.clone(),
            layers: scan.info.layers,
            weights_mb,
            kv_kb_per_token: scan.info.kv_kb_per_token,
        })
    }

    /// Scans `path` and derives the id from its file name.
    ///
    /// # Errors
    ///
    /// Returns an error if the file is missing, malformed, or too large.
    pub fn from_gguf(id: &str, path: &Path) -> Result<Self, LlamaError> {
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                LlamaError::Manifest(format!(
                    "model path has no valid UTF-8 file name: {}",
                    path.display()
                ))
            })?;
        let scan = scan_gguf(path)?;
        Self::from_scan(id, file_name, &scan)
    }

    /// Verifies manifest invariants.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaError::Manifest`] if any field is invalid.
    pub fn validate(&self) -> Result<(), LlamaError> {
        if self.format != MODEL_MANIFEST_FORMAT {
            return Err(LlamaError::Manifest(format!(
                "unsupported manifest format {} (expected {MODEL_MANIFEST_FORMAT})",
                self.format
            )));
        }
        validate_model_id(&self.id)?;
        validate_file_name(&self.file_name)?;
        validate_architecture(&self.architecture)?;
        if self.layers == 0 || self.layers > MAX_LAYERS {
            return Err(LlamaError::Manifest(format!(
                "layers {} outside 1..={MAX_LAYERS}",
                self.layers
            )));
        }
        if self.size_bytes == 0 || self.weights_mb == 0 || self.kv_kb_per_token == 0 {
            return Err(LlamaError::Manifest(
                "size_bytes, weights_mb, and kv_kb_per_token must be positive".to_owned(),
            ));
        }
        Ok(())
    }

    /// Re-scans `path` and verifies digest, size, and metadata against this manifest.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaError::DigestMismatch`] when the file does not match, or
    /// another error if the file cannot be read.
    pub fn verify_file(&self, path: &Path) -> Result<(), LlamaError> {
        self.validate()?;
        let scan = scan_gguf(path)?;
        if scan.size_bytes != self.size_bytes {
            return Err(LlamaError::DigestMismatch(format!(
                "size is {} bytes, manifest pins {}",
                scan.size_bytes, self.size_bytes
            )));
        }
        if scan.digest != self.digest {
            return Err(LlamaError::DigestMismatch(
                "BLAKE3 digest does not match the model manifest".to_owned(),
            ));
        }
        let weights_mb = scan.size_bytes.div_ceil(1_048_576).max(1);
        if scan.info.layers != self.layers
            || scan.info.architecture != self.architecture
            || scan.info.kv_kb_per_token != self.kv_kb_per_token
            || weights_mb != self.weights_mb
        {
            return Err(LlamaError::DigestMismatch(
                "GGUF metadata does not match the manifest".to_owned(),
            ));
        }
        Ok(())
    }

    /// Placement profile used by the scheduler and receipts.
    #[must_use]
    pub fn profile(&self) -> ModelProfile {
        ModelProfile {
            id: self.id.clone(),
            digest: self.digest,
            layers: self.layers,
            weights_mb: self.weights_mb,
            kv_kb_per_token: self.kv_kb_per_token,
        }
    }

    /// Hex-encoded BLAKE3 digest.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        hex::encode(self.digest)
    }

    /// Serializes the manifest as pretty JSON.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaError::Manifest`] if serialization fails.
    pub fn to_json_pretty(&self) -> Result<String, LlamaError> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|err| LlamaError::Manifest(err.to_string()))
    }

    /// Parses and validates a manifest from JSON.
    ///
    /// # Errors
    ///
    /// Returns [`LlamaError::Manifest`] if the JSON is invalid or invariants fail.
    pub fn from_json(json: &str) -> Result<Self, LlamaError> {
        let manifest: Self =
            serde_json::from_str(json).map_err(|err| LlamaError::Manifest(err.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufInfo;

    fn scan() -> GgufScan {
        GgufScan {
            info: GgufInfo {
                version: 3,
                tensor_count: 10,
                metadata_count: 8,
                architecture: "llama".to_owned(),
                name: Some("Tiny".to_owned()),
                layers: 30,
                embedding_length: 576,
                head_count: 9,
                head_count_kv: vec![3; 30],
                key_length: 64,
                value_length: 64,
                kv_kb_per_token: 23,
            },
            digest: [7u8; 32],
            size_bytes: 105_454_432,
        }
    }

    #[test]
    fn derives_clean_ids_from_file_names() {
        assert_eq!(
            derive_model_id("SmolLM2-135M-Instruct-Q4_K_M.gguf"),
            "smollm2-135m-instruct-q4-k-m"
        );
        assert_eq!(derive_model_id("Model.GGUF"), "model");
        assert_eq!(derive_model_id("..."), "model");
        assert_eq!(derive_model_id("  weird__name  .bin"), "weird-name-bin");
        // Multi-byte UTF-8 names must never panic or split a character.
        assert_eq!(derive_model_id("模型文件"), "model");
        assert_eq!(derive_model_id("模型.gguf"), "model");
        assert_eq!(derive_model_id("ßeta.gguf"), "eta");
        let long = format!("{}.gguf", "a".repeat(100));
        assert_eq!(derive_model_id(&long).len(), MAX_MODEL_ID_BYTES);
    }

    #[test]
    fn manifest_roundtrip_and_validation() {
        let manifest = ModelManifest::from_scan("tiny", "tiny.gguf", &scan()).expect("manifest");
        assert_eq!(manifest.format, 1);
        assert_eq!(manifest.weights_mb, 101); // 105454432 bytes -> 101 MiB
        assert_eq!(manifest.profile().layers, 30);
        assert_eq!(manifest.profile().digest, [7u8; 32]);
        manifest.validate().expect("valid");

        let json = manifest.to_json_pretty().expect("json");
        let parsed = ModelManifest::from_json(&json).expect("parse");
        assert_eq!(parsed, manifest);

        assert!(ModelManifest::from_scan("bad id", "tiny.gguf", &scan()).is_err());
        assert!(ModelManifest::from_scan("tiny", "../tiny.gguf", &scan()).is_err());
        assert!(ModelManifest::from_scan("tiny", "a/b.gguf", &scan()).is_err());

        let mut bad_format = manifest.clone();
        bad_format.format = 2;
        assert!(bad_format.validate().is_err());
        assert!(
            ModelManifest::from_json(&serde_json::to_string(&bad_format).expect("json")).is_err()
        );

        let mut zero_layers = manifest.clone();
        zero_layers.layers = 0;
        assert!(zero_layers.validate().is_err());
    }
}
