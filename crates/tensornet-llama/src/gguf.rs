//! Bounded GGUF metadata parser and file scanner.
//!
//! We parse only the metadata region with hard limits on every length and
//! count, then stop before tensor data. This is not a full model validator;
//! it establishes that the file is a structurally sane GGUF v2/v3 container
//! and extracts the fields needed for placement and layer-token accounting.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use blake3::Hasher;
use tensornet_core::Digest;

use crate::LlamaError;

/// Largest model file we will scan (512 GiB).
pub const MAX_MODEL_BYTES: u64 = 512 * 1024 * 1024 * 1024;
const MAX_METADATA_COUNT: u64 = 1_000_000;
const MAX_TENSOR_COUNT: u64 = 1_000_000;
const MAX_KEY_BYTES: u64 = 4_096;
const MAX_STRING_BYTES: u64 = 64 * 1024;
const MAX_ARRAY_LEN: u64 = 100_000_000;

/// Largest supported layer count.
pub const MAX_LAYERS: u32 = 4_096;
const MAX_EMBEDDING_LENGTH: u32 = 4_000_000;
const MAX_HEAD_COUNT: u32 = 4_096;
const MAX_HEAD_DIM: u32 = 1_000_000;

/// Metadata extracted from a GGUF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufInfo {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
    pub architecture: String,
    pub name: Option<String>,
    pub layers: u32,
    pub embedding_length: u32,
    pub head_count: u32,
    /// KV heads per layer (length == layers).
    pub head_count_kv: Vec<u32>,
    pub key_length: u32,
    pub value_length: u32,
    /// KV-cache growth per context token for the whole model, in KiB (f16 KV).
    pub kv_kb_per_token: u64,
}

/// Result of scanning a model file: parsed metadata + content digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufScan {
    pub info: GgufInfo,
    pub digest: Digest,
    pub size_bytes: u64,
}

#[derive(Debug)]
enum GgufValue {
    Uint(u64),
    String(String),
    UintArray(Vec<u32>),
}

struct MetaReader<R> {
    reader: R,
    pos: u64,
    len: u64,
}

impl<R: Read + Seek> MetaReader<R> {
    fn new(reader: R, len: u64) -> Self {
        Self {
            reader,
            pos: 0,
            len,
        }
    }

    fn into_inner(self) -> R {
        self.reader
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), LlamaError> {
        let end = self
            .pos
            .checked_add(buf.len() as u64)
            .ok_or_else(|| LlamaError::Gguf("metadata offset overflow".to_owned()))?;
        if end > self.len {
            return Err(LlamaError::Gguf(format!(
                "unexpected end of file at offset {} (file is {} bytes)",
                self.pos, self.len
            )));
        }
        self.reader.read_exact(buf).map_err(|err| {
            LlamaError::Gguf(format!("read failed at offset {}: {err}", self.pos))
        })?;
        self.pos = end;
        Ok(())
    }

    fn skip(&mut self, bytes: u64) -> Result<(), LlamaError> {
        let end = self
            .pos
            .checked_add(bytes)
            .ok_or_else(|| LlamaError::Gguf("metadata skip overflow".to_owned()))?;
        if end > self.len {
            return Err(LlamaError::Gguf(format!(
                "metadata claims {bytes} bytes past end of file at offset {}",
                self.pos
            )));
        }
        self.reader
            .seek(SeekFrom::Start(end))
            .map_err(|err| LlamaError::Gguf(format!("seek failed: {err}")))?;
        self.pos = end;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, LlamaError> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(buf[0])
    }

    fn read_u16(&mut self) -> Result<u16, LlamaError> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_i16(&mut self) -> Result<i16, LlamaError> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> Result<u32, LlamaError> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_i32(&mut self) -> Result<i32, LlamaError> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64, LlamaError> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> Result<i64, LlamaError> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_f32(&mut self) -> Result<f32, LlamaError> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(f32::from_le_bytes(buf))
    }

    fn read_f64(&mut self) -> Result<f64, LlamaError> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(f64::from_le_bytes(buf))
    }

    fn read_bool(&mut self) -> Result<bool, LlamaError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(LlamaError::Gguf(format!("invalid bool byte {other}"))),
        }
    }

    fn read_string_body(&mut self, len: u64) -> Result<String, LlamaError> {
        if len > MAX_STRING_BYTES {
            return Err(LlamaError::Gguf(format!(
                "string of {len} bytes exceeds limit {MAX_STRING_BYTES}"
            )));
        }
        let len = usize::try_from(len)
            .map_err(|_| LlamaError::Gguf("string length does not fit usize".to_owned()))?;
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| LlamaError::Gguf("string is not valid UTF-8".to_owned()))
    }
}

fn is_relevant_key(key: &str) -> bool {
    key == "general.architecture"
        || key == "general.name"
        || key.ends_with(".block_count")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".rope.dimension_count")
}

fn fixed_scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2..=3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_metadata<R: Read + Seek>(reader: &mut MetaReader<R>) -> Result<GgufInfo, LlamaError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(LlamaError::Gguf(
            "missing GGUF magic bytes (not a GGUF file)".to_owned(),
        ));
    }
    let version = reader.read_u32()?;
    if !(2..=3).contains(&version) {
        return Err(LlamaError::Gguf(format!(
            "unsupported GGUF version {version} (expected 2 or 3)"
        )));
    }
    let tensor_count = reader.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(LlamaError::Gguf(format!(
            "tensor count {tensor_count} exceeds limit {MAX_TENSOR_COUNT}"
        )));
    }
    let metadata_count = reader.read_u64()?;
    if metadata_count > MAX_METADATA_COUNT {
        return Err(LlamaError::Gguf(format!(
            "metadata count {metadata_count} exceeds limit {MAX_METADATA_COUNT}"
        )));
    }

    let mut values: BTreeMap<String, GgufValue> = BTreeMap::new();
    for _ in 0..metadata_count {
        let key_len = reader.read_u64()?;
        if key_len == 0 || key_len > MAX_KEY_BYTES {
            return Err(LlamaError::Gguf(format!(
                "metadata key length {key_len} outside 1..={MAX_KEY_BYTES}"
            )));
        }
        let key = reader.read_string_body(key_len)?;
        let value_type = reader.read_u32()?;
        let relevant = is_relevant_key(&key);
        match value_type {
            0 => {
                let value = reader.read_u8()?;
                if relevant {
                    values.insert(key, GgufValue::Uint(u64::from(value)));
                }
            }
            1 => {
                let _ = reader.read_u8()?;
            }
            2 => {
                let value = reader.read_u16()?;
                if relevant {
                    values.insert(key, GgufValue::Uint(u64::from(value)));
                }
            }
            3 => {
                let _ = reader.read_i16()?;
            }
            4 => {
                let value = reader.read_u32()?;
                if relevant {
                    values.insert(key, GgufValue::Uint(u64::from(value)));
                }
            }
            5 => {
                let _ = reader.read_i32()?;
            }
            6 => {
                let _ = reader.read_f32()?;
            }
            7 => {
                let _ = reader.read_bool()?;
            }
            8 => {
                let len = reader.read_u64()?;
                if len > MAX_STRING_BYTES {
                    return Err(LlamaError::Gguf(format!(
                        "metadata string for {key} exceeds {MAX_STRING_BYTES} bytes"
                    )));
                }
                if relevant {
                    let value = reader.read_string_body(len)?;
                    values.insert(key, GgufValue::String(value));
                } else {
                    reader.skip(len)?;
                }
            }
            9 => {
                let elem_type = reader.read_u32()?;
                let count = reader.read_u64()?;
                if count > MAX_ARRAY_LEN {
                    return Err(LlamaError::Gguf(format!(
                        "metadata array for {key} has {count} elements (limit {MAX_ARRAY_LEN})"
                    )));
                }
                let collect = relevant && key.ends_with(".attention.head_count_kv");
                if collect {
                    if count > u64::from(MAX_LAYERS) {
                        return Err(LlamaError::Gguf(format!(
                            "per-layer array for {key} has {count} elements (limit {MAX_LAYERS})"
                        )));
                    }
                    let mut collected = Vec::with_capacity(count as usize);
                    for _ in 0..count {
                        let value: u64 = match elem_type {
                            0 => u64::from(reader.read_u8()?),
                            2 => u64::from(reader.read_u16()?),
                            4 => u64::from(reader.read_u32()?),
                            10 => reader.read_u64()?,
                            other => {
                                return Err(LlamaError::Gguf(format!(
                                    "unsupported element type {other} for {key}"
                                )));
                            }
                        };
                        let value = u32::try_from(value).map_err(|_| {
                            LlamaError::Gguf(format!("value out of range in {key}"))
                        })?;
                        collected.push(value);
                    }
                    values.insert(key, GgufValue::UintArray(collected));
                } else if let Some(size) = fixed_scalar_size(elem_type) {
                    let bytes = count
                        .checked_mul(size)
                        .ok_or_else(|| LlamaError::Gguf("array byte size overflow".to_owned()))?;
                    reader.skip(bytes)?;
                } else if elem_type == 8 {
                    for _ in 0..count {
                        let len = reader.read_u64()?;
                        reader.skip(len)?;
                    }
                } else {
                    return Err(LlamaError::Gguf(format!(
                        "unsupported array element type {elem_type} for {key}"
                    )));
                }
            }
            10 => {
                let value = reader.read_u64()?;
                if relevant {
                    values.insert(key, GgufValue::Uint(value));
                }
            }
            11 => {
                let _ = reader.read_i64()?;
            }
            12 => {
                let _ = reader.read_f64()?;
            }
            other => {
                return Err(LlamaError::Gguf(format!(
                    "unsupported GGUF value type {other} for key {key}"
                )));
            }
        }
    }
    extract_info(version, tensor_count, metadata_count, &values)
}

fn get_uint(values: &BTreeMap<String, GgufValue>, key: &str) -> Result<u64, LlamaError> {
    match values.get(key) {
        Some(GgufValue::Uint(value)) => Ok(*value),
        Some(_) => Err(LlamaError::Gguf(format!(
            "metadata {key} must be an unsigned integer"
        ))),
        None => Err(LlamaError::Gguf(format!("missing metadata {key}"))),
    }
}

fn optional_u32(
    values: &BTreeMap<String, GgufValue>,
    key: &str,
) -> Result<Option<u32>, LlamaError> {
    match values.get(key) {
        None => Ok(None),
        Some(GgufValue::Uint(value)) => {
            let value = u32::try_from(*value)
                .map_err(|_| LlamaError::Gguf(format!("metadata {key} out of range")))?;
            Ok(Some(value))
        }
        Some(_) => Err(LlamaError::Gguf(format!(
            "metadata {key} must be an unsigned integer"
        ))),
    }
}

fn valid_architecture(architecture: &str) -> bool {
    !architecture.is_empty()
        && architecture.len() <= 32
        && architecture
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

fn extract_info(
    version: u32,
    tensor_count: u64,
    metadata_count: u64,
    values: &BTreeMap<String, GgufValue>,
) -> Result<GgufInfo, LlamaError> {
    let architecture = match values.get("general.architecture") {
        Some(GgufValue::String(value)) => value.clone(),
        Some(_) => {
            return Err(LlamaError::Gguf(
                "general.architecture must be a string".to_owned(),
            ));
        }
        None => {
            return Err(LlamaError::Gguf(
                "missing metadata general.architecture".to_owned(),
            ));
        }
    };
    if !valid_architecture(&architecture) {
        return Err(LlamaError::Gguf(format!(
            "invalid architecture name: {architecture:?}"
        )));
    }

    let layers = u32::try_from(get_uint(values, &format!("{architecture}.block_count"))?)
        .map_err(|_| LlamaError::Gguf("block_count out of range".to_owned()))?;
    if layers == 0 || layers > MAX_LAYERS {
        return Err(LlamaError::Gguf(format!(
            "block_count {layers} outside 1..={MAX_LAYERS}"
        )));
    }

    let embedding_length = u32::try_from(get_uint(
        values,
        &format!("{architecture}.embedding_length"),
    )?)
    .map_err(|_| LlamaError::Gguf("embedding_length out of range".to_owned()))?;
    if embedding_length == 0 || embedding_length > MAX_EMBEDDING_LENGTH {
        return Err(LlamaError::Gguf(format!(
            "embedding_length {embedding_length} outside 1..={MAX_EMBEDDING_LENGTH}"
        )));
    }

    let head_count = u32::try_from(get_uint(
        values,
        &format!("{architecture}.attention.head_count"),
    )?)
    .map_err(|_| LlamaError::Gguf("attention.head_count out of range".to_owned()))?;
    if head_count == 0 || head_count > MAX_HEAD_COUNT {
        return Err(LlamaError::Gguf(format!(
            "attention.head_count {head_count} outside 1..={MAX_HEAD_COUNT}"
        )));
    }

    let kv_key = format!("{architecture}.attention.head_count_kv");
    let head_count_kv: Vec<u32> = match values.get(&kv_key) {
        None => vec![head_count; layers as usize],
        Some(GgufValue::Uint(value)) => {
            let heads = u32::try_from(*value)
                .map_err(|_| LlamaError::Gguf(format!("{kv_key} out of range")))?;
            if heads == 0 || heads > MAX_HEAD_COUNT {
                return Err(LlamaError::Gguf(format!(
                    "{kv_key} {heads} outside 1..={MAX_HEAD_COUNT}"
                )));
            }
            vec![heads; layers as usize]
        }
        Some(GgufValue::UintArray(list)) => {
            if list.len() != layers as usize {
                return Err(LlamaError::Gguf(format!(
                    "{kv_key} has {} entries for {layers} layers",
                    list.len()
                )));
            }
            if let Some(bad) = list
                .iter()
                .find(|heads| **heads == 0 || **heads > MAX_HEAD_COUNT)
            {
                return Err(LlamaError::Gguf(format!(
                    "{kv_key} entry {bad} outside 1..={MAX_HEAD_COUNT}"
                )));
            }
            list.clone()
        }
        Some(_) => {
            return Err(LlamaError::Gguf(format!(
                "{kv_key} must be an unsigned integer or array"
            )));
        }
    };

    let key_length_opt = optional_u32(values, &format!("{architecture}.attention.key_length"))?;
    let value_length_opt = optional_u32(values, &format!("{architecture}.attention.value_length"))?;
    let rope_dim = optional_u32(values, &format!("{architecture}.rope.dimension_count"))?;
    let default_dim = key_length_opt
        .or(value_length_opt)
        .or(rope_dim)
        .unwrap_or(embedding_length / head_count);
    let key_length = key_length_opt.unwrap_or(default_dim);
    let value_length = value_length_opt.unwrap_or(default_dim);
    if key_length == 0
        || value_length == 0
        || key_length > MAX_HEAD_DIM
        || value_length > MAX_HEAD_DIM
    {
        return Err(LlamaError::Gguf(format!(
            "head dimensions key={key_length} value={value_length} outside 1..={MAX_HEAD_DIM}"
        )));
    }

    let heads_sum: u64 = head_count_kv.iter().map(|heads| u64::from(*heads)).sum();
    let kv_bytes_per_token = heads_sum
        .checked_mul(u64::from(key_length) + u64::from(value_length))
        .and_then(|elements| elements.checked_mul(2)) // f16 KV cache elements
        .ok_or_else(|| LlamaError::Gguf("KV-cache size overflow".to_owned()))?;
    let kv_kb_per_token = kv_bytes_per_token.div_ceil(1024).max(1);

    let name = match values.get("general.name") {
        Some(GgufValue::String(value)) => Some(value.clone()),
        _ => None,
    };

    Ok(GgufInfo {
        version,
        tensor_count,
        metadata_count,
        architecture,
        name,
        layers,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        kv_kb_per_token,
    })
}

fn hash_reader<R: Read>(mut reader: R) -> Result<Digest, LlamaError> {
    let mut hasher = Hasher::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|err| LlamaError::Io(format!("hashing model failed: {err}")))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(*hasher.finalize().as_bytes())
}

fn open_regular_file(path: &Path) -> Result<(File, u64), LlamaError> {
    let file = File::open(path)
        .map_err(|err| LlamaError::Io(format!("cannot open {}: {err}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|err| LlamaError::Io(format!("cannot stat {}: {err}", path.display())))?;
    if !meta.is_file() {
        return Err(LlamaError::Gguf(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let len = meta.len();
    if len == 0 {
        return Err(LlamaError::Gguf("model file is empty".to_owned()));
    }
    if len > MAX_MODEL_BYTES {
        return Err(LlamaError::Gguf(format!(
            "model file is {len} bytes (limit {MAX_MODEL_BYTES})"
        )));
    }
    Ok((file, len))
}

/// Parses GGUF metadata and computes the BLAKE3 digest of the same open file.
///
/// # Errors
///
/// Returns [`LlamaError::Io`] for filesystem failures and [`LlamaError::Gguf`]
/// for malformed or unsupported metadata.
pub fn scan_gguf(path: &Path) -> Result<GgufScan, LlamaError> {
    let (file, len) = open_regular_file(path)?;
    let mut reader = MetaReader::new(BufReader::new(file), len);
    let info = read_metadata(&mut reader)?;
    let mut inner = reader.into_inner();
    inner
        .seek(SeekFrom::Start(0))
        .map_err(|err| LlamaError::Io(format!("seek failed: {err}")))?;
    let digest = hash_reader(BufReader::new(inner))?;
    Ok(GgufScan {
        info,
        digest,
        size_bytes: len,
    })
}

/// Verifies that `path` still matches a pinned size and BLAKE3 digest.
///
/// # Errors
///
/// Returns [`LlamaError::Io`] or [`LlamaError::DigestMismatch`].
pub fn verify_gguf_file(
    path: &Path,
    expected_digest: &Digest,
    expected_size: u64,
) -> Result<(), LlamaError> {
    let (file, len) = open_regular_file(path)?;
    if len != expected_size {
        return Err(LlamaError::DigestMismatch(format!(
            "size is {len} bytes, manifest pins {expected_size}"
        )));
    }
    let digest = hash_reader(BufReader::new(file))?;
    if &digest != expected_digest {
        return Err(LlamaError::DigestMismatch(
            "BLAKE3 digest does not match the model manifest".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_kv(buf: &mut Vec<u8>, key: &str, value_type: u32, value: &[u8]) {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&value_type.to_le_bytes());
        buf.extend_from_slice(value);
    }

    fn u32_val(value: u32) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn u64_val(value: u64) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    fn str_val(value: &str) -> Vec<u8> {
        let mut out = (value.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(value.as_bytes());
        out
    }

    fn array_u32(elem_type: u32, values: &[u32]) -> Vec<u8> {
        let mut out = elem_type.to_le_bytes().to_vec();
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn base_gguf(entries: &[(&str, u32, Vec<u8>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, value_type, value) in entries {
            push_kv(&mut buf, key, *value_type, value);
        }
        buf
    }

    fn valid_entries() -> Vec<(&'static str, u32, Vec<u8>)> {
        vec![
            ("general.architecture", 8, str_val("llama")),
            ("general.name", 8, str_val("Tiny Test Model")),
            ("llama.block_count", 4, u32_val(5)),
            ("llama.embedding_length", 4, u32_val(128)),
            ("llama.attention.head_count", 4, u32_val(8)),
            ("llama.attention.head_count_kv", 4, u32_val(2)),
            ("llama.rope.dimension_count", 4, u32_val(32)),
            ("tokenizer.ggml.tokens", 9, {
                // Irrelevant array of strings: must be skipped safely.
                let mut out = 8u32.to_le_bytes().to_vec();
                out.extend_from_slice(&3u64.to_le_bytes());
                for token in ["a", "bb", "ccc"] {
                    out.extend_from_slice(&(token.len() as u64).to_le_bytes());
                    out.extend_from_slice(token.as_bytes());
                }
                out
            }),
        ]
    }

    fn write_temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tensornet-gguf-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(name);
        let mut file = File::create(&path).expect("create");
        file.write_all(bytes).expect("write");
        path
    }

    #[test]
    fn parses_valid_metadata_and_computes_kv_size() {
        let path = write_temp("valid.gguf", &base_gguf(&valid_entries()));
        let scan = scan_gguf(&path).expect("scan");
        let info = &scan.info;
        assert_eq!(info.version, 3);
        assert_eq!(info.architecture, "llama");
        assert_eq!(info.name.as_deref(), Some("Tiny Test Model"));
        assert_eq!(info.layers, 5);
        assert_eq!(info.embedding_length, 128);
        assert_eq!(info.head_count, 8);
        assert_eq!(info.head_count_kv, vec![2, 2, 2, 2, 2]);
        assert_eq!(info.key_length, 32);
        assert_eq!(info.value_length, 32);
        // 5 layers * 2 kv heads * (32 + 32) elements * 2 bytes = 1280 B -> 2 KiB
        assert_eq!(info.kv_kb_per_token, 2);
        assert_eq!(
            scan.size_bytes,
            std::fs::metadata(&path).expect("meta").len()
        );
        assert_eq!(
            scan.digest,
            *blake3::hash(&base_gguf(&valid_entries())).as_bytes()
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn supports_per_layer_kv_head_arrays() {
        let mut entries = valid_entries();
        entries.retain(|(key, _, _)| *key != "llama.attention.head_count_kv");
        entries.push((
            "llama.attention.head_count_kv",
            9,
            array_u32(4, &[2, 2, 1, 1, 3]),
        ));
        let path = write_temp("array.gguf", &base_gguf(&entries));
        let scan = scan_gguf(&path).expect("scan");
        assert_eq!(scan.info.head_count_kv, vec![2, 2, 1, 1, 3]);
        // sum heads = 9 -> 9 * 64 elements * 2 bytes = 1152 B -> 2 KiB
        assert_eq!(scan.info.kv_kb_per_token, 2);
        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn rejects_malformed_and_hostile_files() {
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("empty", Vec::new()),
            ("bad magic", b"NOPE".to_vec()),
            ("bad version", {
                let mut bytes = base_gguf(&valid_entries());
                bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
                bytes
            }),
            ("truncated", base_gguf(&valid_entries())[..40].to_vec()),
            ("huge count", {
                let mut bytes = Vec::new();
                bytes.extend_from_slice(b"GGUF");
                bytes.extend_from_slice(&3u32.to_le_bytes());
                bytes.extend_from_slice(&0u64.to_le_bytes());
                bytes.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
                bytes
            }),
            ("missing architecture", base_gguf(&[])),
            (
                "huge string",
                base_gguf(&[("general.architecture", 8, u64_val(MAX_STRING_BYTES + 1))]),
            ),
        ];
        for (name, bytes) in cases {
            let path = write_temp(&format!("{name}.gguf"), &bytes);
            assert!(scan_gguf(&path).is_err(), "{name} must be rejected");
            let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
        }
    }

    #[test]
    fn verify_detects_changed_bytes_and_size() {
        let bytes = base_gguf(&valid_entries());
        let path = write_temp("verify.gguf", &bytes);
        let scan = scan_gguf(&path).expect("scan");
        verify_gguf_file(&path, &scan.digest, scan.size_bytes).expect("unchanged");
        assert!(matches!(
            verify_gguf_file(&path, &scan.digest, scan.size_bytes + 1),
            Err(LlamaError::DigestMismatch(_))
        ));

        let mut mutated = bytes.clone();
        let last = mutated.len() - 1;
        mutated[last] ^= 0xff;
        let mutated_path = write_temp("mutated.gguf", &mutated);
        assert!(matches!(
            verify_gguf_file(&mutated_path, &scan.digest, scan.size_bytes),
            Err(LlamaError::DigestMismatch(_))
        ));
        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
        let _ = std::fs::remove_dir_all(mutated_path.parent().expect("parent"));
    }
}
