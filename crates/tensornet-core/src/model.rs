use serde::{Deserialize, Serialize};

use crate::ids::Digest;

/// Hardware class of a node. The scheduler treats all classes uniformly by
/// usable memory; the kind is metadata for placement policy and display.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKind {
    Gpu,
    AppleSilicon,
    Cpu,
    Phone,
}

/// Capacity a node advertises for serving models.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceProfile {
    /// Total memory available to the inference process (VRAM or unified RAM), in MiB.
    pub memory_mb: u64,
    /// Memory the operator reserves for the OS and other work, in MiB.
    pub reserve_mb: u64,
    pub kind: DeviceKind,
}

impl DeviceProfile {
    /// Memory this node may allocate to TensorNet work, in MiB.
    #[must_use]
    pub fn usable_memory_mb(&self) -> u64 {
        self.memory_mb.saturating_sub(self.reserve_mb)
    }
}

/// Static description of a model offered by an engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub id: String,
    /// Digest of the model artifact (32-byte BLAKE3): the GGUF file bytes for
    /// the llama.cpp engine, or a synthetic domain digest for the mock engine.
    pub digest: Digest,
    /// Number of transformer layers; used for layer-token accounting.
    pub layers: u32,
    /// Weight memory footprint, in MiB.
    pub weights_mb: u64,
    /// KV-cache growth per context token for the whole model, in KiB.
    pub kv_kb_per_token: u64,
}

impl ModelProfile {
    /// Memory required to serve `context_tokens` of context, in MiB.
    #[must_use]
    pub fn required_memory_mb(&self, context_tokens: u32) -> u64 {
        let kv_kb = self
            .kv_kb_per_token
            .saturating_mul(u64::from(context_tokens));
        let kv_mb = kv_kb.div_ceil(1024);
        self.weights_mb.saturating_add(kv_mb)
    }
}
