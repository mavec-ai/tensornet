use serde::{Deserialize, Serialize};

use crate::ids::{Digest, RequestId};

/// Current receipt schema version.
pub const RECEIPT_SCHEMA_V1: u16 = 1;

/// Body of a signed receipt for one chunk of work by one stage.
///
/// The body is serialized with `postcard` and signed with Ed25519 by the
/// stage that produced it. `input_digest`/`output_digest` are promises about
/// activations or, in the whole-model mock, the prompt/output text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReceiptBody {
    pub schema: u16,
    pub request_id: RequestId,
    pub chunk: u32,
    pub layer_lo: u32,
    pub layer_hi: u32,
    pub model_digest: Digest,
    pub engine_digest: Digest,
    pub input_digest: Digest,
    pub output_digest: Digest,
    pub accepted_tokens: u32,
    pub nonce: [u8; 16],
    pub issued_unix_ms: u64,
}
