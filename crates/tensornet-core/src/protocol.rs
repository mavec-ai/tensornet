use serde::{Deserialize, Serialize};

use crate::ids::RequestId;

/// Request from a coordinator to an engine / worker.
///
/// `context_tokens` is the coordinator's estimate of the KV-cache footprint
/// needed for `prompt`; the scheduler uses it to decide whether a node fits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub request_id: RequestId,
    pub model: String,
    pub prompt: String,
    pub max_tokens: u32,
    pub context_tokens: u32,
}
