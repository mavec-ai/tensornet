//! Versioned audit records and universal envelope validation.

use serde::{Deserialize, Serialize};
use tensornet_core::{
    ChatMessage, Digest, ModelProfile, NodeId, RequestId, codec, validate_messages,
    validate_model_id,
};
use tensornet_crypto::{SignedReceipt, digest_domain};
use tensornet_trust::AuditSeed;

use crate::replay::AuditError;

/// Schema version of an audit record.
pub const AUDIT_RECORD_SCHEMA_V1: u16 = 1;
/// Domain separator for canonical audit record ids.
pub const AUDIT_RECORD_DOMAIN: &[u8] = b"tensornet.audit-record.v1";
/// Maximum number of stages in one audit record.
pub const MAX_AUDIT_STAGES: usize = 64;
/// Maximum output text bytes (matches wire v2 `MAX_OUTPUT_BYTES`).
pub const MAX_AUDIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum ring trace operations (2 * reference max tokens).
pub const MAX_AUDIT_TRACE_OPS: usize = 8192;
/// Maximum token ids in one ring forward batch (1 + M5-A `MAX_SPECULATION_TOKENS`).
pub const MAX_AUDIT_RING_BATCH_TOKENS: usize = 17;
/// Maximum ring rollback tokens (M5-A `MAX_SPECULATION_TOKENS`).
pub const MAX_AUDIT_ROLLBACK_TOKENS: u32 = 16;
/// Maximum total forwarded rows across a ring trace (4096 * 17).
pub const MAX_AUDIT_TRACE_FORWARD_ROWS: usize = 69_632;

/// Compute-replay status recorded on a completed chat outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditReplayStatus {
    /// The completion was not audit-selected and replay was not forced.
    NotSelected,
    /// Replay verification ran and passed for a selected or forced completion.
    Verified,
    /// The completion was selected but no replay verifier supports its engine/model.
    Unavailable,
}

impl AuditReplayStatus {
    /// Lowercase status string used by gateway/CLI metadata.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotSelected => "not_selected",
            Self::Verified => "verified",
            Self::Unavailable => "unavailable",
        }
    }
}

/// One stage's verified receipt inside an audit record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditStage {
    /// Node selected for this stage.
    pub node: NodeId,
    /// Inclusive lower layer.
    pub layer_lo: u32,
    /// Exclusive upper layer.
    pub layer_hi: u32,
    /// Stage credits charged.
    pub cost: u64,
    /// Signed receipt returned by the stage worker.
    pub receipt: SignedReceipt,
}

/// One operation in the coordinator's ring execution trace.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RingTraceOp {
    /// Token batch forwarded to every stage (`[pending]` + optional drafts).
    Tokens(Vec<u32>),
    /// KV rollback applied to every stage after rejected drafts.
    Rollback {
        /// Number of most recent KV entries discarded.
        tokens: u32,
    },
}

/// Deterministic ring execution trace needed to replay stage transcripts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingTrace {
    /// Forward/rollback operations after the implicit prompt prefill.
    pub ops: Vec<RingTraceOp>,
    /// Token ids emitted by the coordinator (including the first prompt token).
    pub tokens: Vec<u32>,
}

/// Placement trace kind of an audit record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditTrace {
    /// Whole-model placement.
    Whole,
    /// Layer-sharded ring placement with its execution trace.
    Ring(RingTrace),
}

/// Coordinator-produced audit evidence for one completion.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditRecord {
    /// Schema version (`AUDIT_RECORD_SCHEMA_V1`).
    pub schema: u16,
    /// Request id bound by every receipt.
    pub request_id: RequestId,
    /// Verified model profile selected from node manifests.
    pub model: ModelProfile,
    /// Request chat messages.
    pub messages: Vec<ChatMessage>,
    /// Context-token reservation sent with the completion.
    pub context_tokens: u32,
    /// Requested maximum completion tokens.
    pub max_tokens: u32,
    /// Final output text.
    pub output: String,
    /// Prompt token count reported by the worker.
    pub prompt_tokens: u32,
    /// Completion token count.
    pub completion_tokens: u32,
    /// Total credits charged (sum of stage costs).
    pub cost: u64,
    /// Per-stage receipts and costs in layer order.
    pub stages: Vec<AuditStage>,
    /// Whole or ring execution trace.
    pub trace: AuditTrace,
    /// Audit seed (demo or signed beacon proof).
    pub seed: AuditSeed,
}

impl AuditRecord {
    /// Last stage node, or `None` when the record has no stages.
    #[must_use]
    pub fn node(&self) -> Option<NodeId> {
        self.stages.last().map(|stage| stage.node)
    }

    /// Validates universal record invariants.
    ///
    /// Replay-profile bounds (engine token caps and the reference sequence
    /// limit) are applied later by the verifier after canonical profile
    /// identification, so legitimate unsupported completions with large
    /// `max_tokens`/layer counts still validate as envelopes.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::InvalidRecord`] for malformed envelopes, stages,
    /// costs, seeds or ring trace bounds.
    pub fn validate(&self) -> Result<(), AuditError> {
        if self.schema != AUDIT_RECORD_SCHEMA_V1 {
            return Err(AuditError::InvalidRecord(format!(
                "unsupported audit record schema {}",
                self.schema
            )));
        }
        self.request_id
            .validate()
            .map_err(|err| AuditError::InvalidRecord(err.to_string()))?;
        validate_model_id(&self.model.id)
            .map_err(|err| AuditError::InvalidRecord(err.to_string()))?;
        if self.model.layers == 0 {
            return Err(AuditError::InvalidRecord(
                "model layers must be at least 1".to_owned(),
            ));
        }
        validate_messages(&self.messages)
            .map_err(|err| AuditError::InvalidRecord(err.to_string()))?;
        if self.context_tokens == 0 {
            return Err(AuditError::InvalidRecord(
                "context_tokens must be at least 1".to_owned(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(AuditError::InvalidRecord(
                "max_tokens must be at least 1".to_owned(),
            ));
        }
        if self.output.len() > MAX_AUDIT_OUTPUT_BYTES {
            return Err(AuditError::InvalidRecord(format!(
                "output exceeds {MAX_AUDIT_OUTPUT_BYTES} bytes"
            )));
        }
        if self.completion_tokens > self.max_tokens {
            return Err(AuditError::InvalidRecord(format!(
                "completion_tokens {} exceeds max_tokens {}",
                self.completion_tokens, self.max_tokens
            )));
        }
        if self.stages.is_empty() || self.stages.len() > MAX_AUDIT_STAGES {
            return Err(AuditError::InvalidRecord(format!(
                "stages must contain 1..={MAX_AUDIT_STAGES} entries, got {}",
                self.stages.len()
            )));
        }

        let mut next_lo = 0u32;
        let mut total_cost = 0u64;
        for (index, stage) in self.stages.iter().enumerate() {
            if stage.layer_lo != next_lo || stage.layer_hi <= stage.layer_lo {
                return Err(AuditError::InvalidRecord(format!(
                    "stage {index} layer range {}..{} is not a contiguous non-empty range starting at {next_lo}",
                    stage.layer_lo, stage.layer_hi
                )));
            }
            next_lo = stage.layer_hi;
            let layers = u64::from(stage.layer_hi - stage.layer_lo);
            let expected_cost = u64::from(self.completion_tokens)
                .checked_mul(layers)
                .ok_or_else(|| AuditError::InvalidRecord("stage cost overflow".to_owned()))?;
            if stage.cost != expected_cost {
                return Err(AuditError::InvalidRecord(format!(
                    "stage {index} cost {} does not match expected {expected_cost}",
                    stage.cost
                )));
            }
            total_cost = total_cost
                .checked_add(stage.cost)
                .ok_or_else(|| AuditError::InvalidRecord("total cost overflow".to_owned()))?;
        }
        if next_lo != self.model.layers {
            return Err(AuditError::InvalidRecord(format!(
                "stage coverage ends at {next_lo}, model has {} layers",
                self.model.layers
            )));
        }
        if total_cost != self.cost {
            return Err(AuditError::InvalidRecord(format!(
                "record cost {} does not match stage total {total_cost}",
                self.cost
            )));
        }

        self.seed
            .validate()
            .map_err(|err| AuditError::InvalidRecord(format!("invalid seed: {err}")))?;

        match &self.trace {
            AuditTrace::Whole => {
                if self.stages.len() != 1 {
                    return Err(AuditError::InvalidRecord(
                        "whole trace requires exactly one stage".to_owned(),
                    ));
                }
            }
            AuditTrace::Ring(trace) => {
                let completion = usize::try_from(self.completion_tokens).map_err(|_| {
                    AuditError::InvalidRecord("completion_tokens does not fit usize".to_owned())
                })?;
                if trace.tokens.len() != completion {
                    return Err(AuditError::InvalidRecord(format!(
                        "ring trace token count {} does not match completion_tokens {completion}",
                        trace.tokens.len()
                    )));
                }
                let ops_len = u64::try_from(trace.ops.len()).unwrap_or(u64::MAX);
                if trace.ops.len() > MAX_AUDIT_TRACE_OPS
                    || ops_len > u64::from(self.max_tokens).saturating_mul(2)
                {
                    return Err(AuditError::InvalidRecord(format!(
                        "ring trace ops {} exceed bounds",
                        trace.ops.len()
                    )));
                }
                let max_rows =
                    u64::from(self.max_tokens).saturating_mul(MAX_AUDIT_RING_BATCH_TOKENS as u64);
                let mut forward_rows = 0u64;
                for (index, op) in trace.ops.iter().enumerate() {
                    match op {
                        RingTraceOp::Tokens(ids) => {
                            if ids.is_empty() || ids.len() > MAX_AUDIT_RING_BATCH_TOKENS {
                                return Err(AuditError::InvalidRecord(format!(
                                    "ring trace op {index} token batch size {} is outside 1..={MAX_AUDIT_RING_BATCH_TOKENS}",
                                    ids.len()
                                )));
                            }
                            forward_rows = forward_rows
                                .saturating_add(u64::try_from(ids.len()).unwrap_or(u64::MAX));
                            if forward_rows > MAX_AUDIT_TRACE_FORWARD_ROWS as u64
                                || forward_rows > max_rows
                            {
                                return Err(AuditError::InvalidRecord(format!(
                                    "ring trace forwarded rows {forward_rows} exceed bounds"
                                )));
                            }
                        }
                        RingTraceOp::Rollback { tokens } => {
                            if *tokens == 0 || *tokens > MAX_AUDIT_ROLLBACK_TOKENS {
                                return Err(AuditError::InvalidRecord(format!(
                                    "ring trace op {index} rollback tokens {tokens} is outside 1..={MAX_AUDIT_ROLLBACK_TOKENS}"
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Canonical BLAKE3 digest identifying this audit record.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError::Encode`] if canonical encoding fails.
    pub fn audit_id(&self) -> Result<Digest, AuditError> {
        let encoded = codec::encode(self).map_err(|err| AuditError::Encode(err.to_string()))?;
        Ok(digest_domain(AUDIT_RECORD_DOMAIN, &encoded))
    }
}
