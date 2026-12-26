//! Deterministic live canary probe API.
//!
//! A canary sends a fixed prompt through the configured coordinator placement
//! and always forces replay audit verification, regardless of the audit
//! lottery rate. It is a local live compute probe, not an external auditor
//! pool or public randomness beacon.

use tensornet_core::{ChatMessage, Digest};

use crate::{AuditError, AuditReplayStatus, ChatOutcome, ChatRequest, Coordinator, NodeError};

/// Fixed prompt used by [`Coordinator::canary_probe`] (11 reference tokens).
pub const CANARY_PROMPT: &str =
    "tensornet canary audit probe honest peer woven shard verified layer receipt";
/// Fixed completion length used by [`Coordinator::canary_probe`].
pub const CANARY_MAX_TOKENS: u32 = 8;
/// Fixed context token reservation used by [`Coordinator::canary_probe`].
pub const CANARY_CONTEXT_TOKENS: u32 = 64;

/// Successful canary probe report.
#[derive(Clone, Debug)]
pub struct CanaryReport {
    /// Requested model id.
    pub model: String,
    /// Canonical digest id of the verified audit record.
    pub audit_id: Digest,
    /// Verified completion outcome (including the audit record/replay status).
    pub outcome: ChatOutcome,
}

impl Coordinator {
    /// Runs a deterministic canary completion and forces replay verification
    /// regardless of the configured audit rate.
    ///
    /// On success the completion is verified, settled normally, and returned
    /// with `audit_replay = Verified` and an audit record. When the coordinator
    /// has a durable audit store configured, the forced audit record is
    /// appended before replay verification like any other audit. Unsupported
    /// replay profiles return [`NodeError::Audit`] (`Unsupported`); attributable
    /// mismatches return [`NodeError::Audit`] (`Mismatch`) after scoped
    /// slashing; neither settles. An audit store failure returns
    /// [`NodeError::AuditStore`] without replay, slashing, or settlement.
    ///
    /// # Errors
    ///
    /// Returns coordinator preflight/transport/ledger errors,
    /// [`NodeError::AuditStore`] on audit store lock/append failure, or
    /// [`NodeError::Audit`] when forced replay is unsupported or fails.
    pub async fn canary_probe(&self, model: &str) -> Result<CanaryReport, NodeError> {
        let request = ChatRequest {
            model: model.to_owned(),
            messages: vec![ChatMessage::new("user", CANARY_PROMPT)],
            context_tokens: CANARY_CONTEXT_TOKENS,
            max_tokens: CANARY_MAX_TOKENS,
        };
        let prepared = self.prepare_chat(request).await?;
        let outcome = self.chat_prepared_impl(&prepared, true).await?;
        if outcome.audit_replay != AuditReplayStatus::Verified {
            return Err(NodeError::Audit(AuditError::ReplayMismatch(
                "canary audit record missing or not replay-verified".to_owned(),
            )));
        }
        let record = outcome.audit_record.as_ref().ok_or_else(|| {
            NodeError::Audit(AuditError::ReplayMismatch(
                "canary audit record missing or not replay-verified".to_owned(),
            ))
        })?;
        let audit_id = record.audit_id()?;
        Ok(CanaryReport {
            model: model.to_owned(),
            audit_id,
            outcome,
        })
    }
}
