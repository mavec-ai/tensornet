//! Deterministic replay verification for audit records.

use async_trait::async_trait;
use tensornet_core::{ActivationTensor, Digest, GenerateRequest, NodeId, ShardForwardInput};
use tensornet_crypto::{ShardTranscript, digest, messages_digest};
use tensornet_engine::shard::{
    REFERENCE_HIDDEN, REFERENCE_MAX_SEQUENCE, REFERENCE_MAX_TOKENS, REFERENCE_VOCAB,
    ReferenceShardEngine, ShardEngine, ShardForwardRequest, ShardOpenConfig, ShardRollbackRequest,
    reference_argmax, reference_detokenize, reference_greedy_tokens, reference_model,
    reference_tokenize,
};
use tensornet_engine::{Engine, MOCK_MAX_TOKENS, MockEngine, mock_model};
use tensornet_trust::{TrustError, verify_chain};

use crate::record::{AuditRecord, AuditTrace, RingTrace, RingTraceOp};

/// Errors from audit record validation and replay verification.
#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    /// No deterministic replay profile exists for the model id.
    #[error("unsupported audit replay for model {model}")]
    Unsupported {
        /// Model id.
        model: String,
    },
    /// Universal record envelope violation.
    #[error("invalid audit record: {0}")]
    InvalidRecord(String),
    /// Receipt-chain/signature or seed proof trust failure.
    #[error("trust error: {0}")]
    Trust(#[from] TrustError),
    /// Attributed compute mismatch at one stage/node.
    #[error("audit replay mismatch at stage {stage} ({node}): {reason}")]
    Mismatch {
        /// Stage index.
        stage: usize,
        /// Node attributed for local slashing.
        node: NodeId,
        /// Static mismatch reason.
        reason: &'static str,
    },
    /// Unattributed replay mismatch (no slashing).
    #[error("audit replay mismatch: {0}")]
    ReplayMismatch(String),
    /// Canonical audit record id encoding failure.
    #[error("audit record encoding failed: {0}")]
    Encode(String),
}

impl AuditError {
    /// Returns the attributed stage/node for a slashing-eligible mismatch.
    #[must_use]
    pub fn culprit(&self) -> Option<(usize, NodeId)> {
        match self {
            Self::Mismatch { stage, node, .. } => Some((*stage, *node)),
            _ => None,
        }
    }

    /// Returns true when no replay profile supports the record's model.
    #[must_use]
    pub fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported { .. })
    }
}

fn mismatch(stage: usize, node: NodeId, reason: &'static str) -> AuditError {
    AuditError::Mismatch {
        stage,
        node,
        reason,
    }
}

/// Replay family that verified a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayKind {
    /// Whole-model deterministic mock completion.
    WholeMock,
    /// Whole-model deterministic reference completion.
    WholeReference,
    /// Layer-sharded reference ring completion.
    RingReference,
}

/// Summary of successful deterministic replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Replay family.
    pub kind: ReplayKind,
    /// Replayed prompt token count.
    pub prompt_tokens: u32,
    /// Replayed completion token count.
    pub completion_tokens: u32,
    /// Number of replayed stages.
    pub stages: usize,
}

/// Async compute-replay verifier.
#[async_trait]
pub trait ReplayVerifier: Send + Sync {
    /// Verifies `record` against deterministic execution.
    ///
    /// # Errors
    ///
    /// Returns [`AuditError`] for invalid envelopes, trust failures,
    /// unsupported models, or attributable/unattributed mismatches.
    async fn verify(&self, record: &AuditRecord) -> Result<ReplayReport, AuditError>;
}

/// Built-in deterministic replay verifier for mock and reference profiles.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeterministicReplay;

#[derive(Clone, Copy)]
enum Family {
    Mock,
    Reference,
}

#[async_trait]
impl ReplayVerifier for DeterministicReplay {
    async fn verify(&self, record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        record.validate()?;
        let receipts: Vec<_> = record
            .stages
            .iter()
            .map(|stage| stage.receipt.clone())
            .collect();
        verify_chain(&record.request_id, &receipts, Some(record.model.layers))?;
        for (index, stage) in record.stages.iter().enumerate() {
            if stage.node != stage.receipt.signer {
                return Err(AuditError::InvalidRecord(
                    "stage node does not match receipt signer".to_owned(),
                ));
            }
            if stage.receipt.body.layer_lo != stage.layer_lo
                || stage.receipt.body.layer_hi != stage.layer_hi
            {
                return Err(AuditError::InvalidRecord(
                    "receipt layer range does not match stage".to_owned(),
                ));
            }
            let expected_chunk = u32::try_from(index).map_err(|_| {
                AuditError::InvalidRecord("stage index does not fit u32".to_owned())
            })?;
            if stage.receipt.body.chunk != expected_chunk {
                return Err(AuditError::InvalidRecord(
                    "receipt chunk does not match stage index".to_owned(),
                ));
            }
        }

        let first_node = record.stages[0].receipt.signer;
        let mock = mock_model();
        let reference = reference_model();
        let family = if record.model.id == mock.id {
            if record.model != mock {
                return Err(mismatch(
                    0,
                    first_node,
                    "model profile does not match canonical mock profile",
                ));
            }
            Family::Mock
        } else if record.model.id == reference.id {
            if record.model != reference {
                return Err(mismatch(
                    0,
                    first_node,
                    "model profile does not match canonical reference profile",
                ));
            }
            Family::Reference
        } else {
            return Err(AuditError::Unsupported {
                model: record.model.id.clone(),
            });
        };
        let is_whole = matches!(&record.trace, AuditTrace::Whole);
        if matches!(family, Family::Mock) && !is_whole {
            return Err(AuditError::InvalidRecord(
                "mock model requires a whole audit trace".to_owned(),
            ));
        }
        let mock_engine_digest = Engine::engine_digest(&MockEngine::new());
        let reference_engine_digest = Engine::engine_digest(&ReferenceShardEngine::new());

        let mut reference_prompt_len: Option<usize> = None;
        match family {
            Family::Mock => {
                if record.max_tokens > MOCK_MAX_TOKENS {
                    return Err(mismatch(
                        0,
                        first_node,
                        "request exceeds deterministic mock engine bounds",
                    ));
                }
            }
            Family::Reference => {
                let prompt = reference_tokenize(&record.messages).map_err(|_| {
                    mismatch(0, first_node, "prompt is outside reference replay bounds")
                })?;
                let prompt_len = prompt.len();
                let total = u64::try_from(prompt_len)
                    .unwrap_or(u64::MAX)
                    .saturating_add(u64::from(record.max_tokens));
                if record.max_tokens > REFERENCE_MAX_TOKENS
                    || total > u64::from(REFERENCE_MAX_SEQUENCE)
                {
                    return Err(mismatch(
                        0,
                        first_node,
                        "request exceeds reference replay sequence bounds",
                    ));
                }
                reference_prompt_len = Some(prompt_len);
            }
        }

        if let AuditTrace::Ring(trace) = &record.trace {
            for op in &trace.ops {
                if let RingTraceOp::Tokens(ids) = op
                    && ids.iter().any(|&token| token >= REFERENCE_VOCAB)
                {
                    return Err(AuditError::ReplayMismatch(
                        "ring trace contains an invalid reference token".to_owned(),
                    ));
                }
            }
        }

        if is_whole {
            let is_mock = matches!(family, Family::Mock);
            verify_whole(record, is_mock, mock_engine_digest, reference_engine_digest).await
        } else {
            let prompt_len = reference_prompt_len.ok_or_else(|| {
                AuditError::ReplayMismatch("missing reference prompt length".to_owned())
            })?;
            let AuditTrace::Ring(trace) = &record.trace else {
                return Err(AuditError::InvalidRecord(
                    "ring trace is required".to_owned(),
                ));
            };
            verify_ring(record, trace, prompt_len, reference_engine_digest).await
        }
    }
}

async fn verify_whole(
    record: &AuditRecord,
    is_mock: bool,
    mock_engine_digest: Digest,
    reference_engine_digest: Digest,
) -> Result<ReplayReport, AuditError> {
    let stage = &record.stages[0];
    let receipt = &stage.receipt;
    let node = receipt.signer;
    let expected_engine = if is_mock {
        mock_engine_digest
    } else {
        reference_engine_digest
    };
    if receipt.body.model_digest != record.model.digest {
        return Err(mismatch(0, node, "model digest does not match"));
    }
    if receipt.body.engine_digest != expected_engine {
        return Err(mismatch(0, node, "engine digest does not match"));
    }
    if receipt.body.accepted_tokens != record.completion_tokens {
        return Err(mismatch(0, node, "accepted token count does not match"));
    }
    if receipt.body.layer_lo != 0 || receipt.body.layer_hi != record.model.layers {
        return Err(mismatch(0, node, "layer range does not match"));
    }
    let expected_input = messages_digest(&record.messages)
        .map_err(|err| AuditError::ReplayMismatch(format!("message digest failed: {err}")))?;
    if receipt.body.input_digest != expected_input {
        return Err(mismatch(0, node, "input digest does not match messages"));
    }
    if receipt.body.output_digest != digest(record.output.as_bytes()) {
        return Err(mismatch(0, node, "output digest does not match output"));
    }
    let request = GenerateRequest {
        request_id: record.request_id.clone(),
        model: record.model.id.clone(),
        messages: record.messages.clone(),
        max_tokens: record.max_tokens,
        context_tokens: record.context_tokens,
    };
    let generation = if is_mock {
        MockEngine::new().generate(&request).await
    } else {
        ReferenceShardEngine::new().generate(&request).await
    }
    .map_err(|err| AuditError::ReplayMismatch(format!("replay engine failed: {err}")))?;
    if record.prompt_tokens != generation.prompt_tokens {
        return Err(mismatch(
            0,
            node,
            "prompt token count does not match replay",
        ));
    }
    if record.completion_tokens != generation.completion_tokens {
        return Err(mismatch(
            0,
            node,
            "completion token count does not match replay",
        ));
    }
    if record.output != generation.text {
        return Err(mismatch(0, node, "output does not match replay"));
    }
    Ok(ReplayReport {
        kind: if is_mock {
            ReplayKind::WholeMock
        } else {
            ReplayKind::WholeReference
        },
        prompt_tokens: generation.prompt_tokens,
        completion_tokens: generation.completion_tokens,
        stages: 1,
    })
}

enum Batch<'a> {
    Prompt,
    Tokens(&'a [u32]),
}

struct RingReplay<'a> {
    engine: ReferenceShardEngine,
    record: &'a AuditRecord,
    input_transcripts: Vec<ShardTranscript>,
    output_transcripts: Vec<ShardTranscript>,
    prompt_len: u32,
}

impl<'a> RingReplay<'a> {
    async fn forward_batch(&mut self, batch: Batch<'_>) -> Result<Vec<f32>, AuditError> {
        let stage_count = self.record.stages.len();
        let last = stage_count - 1;
        let expected_rows = match &batch {
            Batch::Prompt => self.prompt_len as usize,
            Batch::Tokens(ids) => ids.len(),
        };
        let mut incoming_hidden: Option<ActivationTensor> = None;
        let mut final_logits = Vec::new();
        for index in 0..stage_count {
            let input = if index == 0 {
                match &batch {
                    Batch::Prompt => ShardForwardInput::Prompt {
                        messages: self.record.messages.clone(),
                    },
                    Batch::Tokens(ids) => ShardForwardInput::Tokens { ids: ids.to_vec() },
                }
            } else {
                let hidden = incoming_hidden.clone().ok_or_else(|| {
                    AuditError::ReplayMismatch("replay missing hidden input".to_owned())
                })?;
                ShardForwardInput::Hidden(hidden)
            };
            let chunk = u32::try_from(index).map_err(|_| {
                AuditError::ReplayMismatch("replay stage index overflow".to_owned())
            })?;
            let mut output = self
                .engine
                .forward_shard(ShardForwardRequest {
                    request_id: self.record.request_id.clone(),
                    chunk,
                    input,
                })
                .await
                .map_err(|err| {
                    AuditError::ReplayMismatch(format!("replay forward failed: {err}"))
                })?;
            output.validate_wire().map_err(|err| {
                AuditError::ReplayMismatch(format!("replay engine returned invalid output: {err}"))
            })?;
            let is_final = index == last;
            let rows = if is_final {
                if output.hidden.is_some() {
                    return Err(AuditError::ReplayMismatch(
                        "replay engine returned invalid output: unexpected hidden".to_owned(),
                    ));
                }
                let logits = output.logits.as_ref().ok_or_else(|| {
                    AuditError::ReplayMismatch(
                        "replay engine returned invalid output: missing logits".to_owned(),
                    )
                })?;
                if logits.cols() != REFERENCE_VOCAB {
                    return Err(AuditError::ReplayMismatch(format!(
                        "replay engine returned invalid output: logits cols {} != {REFERENCE_VOCAB}",
                        logits.cols()
                    )));
                }
                logits.rows()
            } else {
                if output.logits.is_some() {
                    return Err(AuditError::ReplayMismatch(
                        "replay engine returned invalid output: unexpected logits".to_owned(),
                    ));
                }
                let hidden = output.hidden.as_ref().ok_or_else(|| {
                    AuditError::ReplayMismatch(
                        "replay engine returned invalid output: missing hidden".to_owned(),
                    )
                })?;
                if hidden.cols() != REFERENCE_HIDDEN {
                    return Err(AuditError::ReplayMismatch(format!(
                        "replay engine returned invalid output: hidden cols {} != {REFERENCE_HIDDEN}",
                        hidden.cols()
                    )));
                }
                hidden.rows()
            };
            if rows == 0 || rows as usize != expected_rows {
                return Err(AuditError::ReplayMismatch(format!(
                    "replay engine returned invalid output: rows {rows} != expected {expected_rows}"
                )));
            }
            if index == 0 {
                match &batch {
                    Batch::Prompt => {
                        if output.prompt_tokens != Some(self.prompt_len) {
                            return Err(AuditError::ReplayMismatch(format!(
                                "replay engine returned invalid output: prompt_tokens {:?} != Some({})",
                                output.prompt_tokens, self.prompt_len
                            )));
                        }
                    }
                    Batch::Tokens(_) => {
                        if output.prompt_tokens.is_some() {
                            return Err(AuditError::ReplayMismatch(
                                "replay engine returned invalid output: unexpected prompt_tokens"
                                    .to_owned(),
                            ));
                        }
                    }
                }
            } else if output.prompt_tokens.is_some() {
                return Err(AuditError::ReplayMismatch(
                    "replay engine returned invalid output: unexpected prompt_tokens".to_owned(),
                ));
            }
            if index > 0 {
                let hidden_in = incoming_hidden.as_ref().ok_or_else(|| {
                    AuditError::ReplayMismatch("replay missing hidden input".to_owned())
                })?;
                self.input_transcripts[index]
                    .update_tensor(hidden_in)
                    .map_err(|err| {
                        AuditError::ReplayMismatch(format!("replay transcript failed: {err}"))
                    })?;
            }
            if is_final {
                let logits = output.logits.take().ok_or_else(|| {
                    AuditError::ReplayMismatch(
                        "replay engine returned invalid output: missing logits".to_owned(),
                    )
                })?;
                final_logits = logits.to_f32().map_err(|err| {
                    AuditError::ReplayMismatch(format!(
                        "replay engine returned invalid output: {err}"
                    ))
                })?;
            } else {
                let hidden_out = output.hidden.take().ok_or_else(|| {
                    AuditError::ReplayMismatch(
                        "replay engine returned invalid output: missing hidden".to_owned(),
                    )
                })?;
                self.output_transcripts[index]
                    .update_tensor(&hidden_out)
                    .map_err(|err| {
                        AuditError::ReplayMismatch(format!("replay transcript failed: {err}"))
                    })?;
                incoming_hidden = Some(hidden_out);
            }
        }
        Ok(final_logits)
    }
}

fn logit_row(logits: &[f32], row: usize) -> Result<&[f32], AuditError> {
    let width = REFERENCE_VOCAB as usize;
    let start = row
        .checked_mul(width)
        .ok_or_else(|| AuditError::ReplayMismatch("replay logits row overflow".to_owned()))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| AuditError::ReplayMismatch("replay logits row overflow".to_owned()))?;
    logits
        .get(start..end)
        .ok_or_else(|| AuditError::ReplayMismatch("replay logits row out of range".to_owned()))
}

fn append_sim_token(
    sim_tokens: &mut Vec<u32>,
    sim_total: &mut u64,
    acceptance_ok: &mut bool,
    token: u32,
    max_tokens: u32,
    max_sim_len: usize,
) {
    *sim_total = sim_total.saturating_add(1);
    if *sim_total > u64::from(max_tokens) {
        *acceptance_ok = false;
    }
    if sim_tokens.len() < max_sim_len {
        sim_tokens.push(token);
    }
}

async fn verify_ring(
    record: &AuditRecord,
    trace: &RingTrace,
    prompt_len: usize,
    reference_engine_digest: Digest,
) -> Result<ReplayReport, AuditError> {
    let stage_count = record.stages.len();
    let last = stage_count - 1;
    let last_node = record.stages[last].node;
    for (index, stage) in record.stages.iter().enumerate() {
        let receipt = &stage.receipt;
        let node = stage.node;
        if receipt.body.model_digest != record.model.digest {
            return Err(mismatch(index, node, "model digest does not match"));
        }
        if receipt.body.engine_digest != reference_engine_digest {
            return Err(mismatch(index, node, "engine digest does not match"));
        }
        if receipt.body.accepted_tokens != record.completion_tokens {
            return Err(mismatch(index, node, "accepted token count does not match"));
        }
    }
    let expected_input = messages_digest(&record.messages)
        .map_err(|err| AuditError::ReplayMismatch(format!("message digest failed: {err}")))?;
    let prompt_len_u32 = u32::try_from(prompt_len)
        .map_err(|_| AuditError::ReplayMismatch("prompt token count overflow".to_owned()))?;

    let engine = ReferenceShardEngine::new();
    for (index, stage) in record.stages.iter().enumerate() {
        let chunk = u32::try_from(index)
            .map_err(|_| AuditError::ReplayMismatch("stage index overflow".to_owned()))?;
        engine
            .open_shard(ShardOpenConfig {
                request_id: record.request_id.clone(),
                chunk,
                model: record.model.clone(),
                layer_lo: stage.layer_lo,
                layer_hi: stage.layer_hi,
                context_tokens: record.context_tokens,
            })
            .await
            .map_err(|err| {
                AuditError::ReplayMismatch(format!("replay engine open failed: {err}"))
            })?;
    }
    let mut replay = RingReplay {
        engine,
        record,
        input_transcripts: (0..stage_count).map(|_| ShardTranscript::new()).collect(),
        output_transcripts: (0..stage_count).map(|_| ShardTranscript::new()).collect(),
        prompt_len: prompt_len_u32,
    };

    let prompt_logits = replay.forward_batch(Batch::Prompt).await?;
    let prompt_values = prompt_len
        .checked_mul(REFERENCE_VOCAB as usize)
        .ok_or_else(|| AuditError::ReplayMismatch("replay prompt shape overflow".to_owned()))?;
    if prompt_logits.len() != prompt_values {
        return Err(AuditError::ReplayMismatch(
            "replay prompt logits shape mismatch".to_owned(),
        ));
    }
    let prompt_last_row = prompt_len
        .checked_sub(1)
        .ok_or_else(|| AuditError::ReplayMismatch("replay prompt is empty".to_owned()))?;
    let token0 = reference_argmax(logit_row(&prompt_logits, prompt_last_row)?).map_err(|err| {
        AuditError::ReplayMismatch(format!("reference replay argmax failed: {err}"))
    })?;
    let mut acceptance_ok = true;
    let mut expected_rollback: Option<u32> = None;
    let mut sim_pending = token0;
    let mut sim_total = 0u64;
    let mut sim_tokens = Vec::new();
    let max_sim_len = usize::try_from(record.max_tokens)
        .unwrap_or(usize::MAX)
        .saturating_add(1);
    append_sim_token(
        &mut sim_tokens,
        &mut sim_total,
        &mut acceptance_ok,
        token0,
        record.max_tokens,
        max_sim_len,
    );

    for op in &trace.ops {
        match op {
            RingTraceOp::Tokens(ids) => {
                if expected_rollback.is_some() {
                    acceptance_ok = false;
                }
                if ids.first().copied() != Some(sim_pending) {
                    acceptance_ok = false;
                }
                let logits = replay.forward_batch(Batch::Tokens(ids)).await?;
                let expected_values =
                    ids.len()
                        .checked_mul(REFERENCE_VOCAB as usize)
                        .ok_or_else(|| {
                            AuditError::ReplayMismatch("replay logits shape overflow".to_owned())
                        })?;
                if logits.len() != expected_values {
                    return Err(AuditError::ReplayMismatch(
                        "replay logits shape mismatch".to_owned(),
                    ));
                }
                let draft_count = ids.len() - 1;
                let mut new_tokens = Vec::with_capacity(draft_count + 1);
                let mut rollback = 0u32;
                let mut next_pending = 0u32;
                let mut mismatched = false;
                for j in 0..draft_count {
                    let target = reference_argmax(logit_row(&logits, j)?).map_err(|err| {
                        AuditError::ReplayMismatch(format!("reference replay argmax failed: {err}"))
                    })?;
                    new_tokens.push(target);
                    if target != ids[j + 1] {
                        rollback = u32::try_from(draft_count - j).map_err(|_| {
                            AuditError::ReplayMismatch("replay rollback overflow".to_owned())
                        })?;
                        next_pending = target;
                        mismatched = true;
                        break;
                    }
                }
                if !mismatched {
                    let bonus =
                        reference_argmax(logit_row(&logits, draft_count)?).map_err(|err| {
                            AuditError::ReplayMismatch(format!(
                                "reference replay argmax failed: {err}"
                            ))
                        })?;
                    new_tokens.push(bonus);
                    rollback = 0;
                    next_pending = bonus;
                }
                for token in new_tokens {
                    append_sim_token(
                        &mut sim_tokens,
                        &mut sim_total,
                        &mut acceptance_ok,
                        token,
                        record.max_tokens,
                        max_sim_len,
                    );
                }
                expected_rollback = (rollback > 0).then_some(rollback);
                sim_pending = next_pending;
            }
            RingTraceOp::Rollback { tokens } => {
                if expected_rollback != Some(*tokens) {
                    acceptance_ok = false;
                }
                for index in 0..stage_count {
                    let chunk = u32::try_from(index).map_err(|_| {
                        AuditError::ReplayMismatch("stage index overflow".to_owned())
                    })?;
                    replay
                        .engine
                        .rollback_shard(ShardRollbackRequest {
                            request_id: record.request_id.clone(),
                            chunk,
                            tokens: *tokens,
                        })
                        .await
                        .map_err(|err| {
                            AuditError::ReplayMismatch(format!("replay rollback failed: {err}"))
                        })?;
                }
                expected_rollback = None;
            }
        }
    }
    if expected_rollback.is_some() {
        acceptance_ok = false;
    }

    for index in 0..stage_count {
        let stage = &record.stages[index];
        let receipt = &stage.receipt;
        let node = stage.node;
        let expected_in = if index == 0 {
            expected_input
        } else {
            replay.input_transcripts[index].finalize()
        };
        if receipt.body.input_digest != expected_in {
            let reason = if index == 0 {
                "input digest does not match messages"
            } else {
                "input digest does not match replayed transcript"
            };
            return Err(mismatch(index, node, reason));
        }
        let expected_out = if index == last {
            digest(record.output.as_bytes())
        } else {
            replay.output_transcripts[index].finalize()
        };
        if receipt.body.output_digest != expected_out {
            let reason = if index == last {
                "output digest does not match output"
            } else {
                "output digest does not match replayed transcript"
            };
            return Err(mismatch(index, node, reason));
        }
    }

    if record.prompt_tokens != prompt_len_u32 {
        return Err(mismatch(
            0,
            record.stages[0].node,
            "prompt token count does not match replay",
        ));
    }
    let trace_len = u64::try_from(trace.tokens.len()).unwrap_or(u64::MAX);
    if !(acceptance_ok
        && sim_total == trace_len
        && sim_tokens == trace.tokens
        && sim_total == u64::from(record.completion_tokens))
    {
        return Err(mismatch(
            last,
            last_node,
            "replayed logits do not match generated tokens",
        ));
    }
    let expected_tokens = reference_greedy_tokens(&record.messages, record.max_tokens)
        .map_err(|err| AuditError::ReplayMismatch(format!("reference replay failed: {err}")))?;
    let expected_output = reference_detokenize(&expected_tokens).map_err(|err| {
        AuditError::ReplayMismatch(format!("reference replay detokenize failed: {err}"))
    })?;
    let expected_completion = u32::try_from(expected_tokens.len())
        .map_err(|_| AuditError::ReplayMismatch("replay token count overflow".to_owned()))?;
    if record.completion_tokens != expected_completion {
        return Err(mismatch(
            last,
            last_node,
            "completion token count does not match replay",
        ));
    }
    if trace.tokens != expected_tokens {
        return Err(mismatch(
            last,
            last_node,
            "generated tokens do not match reference greedy decode",
        ));
    }
    if record.output != expected_output {
        return Err(mismatch(
            last,
            last_node,
            "output does not match reference replay",
        ));
    }
    Ok(ReplayReport {
        kind: ReplayKind::RingReference,
        prompt_tokens: prompt_len_u32,
        completion_tokens: expected_completion,
        stages: stage_count,
    })
}
