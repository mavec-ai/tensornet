//! Layer-sharded ring coordinator (fit-first placement, execution, receipts).

use std::collections::BTreeSet;
use std::time::Duration;

use tensornet_core::{NodeId, RequestId, ShardForwardInput, ShardForwardOutput};
use tensornet_crypto::{digest, messages_digest};
use tensornet_engine::shard::{
    REFERENCE_HIDDEN, REFERENCE_VOCAB, reference_argmax, reference_detokenize,
};
use tensornet_net::shard::{
    ShardClose, ShardFinalize, ShardForward, ShardOpen, ShardRequest, ShardResponse,
};
use tensornet_net::{DeltaSender, MAX_OUTPUT_BYTES, NetError};
use tensornet_sched::{RingPlan, plan_ring};
use tensornet_trust::audit_seed_for;

use crate::{
    ChatOutcome, Coordinator, NodeError, PreparedChat, PreparedPlacement, StageOutcome,
    consumer_disconnected,
};

/// Upper bound for one ring shard RPC from the coordinator.
pub(crate) const RING_CALL_TIMEOUT: Duration = Duration::from_secs(150);
/// Upper bound for one best-effort cleanup Close RPC.
pub(crate) const RING_CLEANUP_TIMEOUT: Duration = Duration::from_secs(2);

enum RingFailure {
    Stage {
        node: NodeId,
        message: String,
        emitted_any: bool,
    },
    Fatal(NodeError),
}

enum RingAttemptError {
    Stage {
        node: NodeId,
        message: String,
        emitted_any: bool,
        close_failed: Vec<NodeId>,
    },
    Fatal(NodeError),
}

fn stage_failure(node: NodeId, message: impl Into<String>, emitted_any: bool) -> RingFailure {
    RingFailure::Stage {
        node,
        message: message.into(),
        emitted_any,
    }
}

fn map_call_failure(node: NodeId, error: NetError, emitted_any: bool) -> RingFailure {
    match error {
        NetError::Transport(message) if message == "stream consumer disconnected" => {
            RingFailure::Fatal(consumer_disconnected())
        }
        other => stage_failure(node, other.to_string(), emitted_any),
    }
}

fn validate_ring_forward_output(
    output: &ShardForwardOutput,
    is_final: bool,
    prompt_stage: bool,
    prompt_input: bool,
    expected_prompt: Option<u32>,
    expected_rows: Option<u32>,
) -> Result<(u32, Option<u32>), String> {
    output
        .validate_wire()
        .map_err(|err| format!("shard engine returned invalid output: {err}"))?;
    let tensor = match (is_final, &output.hidden, &output.logits) {
        (true, None, Some(logits)) => {
            if logits.cols() != REFERENCE_VOCAB {
                return Err("unexpected shard response: wrong logits width".to_owned());
            }
            logits
        }
        (false, Some(hidden), None) => {
            if hidden.cols() != REFERENCE_HIDDEN {
                return Err("unexpected shard response: wrong hidden width".to_owned());
            }
            hidden
        }
        _ => return Err("unexpected shard response".to_owned()),
    };
    let rows = tensor.rows();
    if prompt_stage {
        if prompt_input {
            let Some(expected) = expected_prompt else {
                return Err("unexpected shard response".to_owned());
            };
            if output.prompt_tokens != Some(expected) || rows != expected {
                return Err("unexpected shard response".to_owned());
            }
            return Ok((rows, Some(expected)));
        }
        if output.prompt_tokens.is_some() {
            return Err("unexpected shard response".to_owned());
        }
        let Some(expected) = expected_rows else {
            return Err("unexpected shard response".to_owned());
        };
        if rows != expected {
            return Err("unexpected shard response".to_owned());
        }
        return Ok((rows, None));
    }
    if output.prompt_tokens.is_some() {
        return Err("unexpected shard response".to_owned());
    }
    let Some(expected) = expected_rows else {
        return Err("unexpected shard response".to_owned());
    };
    if rows != expected {
        return Err("unexpected shard response".to_owned());
    }
    Ok((rows, None))
}

impl Coordinator {
    async fn call_shard(
        &self,
        node: NodeId,
        request: ShardRequest,
        deltas: Option<&DeltaSender>,
    ) -> Result<ShardResponse, NetError> {
        let call = tokio::time::timeout(RING_CALL_TIMEOUT, self.transport.shard(node, request));
        if let Some(deltas) = deltas {
            tokio::select! {
                biased;
                () = deltas.closed() => Err(NetError::Transport(
                    "stream consumer disconnected".to_owned(),
                )),
                result = call => match result {
                    Ok(result) => result,
                    Err(_) => Err(NetError::Transport(format!(
                        "shard RPC timed out after {RING_CALL_TIMEOUT:?}"
                    ))),
                },
            }
        } else {
            match call.await {
                Ok(result) => result,
                Err(_) => Err(NetError::Transport(format!(
                    "shard RPC timed out after {RING_CALL_TIMEOUT:?}"
                ))),
            }
        }
    }

    async fn close_contacted(
        &self,
        contacted: &[(NodeId, u32)],
        request_id: &RequestId,
    ) -> Vec<NodeId> {
        let mut failed = Vec::new();
        for &(node, chunk) in contacted {
            let request = ShardRequest::Close(ShardClose {
                request_id: request_id.clone(),
                chunk,
            });
            let closed = matches!(
                tokio::time::timeout(RING_CLEANUP_TIMEOUT, self.transport.shard(node, request),)
                    .await,
                Ok(Ok(ShardResponse::Closed))
            );
            if !closed {
                failed.push(node);
            }
        }
        failed
    }

    pub(crate) async fn chat_ring_prepared(
        &self,
        prepared: &PreparedChat,
        deltas: Option<DeltaSender>,
    ) -> Result<ChatOutcome, NodeError> {
        let PreparedPlacement::Ring {
            candidates,
            context_tokens,
        } = &prepared.placement
        else {
            return Err(NodeError::InvalidRequest(
                "ring placement required".to_owned(),
            ));
        };
        let Some(prompt_tokens) = prepared.ring_prompt_tokens else {
            return Err(NodeError::InvalidRequest(
                "reference prompt tokens unavailable".to_owned(),
            ));
        };
        let mut excluded: BTreeSet<NodeId> = BTreeSet::new();
        let mut last_error: Option<String> = None;
        let mut attempts = 0usize;
        loop {
            if attempts >= self.max_attempts {
                return Err(NodeError::NoHealthyNode {
                    attempts,
                    last: last_error.unwrap_or_else(|| "no candidate nodes".to_owned()),
                });
            }
            let plan = match plan_ring(&prepared.model, *context_tokens, candidates, &excluded) {
                Ok(plan) => plan,
                Err(err) => {
                    if attempts == 0 {
                        return Err(NodeError::NoPlacement(err));
                    }
                    let last = match last_error {
                        Some(previous) => format!("{previous}; replan failed: {err}"),
                        None => err.to_string(),
                    };
                    return Err(NodeError::NoHealthyNode { attempts, last });
                }
            };
            attempts += 1;
            match self
                .execute_ring_attempt(
                    prepared,
                    &plan,
                    *context_tokens,
                    prompt_tokens,
                    deltas.as_ref(),
                )
                .await
            {
                Ok(outcome) => return Ok(outcome),
                Err(RingAttemptError::Fatal(err)) => return Err(err),
                Err(RingAttemptError::Stage {
                    node,
                    message,
                    emitted_any,
                    close_failed,
                }) => {
                    last_error = Some(message);
                    if emitted_any {
                        return Err(NodeError::NoHealthyNode {
                            attempts,
                            last: last_error.unwrap_or_default(),
                        });
                    }
                    excluded.insert(node);
                    excluded.extend(close_failed);
                }
            }
        }
    }

    async fn execute_ring_attempt(
        &self,
        prepared: &PreparedChat,
        plan: &RingPlan,
        ring_context: u32,
        prompt_tokens: u32,
        deltas: Option<&DeltaSender>,
    ) -> Result<ChatOutcome, RingAttemptError> {
        let mut contacted = Vec::new();
        let result = self
            .execute_ring_inner(
                prepared,
                plan,
                ring_context,
                prompt_tokens,
                deltas,
                &mut contacted,
            )
            .await;
        match result {
            Ok(outcome) => Ok(outcome),
            Err(RingFailure::Stage {
                node,
                message,
                emitted_any,
            }) => {
                let close_failed = self.close_contacted(&contacted, &prepared.request_id).await;
                Err(RingAttemptError::Stage {
                    node,
                    message,
                    emitted_any,
                    close_failed,
                })
            }
            Err(RingFailure::Fatal(err)) => {
                let _ = self.close_contacted(&contacted, &prepared.request_id).await;
                Err(RingAttemptError::Fatal(err))
            }
        }
    }

    async fn execute_ring_inner(
        &self,
        prepared: &PreparedChat,
        plan: &RingPlan,
        ring_context: u32,
        prompt_tokens: u32,
        deltas: Option<&DeltaSender>,
        contacted: &mut Vec<(NodeId, u32)>,
    ) -> Result<ChatOutcome, RingFailure> {
        let request_id = prepared.request_id.clone();
        let messages = &prepared.request.messages;
        let model = &prepared.model;
        for (index, stage) in plan.stages.iter().enumerate() {
            let request = ShardRequest::Open(ShardOpen {
                request_id: request_id.clone(),
                chunk: index as u32,
                model: model.id.clone(),
                layer_lo: stage.layer_lo,
                layer_hi: stage.layer_hi,
                context_tokens: ring_context,
            });
            contacted.push((stage.node, index as u32));
            match self.call_shard(stage.node, request, deltas).await {
                Ok(ShardResponse::Opened) => {}
                Ok(_) => {
                    return Err(stage_failure(
                        stage.node,
                        "unexpected shard response",
                        false,
                    ));
                }
                Err(err) => return Err(map_call_failure(stage.node, err, false)),
            }
        }

        let (mut final_output, _) = self
            .ring_forward_chain(
                plan,
                &request_id,
                ShardForwardInput::Prompt {
                    messages: messages.clone(),
                },
                true,
                Some(prompt_tokens),
                None,
                deltas,
                false,
            )
            .await?;
        let last_node = plan
            .stages
            .last()
            .map(|stage| stage.node)
            .ok_or(RingFailure::Fatal(NodeError::ReceiptMismatch(
                "ring plan is empty",
            )))?;
        let logits = final_output
            .logits
            .take()
            .ok_or_else(|| stage_failure(last_node, "unexpected shard response", false))?;
        let rows = logits.rows() as usize;
        let values = logits.to_f32().map_err(|err| {
            stage_failure(last_node, format!("invalid shard output: {err}"), false)
        })?;
        let token0 =
            reference_argmax(&values[(rows.saturating_sub(1) * REFERENCE_VOCAB as usize)..])
                .map_err(|err| stage_failure(last_node, err.to_string(), false))?;
        if token0 >= REFERENCE_VOCAB {
            return Err(stage_failure(
                last_node,
                "invalid reference output token",
                false,
            ));
        }
        let mut emitted = vec![token0];
        let mut pending = token0;
        let mut emitted_any = false;
        let mut prev_text_len = 0usize;
        Self::emit_reference_text(deltas, &emitted, &mut prev_text_len, &mut emitted_any)
            .await
            .map_err(RingFailure::Fatal)?;

        while (emitted.len() as u32) < prepared.request.max_tokens {
            let input_ids = vec![pending];
            let (mut next_output, _) = self
                .ring_forward_chain(
                    plan,
                    &request_id,
                    ShardForwardInput::Tokens {
                        ids: input_ids.clone(),
                    },
                    false,
                    None,
                    Some(input_ids.len() as u32),
                    deltas,
                    emitted_any,
                )
                .await?;
            let logits = next_output.logits.take().ok_or_else(|| {
                stage_failure(last_node, "unexpected shard response", emitted_any)
            })?;
            let values = logits.to_f32().map_err(|err| {
                stage_failure(
                    last_node,
                    format!("invalid shard output: {err}"),
                    emitted_any,
                )
            })?;
            let next = reference_argmax(&values)
                .map_err(|err| stage_failure(last_node, err.to_string(), emitted_any))?;
            if next >= REFERENCE_VOCAB {
                return Err(stage_failure(
                    last_node,
                    "invalid reference output token",
                    emitted_any,
                ));
            }
            emitted.push(next);
            pending = next;
            Self::emit_reference_text(deltas, &emitted, &mut prev_text_len, &mut emitted_any)
                .await
                .map_err(RingFailure::Fatal)?;
        }
        let output_text = reference_detokenize(&emitted).map_err(|_| {
            RingFailure::Fatal(NodeError::ReceiptMismatch("invalid reference output token"))
        })?;
        if output_text.len() > MAX_OUTPUT_BYTES {
            return Err(RingFailure::Fatal(NodeError::ReceiptMismatch(
                "output exceeds maximum size",
            )));
        }
        let mut receipts = Vec::with_capacity(plan.stages.len());
        for (index, stage) in plan.stages.iter().enumerate() {
            let is_final = index + 1 == plan.stages.len();
            let request = ShardRequest::Finalize(ShardFinalize {
                request_id: request_id.clone(),
                chunk: index as u32,
                accepted_tokens: emitted.len() as u32,
                output_text: if is_final {
                    Some(output_text.clone())
                } else {
                    None
                },
            });
            match self.call_shard(stage.node, request, deltas).await {
                Ok(ShardResponse::Finalized(receipt)) => receipts.push(receipt),
                Ok(_) => {
                    return Err(stage_failure(
                        stage.node,
                        "unexpected shard response",
                        emitted_any,
                    ));
                }
                Err(err) => return Err(map_call_failure(stage.node, err, emitted_any)),
            }
        }
        self.finish_ring(
            prepared,
            plan,
            &receipts,
            &output_text,
            emitted.len() as u32,
            prompt_tokens,
        )
        .map_err(RingFailure::Fatal)
    }

    #[allow(clippy::too_many_arguments)]
    async fn ring_forward_chain(
        &self,
        plan: &RingPlan,
        request_id: &RequestId,
        first_input: ShardForwardInput,
        prompt_input: bool,
        expected_prompt: Option<u32>,
        expected_rows: Option<u32>,
        deltas: Option<&DeltaSender>,
        emitted_any: bool,
    ) -> Result<(ShardForwardOutput, Option<u32>), RingFailure> {
        let mut first_input = Some(first_input);
        let mut previous_hidden = None;
        let mut current_rows = expected_rows;
        let mut prompt_seen = None;
        for (index, stage) in plan.stages.iter().enumerate() {
            let is_final = index + 1 == plan.stages.len();
            let input = if index == 0 {
                first_input
                    .take()
                    .ok_or_else(|| stage_failure(stage.node, "missing first input", emitted_any))?
            } else {
                ShardForwardInput::Hidden(previous_hidden.take().ok_or_else(|| {
                    stage_failure(stage.node, "missing hidden state", emitted_any)
                })?)
            };
            let request = ShardRequest::Forward(ShardForward {
                request_id: request_id.clone(),
                chunk: index as u32,
                input,
            });
            let response = match self.call_shard(stage.node, request, deltas).await {
                Ok(response) => response,
                Err(err) => return Err(map_call_failure(stage.node, err, emitted_any)),
            };
            let mut output = match response {
                ShardResponse::Forward(output) => output,
                _ => {
                    return Err(stage_failure(
                        stage.node,
                        "unexpected shard response",
                        emitted_any,
                    ));
                }
            };
            let prompt_stage = index == 0 && prompt_input;
            let validation = validate_ring_forward_output(
                &output,
                is_final,
                prompt_stage,
                prompt_input,
                expected_prompt,
                current_rows,
            );
            let (rows, observed_prompt) = match validation {
                Ok(value) => value,
                Err(message) => return Err(stage_failure(stage.node, message, emitted_any)),
            };
            if index == 0 {
                prompt_seen = observed_prompt;
            }
            current_rows = Some(rows);
            if is_final {
                return Ok((output, prompt_seen));
            }
            let hidden = output.hidden.take().ok_or_else(|| {
                stage_failure(stage.node, "unexpected shard response", emitted_any)
            })?;
            previous_hidden = Some(hidden);
        }
        Err(RingFailure::Fatal(NodeError::ReceiptMismatch(
            "ring plan has no final stage",
        )))
    }

    async fn emit_reference_text(
        deltas: Option<&DeltaSender>,
        emitted: &[u32],
        prev_text_len: &mut usize,
        emitted_any: &mut bool,
    ) -> Result<(), NodeError> {
        let text = reference_detokenize(emitted)
            .map_err(|_| NodeError::ReceiptMismatch("invalid reference output token"))?;
        if text.len() > MAX_OUTPUT_BYTES {
            return Err(NodeError::ReceiptMismatch("output exceeds maximum size"));
        }
        if !text.is_char_boundary(*prev_text_len) {
            return Err(NodeError::ReceiptMismatch("invalid reference output token"));
        }
        if let Some(deltas) = deltas {
            let delta = &text[*prev_text_len..];
            if !delta.is_empty() {
                deltas
                    .send(delta.to_owned())
                    .await
                    .map_err(|_| consumer_disconnected())?;
                *emitted_any = true;
            }
        }
        *prev_text_len = text.len();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_ring(
        &self,
        prepared: &PreparedChat,
        plan: &RingPlan,
        receipts: &[tensornet_crypto::SignedReceipt],
        output_text: &str,
        completion_tokens: u32,
        prompt_tokens: u32,
    ) -> Result<ChatOutcome, NodeError> {
        let request_id = &prepared.request_id;
        let model = &prepared.model;
        if receipts.len() != plan.stages.len() {
            return Err(NodeError::ReceiptMismatch(
                "receipt count does not match ring plan",
            ));
        }
        tensornet_trust::verify_chain(request_id, receipts, Some(model.layers))?;
        let expected_input = messages_digest(&prepared.request.messages)
            .map_err(|err| NodeError::Crypto(err.to_string()))?;
        for (index, (stage, receipt)) in plan.stages.iter().zip(receipts.iter()).enumerate() {
            if receipt.signer != stage.node {
                return Err(NodeError::ReceiptMismatch(
                    "receipt signer is not the ring stage node",
                ));
            }
            if receipt.body.layer_lo != stage.layer_lo || receipt.body.layer_hi != stage.layer_hi {
                return Err(NodeError::ReceiptMismatch(
                    "receipt layer range does not match ring plan",
                ));
            }
            if receipt.body.model_digest != model.digest {
                return Err(NodeError::ReceiptMismatch("model digest mismatch"));
            }
            let manifest =
                prepared
                    .manifests
                    .get(&stage.node)
                    .ok_or(NodeError::ReceiptMismatch(
                        "selected node vanished from directory",
                    ))?;
            if receipt.body.engine_digest != manifest.engine_digest {
                return Err(NodeError::ReceiptMismatch("engine digest mismatch"));
            }
            if receipt.body.accepted_tokens != completion_tokens {
                return Err(NodeError::ReceiptMismatch("accepted token count mismatch"));
            }
            if index == 0 && receipt.body.input_digest != expected_input {
                return Err(NodeError::ReceiptMismatch("input digest mismatch"));
            }
            if index + 1 == receipts.len()
                && receipt.body.output_digest != digest(output_text.as_bytes())
            {
                return Err(NodeError::ReceiptMismatch("output digest mismatch"));
            }
        }
        if completion_tokens > prepared.request.max_tokens {
            return Err(NodeError::ReceiptMismatch(
                "completion tokens exceed max_tokens",
            ));
        }
        let mut stages = Vec::with_capacity(plan.stages.len());
        let mut payments = Vec::with_capacity(plan.stages.len());
        let mut total_cost = 0u64;
        for (stage, receipt) in plan.stages.iter().zip(receipts.iter()) {
            let layers = u64::from(stage.layer_hi - stage.layer_lo);
            let cost = u64::from(completion_tokens)
                .checked_mul(layers)
                .ok_or(NodeError::CostOverflow)?;
            total_cost = total_cost
                .checked_add(cost)
                .ok_or(NodeError::CostOverflow)?;
            payments.push((stage.node, cost));
            stages.push(StageOutcome {
                node: stage.node,
                layer_lo: stage.layer_lo,
                layer_hi: stage.layer_hi,
                cost,
                receipt: receipt.clone(),
            });
        }
        {
            let mut ledger = self.ledger.lock().map_err(|_| NodeError::LedgerPoisoned)?;
            ledger.settle_work_batch(prepared.client, &payments)?;
        }
        let seed = audit_seed_for(request_id);
        let audit_selected = if receipts.len() > 1 {
            self.audit.is_selected_chain(&seed, receipts)?
        } else {
            self.audit.is_selected(&seed, &receipts[0])?
        };
        let last = stages
            .last()
            .ok_or(NodeError::ReceiptMismatch("ring plan is empty"))?;
        Ok(ChatOutcome {
            request_id: request_id.clone(),
            node: last.node,
            output: output_text.to_owned(),
            prompt_tokens,
            completion_tokens,
            cost: total_cost,
            receipt: last.receipt.clone(),
            audit_selected,
            stages,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use async_trait::async_trait;
    use tensornet_core::{
        ActivationEncoding, ActivationTensor, ChatMessage, DeviceKind, DeviceProfile,
        GenerateRequest, NodeId, RequestId, ShardForwardOutput,
    };
    use tensornet_crypto::{Identity, SignedReceipt, sign_receipt};
    use tensornet_engine::shard::{REFERENCE_MODEL_ID, ReferenceShardEngine};
    use tensornet_engine::{Engine, MockEngine};
    use tensornet_ledger::Ledger;
    use tensornet_net::shard::{ShardRequest, ShardResponse};
    use tensornet_net::{
        Directory, InferRequest, InferResponse, LocalNetwork, MAX_CONTEXT_TOKENS, NetError,
        NodeService, NodeTransport,
    };
    use tensornet_sched::SchedError;
    use tensornet_trust::{AuditSelector, TrustError, audit_seed_for, verify_chain};

    use crate::local::build_local_swarm;
    use crate::{ChatRequest, Coordinator, NodeError, Worker};

    fn hello() -> Vec<ChatMessage> {
        vec![ChatMessage::new("user", "hello tensornet")]
    }

    fn reference_request(
        messages: Vec<ChatMessage>,
        context_tokens: u32,
        max_tokens: u32,
    ) -> ChatRequest {
        ChatRequest {
            model: REFERENCE_MODEL_ID.to_owned(),
            messages,
            context_tokens,
            max_tokens,
        }
    }

    fn device(usable_mb: u64) -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: usable_mb + 1_000,
            reserve_mb: 1_000,
        }
    }

    fn reference_worker(seed: u8, usable_mb: u64) -> (Arc<Worker>, ReferenceShardEngine, NodeId) {
        let shard_engine = ReferenceShardEngine::new();
        let whole: Arc<dyn Engine> = Arc::new(shard_engine.clone());
        let shard: Arc<dyn tensornet_engine::shard::ShardEngine> = Arc::new(shard_engine.clone());
        let identity = Arc::new(Identity::from_seed([seed; 32]));
        let node_id = identity.node_id();
        let worker =
            Worker::with_shard_engine(identity, whole, shard, device(usable_mb)).expect("worker");
        (Arc::new(worker), shard_engine, node_id)
    }

    async fn register_reference(
        network: &LocalNetwork,
        seed: u8,
        usable_mb: u64,
    ) -> (Arc<Worker>, NodeId, ReferenceShardEngine) {
        let (worker, engine, node_id) = reference_worker(seed, usable_mb);
        let manifest = worker.signed_manifest().expect("manifest");
        let service: Arc<dyn NodeService> = worker.clone();
        network.register(manifest, service).await.expect("register");
        (worker, node_id, engine)
    }

    async fn register_mock_worker(
        network: &LocalNetwork,
        seed: u8,
        usable_mb: u64,
    ) -> (Arc<Worker>, NodeId) {
        let identity = Arc::new(Identity::from_seed([seed; 32]));
        let node_id = identity.node_id();
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(identity, engine, device(usable_mb)));
        let manifest = worker.signed_manifest().expect("manifest");
        let service: Arc<dyn NodeService> = worker.clone();
        network.register(manifest, service).await.expect("register");
        (worker, node_id)
    }

    fn coordinator(
        network: &Arc<LocalNetwork>,
        client_seed: u8,
        starter_credit: u64,
        audit_bps: u16,
    ) -> Arc<Coordinator> {
        let identity = Arc::new(Identity::from_seed([client_seed; 32]));
        let ledger = Ledger::new();
        let audit = AuditSelector::new(audit_bps).expect("audit");
        let directory: Arc<dyn Directory> = network.clone();
        let transport: Arc<dyn NodeTransport> = network.clone();
        Arc::new(
            Coordinator::new(
                identity,
                directory,
                transport,
                ledger,
                audit,
                starter_credit,
            )
            .expect("coordinator"),
        )
    }

    async fn whole_reference(messages: &[ChatMessage], max_tokens: u32) -> String {
        let engine = ReferenceShardEngine::new();
        let generation = engine
            .generate(&GenerateRequest {
                request_id: RequestId::new_random(),
                model: REFERENCE_MODEL_ID.to_owned(),
                messages: messages.to_vec(),
                max_tokens,
                context_tokens: 64,
            })
            .await
            .expect("whole generate");
        generation.text
    }

    #[tokio::test]
    async fn whole_outcome_fills_single_stage_unchanged() {
        let swarm = build_local_swarm(100_000, 0).await.expect("swarm");
        let outcome = swarm
            .coordinator
            .chat(ChatRequest {
                model: "mock-tiny".to_owned(),
                messages: hello(),
                context_tokens: 32,
                max_tokens: 8,
            })
            .await
            .expect("chat");
        assert_eq!(outcome.stages.len(), 1);
        let stage = &outcome.stages[0];
        assert_eq!(stage.node, outcome.node);
        assert_eq!(stage.node, swarm.worker_id);
        assert_eq!((stage.layer_lo, stage.layer_hi), (0, 12));
        assert_eq!(stage.cost, outcome.cost);
        assert_eq!(stage.cost, 8 * 12);
        assert_eq!(stage.receipt, outcome.receipt);
        assert_eq!(stage.receipt.body.accepted_tokens, 8);
    }

    #[tokio::test]
    async fn non_reference_no_whole_fit_preserves_insufficient_memory() {
        let network = Arc::new(LocalNetwork::new());
        register_mock_worker(&network, 1, 64).await;
        let coordinator = coordinator(&network, 90, 100_000, 0);
        let error = coordinator
            .prepare_chat(ChatRequest {
                model: "mock-tiny".to_owned(),
                messages: hello(),
                context_tokens: 32,
                max_tokens: 8,
            })
            .await
            .expect_err("no whole fit");
        assert!(matches!(
            error,
            NodeError::NoPlacement(SchedError::InsufficientMemory { ref model, .. })
                if model == "mock-tiny"
        ));
    }

    #[tokio::test]
    async fn reference_preflight_context_and_sequence_bounds() {
        let network = Arc::new(LocalNetwork::new());
        register_reference(&network, 1, 64).await;
        register_reference(&network, 2, 64).await;
        let coordinator = coordinator(&network, 90, 100_000, 0);

        for bad_context in [0u32, MAX_CONTEXT_TOKENS + 1] {
            let error = coordinator
                .prepare_chat(reference_request(hello(), bad_context, 4))
                .await
                .expect_err("bad context");
            assert!(
                matches!(error, NodeError::InvalidRequest(ref msg) if msg.contains("context_tokens must be 1..=")),
                "got {error:?}"
            );
        }
        let long_words = vec![ChatMessage::new("user", "x ".repeat(4095))];
        let error = coordinator
            .prepare_chat(reference_request(long_words.clone(), 4096, 2))
            .await
            .expect_err("sequence too long");
        assert!(
            matches!(error, NodeError::InvalidRequest(ref msg) if msg == "reference shard sequence length 4097 exceeds maximum 4096"),
            "got {error:?}"
        );
        // 4095 prompt + 1 completion fits exactly; prepare succeeds without
        // running expensive model math.
        coordinator
            .prepare_chat(reference_request(long_words, 4096, 1))
            .await
            .expect("4095+1 allowed");
        let too_many_words = vec![ChatMessage::new("user", "x ".repeat(4097))];
        let error = coordinator
            .prepare_chat(reference_request(too_many_words, 4096, 1))
            .await
            .expect_err("prompt > cap");
        assert!(matches!(error, NodeError::InvalidRequest(_)));
        // Huge request context_tokens clamps to the 4096 engine KV cap for
        // planning and whole infer requests (otherwise ring memory explodes).
        let outcome = coordinator
            .chat(reference_request(hello(), 1_000_000, 4))
            .await
            .expect("clamped planning context");
        assert_eq!(outcome.stages.len(), 2);
        assert_eq!(outcome.output, whole_reference(&hello(), 4).await);
    }

    #[tokio::test]
    async fn ring_insufficient_memory_error_fields() {
        let network = Arc::new(LocalNetwork::new());
        register_reference(&network, 1, 34).await;
        let coordinator = coordinator(&network, 90, 100_000, 0);
        let error = coordinator
            .prepare_chat(reference_request(hello(), 64, 4))
            .await
            .expect_err("insufficient ring");
        assert_eq!(
            error.to_string(),
            "no placement: no sharded ring can fit model shard-ref-tiny: covered 2 of 8 layers"
        );
        assert!(matches!(
            error,
            NodeError::NoPlacement(SchedError::InsufficientShardedMemory {
                covered_layers: 2,
                total_layers: 8,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn ring_two_workers_non_stream_matches_whole_and_settles_and_audits() {
        let expected_text = whole_reference(&hello(), 4).await;
        for (index, rate) in [0u16, 5_000, 10_000].into_iter().enumerate() {
            let network = Arc::new(LocalNetwork::new());
            let (_, node_a, _) = register_reference(&network, 1, 64).await;
            let (_, node_b, _) = register_reference(&network, 2, 64).await;
            let client_seed = 90 + index as u8;
            let coordinator = coordinator(&network, client_seed, 100_000, rate);
            let payer = coordinator.node_id();
            let outcome = coordinator
                .chat(reference_request(hello(), 64, 4))
                .await
                .expect("ring chat");
            assert_eq!(outcome.output, expected_text);
            assert_eq!(outcome.prompt_tokens, 2);
            assert_eq!(outcome.completion_tokens, 4);
            assert_eq!(outcome.cost, 32);
            assert_eq!(outcome.stages.len(), 2);
            assert_eq!(
                outcome
                    .stages
                    .iter()
                    .map(|s| (s.layer_lo, s.layer_hi))
                    .collect::<Vec<_>>(),
                vec![(0, 4), (4, 8)]
            );
            let mut per_node: BTreeMap<NodeId, u64> = BTreeMap::new();
            let mut receipts = Vec::new();
            let mut layers = Vec::new();
            for stage in &outcome.stages {
                assert_eq!(stage.cost, 16);
                assert_eq!(stage.receipt.body.accepted_tokens, 4);
                assert_eq!(stage.receipt.signer, stage.node);
                assert!(stage.node == node_a || stage.node == node_b);
                *per_node.entry(stage.node).or_default() += stage.cost;
                receipts.push(stage.receipt.clone());
                layers.push((stage.layer_lo, stage.layer_hi));
            }
            assert_eq!(outcome.node, outcome.stages.last().expect("last").node);
            assert_eq!(
                outcome.receipt,
                outcome.stages.last().expect("last").receipt
            );
            verify_chain(&outcome.request_id, &receipts, Some(8)).expect("chain");
            assert_eq!(coordinator.balance(payer).expect("payer").spent, 32);
            for (node, earned) in per_node {
                assert_eq!(coordinator.balance(node).expect("worker").earned, earned);
            }
            let selector = AuditSelector::new(rate).expect("selector");
            let seed = audit_seed_for(&outcome.request_id);
            let expected = selector
                .is_selected_chain(&seed, &receipts)
                .expect("audit chain");
            assert_eq!(outcome.audit_selected, expected);
            if rate == 0 {
                assert!(!outcome.audit_selected);
            }
            if rate == 10_000 {
                assert!(outcome.audit_selected);
            }
        }
    }

    #[tokio::test]
    async fn ring_three_workers_heterogeneous_split() {
        let expected_text = whole_reference(&hello(), 4).await;
        let network = Arc::new(LocalNetwork::new());
        let (_, node_a, _) = register_reference(&network, 1, 64).await;
        let (_, node_b, _) = register_reference(&network, 2, 49).await;
        let (_, node_c, _) = register_reference(&network, 3, 34).await;
        let coordinator = coordinator(&network, 90, 100_000, 0);
        let payer = coordinator.node_id();
        let outcome = coordinator
            .chat(reference_request(hello(), 64, 4))
            .await
            .expect("heterogeneous ring");
        assert_eq!(outcome.output, expected_text);
        assert_eq!(outcome.stages.len(), 3);
        assert_eq!(
            outcome
                .stages
                .iter()
                .map(|s| (s.node, s.layer_lo, s.layer_hi, s.cost))
                .collect::<Vec<_>>(),
            vec![(node_a, 0, 4, 16), (node_b, 4, 7, 12), (node_c, 7, 8, 4),]
        );
        assert_eq!(outcome.cost, 32);
        assert_eq!(coordinator.balance(payer).expect("payer").spent, 32);
        assert_eq!(coordinator.balance(node_a).expect("a").earned, 16);
        assert_eq!(coordinator.balance(node_b).expect("b").earned, 12);
        assert_eq!(coordinator.balance(node_c).expect("c").earned, 4);
    }

    #[tokio::test]
    async fn fit_first_prefers_whole_reference_when_big_node_available() {
        let expected_text = whole_reference(&hello(), 4).await;
        let network = Arc::new(LocalNetwork::new());
        let (_, small_a, _) = register_reference(&network, 1, 64).await;
        let (_, small_b, _) = register_reference(&network, 2, 64).await;
        let (_, big, _) = register_reference(&network, 3, 200).await;
        let coordinator = coordinator(&network, 90, 100_000, 0);
        let payer = coordinator.node_id();
        let outcome = coordinator
            .chat(reference_request(hello(), 64, 4))
            .await
            .expect("whole fit");
        assert_eq!(outcome.output, expected_text);
        assert_eq!(outcome.stages.len(), 1);
        assert_eq!(outcome.node, big);
        assert_eq!(
            (outcome.stages[0].layer_lo, outcome.stages[0].layer_hi),
            (0, 8)
        );
        assert_eq!(outcome.cost, 32);
        assert_eq!(coordinator.balance(big).expect("big").earned, 32);
        assert_eq!(coordinator.balance(small_a).expect("a").earned, 0);
        assert_eq!(coordinator.balance(small_b).expect("b").earned, 0);
        assert_eq!(coordinator.balance(payer).expect("payer").spent, 32);
    }

    #[derive(Clone, Copy, Debug)]
    enum Tamper {
        WrongSigner,
        NonPlanRange,
        ShiftRange,
        OutputDigest,
        AcceptedTokens,
        ChainLink,
        InvalidAcceptedZero,
        InvalidSchema,
        ModelDigest,
        EngineDigest,
        InputDigest,
        WrongRows,
        MutateHidden,
    }

    struct MutatingService {
        inner: Arc<Worker>,
        worker_identity: Identity,
        tamper: Tamper,
    }

    impl MutatingService {
        fn tamper_receipt(&self, receipt: SignedReceipt) -> Option<SignedReceipt> {
            let mut body = receipt.body;
            match self.tamper {
                Tamper::WrongSigner => {
                    let attacker = Identity::from_seed([250u8; 32]);
                    return sign_receipt(&attacker, body).ok();
                }
                Tamper::NonPlanRange => {
                    body.layer_lo = 1;
                    body.layer_hi = 5;
                }
                Tamper::ShiftRange => {
                    if body.chunk == 0 {
                        body.layer_hi = 3;
                    } else {
                        body.layer_lo = 3;
                    }
                }
                Tamper::OutputDigest | Tamper::ChainLink => {
                    body.output_digest = [0xAB; 32];
                }
                Tamper::AcceptedTokens => {
                    body.accepted_tokens = 3;
                }
                Tamper::InvalidAcceptedZero => {
                    body.accepted_tokens = 0;
                }
                Tamper::InvalidSchema => {
                    body.schema = 99;
                }
                Tamper::ModelDigest => {
                    body.model_digest = [0xCD; 32];
                }
                Tamper::EngineDigest => {
                    body.engine_digest = [0xDE; 32];
                }
                Tamper::InputDigest => {
                    body.input_digest = [0xEF; 32];
                }
                Tamper::WrongRows | Tamper::MutateHidden => return None,
            }
            sign_receipt(&self.worker_identity, body).ok()
        }

        fn mutate_forward(&self, output: ShardForwardOutput) -> ShardForwardOutput {
            match self.tamper {
                Tamper::WrongRows => {
                    let mutate = |t: ActivationTensor| {
                        let rows = if t.rows() == 1 { 2 } else { 1 };
                        let values = vec![0.0f32; (rows * t.cols()) as usize];
                        ActivationTensor::from_f32(
                            rows,
                            t.cols(),
                            ActivationEncoding::F32Le,
                            &values,
                        )
                        .expect("tampered tensor")
                    };
                    ShardForwardOutput {
                        hidden: output.hidden.map(mutate),
                        logits: output.logits.map(mutate),
                        prompt_tokens: output.prompt_tokens,
                    }
                }
                Tamper::MutateHidden => {
                    let hidden = output.hidden.map(|t| {
                        let mut values = t.to_f32().expect("decode");
                        values[0] += 1.0;
                        ActivationTensor::from_f32(
                            t.rows(),
                            t.cols(),
                            ActivationEncoding::F32Le,
                            &values,
                        )
                        .expect("mutated tensor")
                    });
                    ShardForwardOutput {
                        hidden,
                        logits: output.logits,
                        prompt_tokens: output.prompt_tokens,
                    }
                }
                _ => output,
            }
        }
    }

    #[async_trait]
    impl NodeService for MutatingService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            self.inner.handle_infer(request).await
        }

        async fn infer_stream(
            &self,
            request: InferRequest,
            deltas: tensornet_net::DeltaSender,
        ) -> Result<InferResponse, NetError> {
            self.inner.handle_infer_stream(request, deltas).await
        }

        async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
            self.handle_mutated(None, request).await
        }

        async fn shard_from(
            &self,
            caller: NodeId,
            request: ShardRequest,
        ) -> Result<ShardResponse, NetError> {
            self.handle_mutated(Some(caller), request).await
        }
    }

    impl MutatingService {
        async fn handle_mutated(
            &self,
            caller: Option<NodeId>,
            request: ShardRequest,
        ) -> Result<ShardResponse, NetError> {
            let is_finalize = matches!(&request, ShardRequest::Finalize(_));
            let response = self.inner.handle_shard(caller, request).await?;
            match response {
                ShardResponse::Finalized(receipt) if is_finalize => {
                    let tampered = self.tamper_receipt(receipt.clone()).unwrap_or(receipt);
                    Ok(ShardResponse::Finalized(tampered))
                }
                ShardResponse::Forward(output) => {
                    Ok(ShardResponse::Forward(self.mutate_forward(output)))
                }
                other => Ok(other),
            }
        }
    }

    async fn register_mutated_worker(
        network: &LocalNetwork,
        seed: u8,
        usable_mb: u64,
        tamper: Tamper,
    ) -> NodeId {
        let (worker, _engine, node_id) = reference_worker(seed, usable_mb);
        let manifest = worker.signed_manifest().expect("manifest");
        let service: Arc<dyn NodeService> = Arc::new(MutatingService {
            inner: Arc::clone(&worker),
            worker_identity: Identity::from_seed([seed; 32]),
            tamper,
        });
        network.register(manifest, service).await.expect("register");
        node_id
    }

    #[tokio::test]
    async fn tampered_wire_valid_receipts_fatal_no_settlement() {
        let cases = [
            (Tamper::WrongSigner, false, "signer"),
            (Tamper::NonPlanRange, false, "trust"),
            (Tamper::OutputDigest, true, "output digest mismatch"),
            (
                Tamper::AcceptedTokens,
                true,
                "accepted token count mismatch",
            ),
            (Tamper::ChainLink, false, "trust"),
            (Tamper::ModelDigest, true, "model digest mismatch"),
            (Tamper::EngineDigest, true, "engine digest mismatch"),
            (Tamper::InputDigest, false, "input digest mismatch"),
        ];
        for (index, (tamper, tamper_final, expected)) in cases.into_iter().enumerate() {
            let network = Arc::new(LocalNetwork::new());
            // Node A (usable 70) is always stage 0; node B (usable 64) is
            // always final stage chunk 1.
            let (node_a, node_b) = if tamper_final {
                let (_, node_a, _) = register_reference(&network, 1, 70).await;
                let node_b = register_mutated_worker(&network, 2, 64, tamper).await;
                (node_a, node_b)
            } else {
                let (_, node_b, _) = register_reference(&network, 2, 64).await;
                let node_a = register_mutated_worker(&network, 1, 70, tamper).await;
                (node_a, node_b)
            };
            let coordinator = coordinator(&network, 90 + index as u8, 100_000, 0);
            let payer = coordinator.node_id();
            let error = coordinator
                .chat(reference_request(hello(), 64, 4))
                .await
                .expect_err("tampered ring must fail");
            match expected {
                "signer" => assert!(
                    matches!(error, NodeError::ReceiptMismatch(msg) if msg == "receipt signer is not the ring stage node"),
                    "got {error:?}"
                ),
                "trust" => assert!(matches!(error, NodeError::Trust(_)), "got {error:?}"),
                other => assert!(
                    matches!(error, NodeError::ReceiptMismatch(msg) if msg == other),
                    "got {error:?}"
                ),
            }
            assert_eq!(coordinator.balance(payer).expect("payer").spent, 0);
            assert_eq!(coordinator.balance(node_a).expect("a").earned, 0);
            assert_eq!(coordinator.balance(node_b).expect("b").earned, 0);
        }
    }

    #[tokio::test]
    async fn coherent_shifted_range_plan_mismatch() {
        let network = Arc::new(LocalNetwork::new());
        let node_a = register_mutated_worker(&network, 1, 70, Tamper::ShiftRange).await;
        let node_b = register_mutated_worker(&network, 2, 64, Tamper::ShiftRange).await;
        let coordinator = coordinator(&network, 95, 100_000, 0);
        let payer = coordinator.node_id();
        let error = coordinator
            .chat(reference_request(hello(), 64, 4))
            .await
            .expect_err("shifted plan ranges");
        // Both receipts cover 0..3, 3..8 with valid links and signatures, so
        // verify_chain passes and the coordinator's plan-range check fires.
        assert!(
            matches!(error, NodeError::ReceiptMismatch(msg) if msg == "receipt layer range does not match ring plan"),
            "got {error:?}"
        );
        assert_eq!(coordinator.balance(payer).expect("payer").spent, 0);
        assert_eq!(coordinator.balance(node_a).expect("a").earned, 0);
        assert_eq!(coordinator.balance(node_b).expect("b").earned, 0);
    }

    #[tokio::test]
    async fn tampered_wire_invalid_receipt_is_stage_error_no_settlement() {
        for tamper in [Tamper::InvalidAcceptedZero, Tamper::InvalidSchema] {
            let network = Arc::new(LocalNetwork::new());
            register_reference(&network, 1, 70).await;
            let node_b = register_mutated_worker(&network, 2, 64, tamper).await;
            let coordinator = coordinator(&network, 95, 100_000, 0);
            let payer = coordinator.node_id();
            let error = coordinator
                .chat(reference_request(hello(), 64, 4))
                .await
                .expect_err("invalid receipt is stage failure");
            assert!(
                matches!(error, NodeError::NoHealthyNode { attempts: 1, .. }),
                "got {error:?}"
            );
            assert_eq!(coordinator.balance(payer).expect("payer").spent, 0);
            assert_eq!(coordinator.balance(node_b).expect("b").earned, 0);
        }
    }

    #[tokio::test]
    async fn whole_reference_uses_clamped_planning_context() {
        let network = Arc::new(LocalNetwork::new());
        register_reference(&network, 3, 200).await;
        let coordinator = coordinator(&network, 95, 100_000, 0);
        let prepared = coordinator
            .prepare_chat(reference_request(hello(), 1_000_000, 4))
            .await
            .expect("whole prepare");
        assert!(matches!(
            prepared.placement,
            crate::PreparedPlacement::Whole { .. }
        ));
        assert_eq!(prepared.infer_context_tokens, 4096);
        assert_eq!(prepared.ring_prompt_tokens, Some(2));
        let outcome = coordinator
            .chat_prepared(&prepared)
            .await
            .expect("whole chat");
        assert_eq!(outcome.stages.len(), 1);
        assert_eq!(outcome.output, whole_reference(&hello(), 4).await);
    }

    #[test]
    fn validate_ring_forward_output_rejects_wrong_role_cols_and_prompt_tokens() {
        let tensor = |rows: u32, cols: u32| {
            ActivationTensor::from_f32(
                rows,
                cols,
                ActivationEncoding::F32Le,
                &vec![0.0f32; (rows * cols) as usize],
            )
            .expect("tensor")
        };
        let validate = super::validate_ring_forward_output;
        let hidden = ShardForwardOutput {
            hidden: Some(tensor(2, 8)),
            logits: None,
            prompt_tokens: Some(2),
        };
        assert_eq!(
            validate(&hidden, false, true, true, Some(2), None),
            Ok((2, Some(2)))
        );
        // Missing or wrong prompt_tokens on the prompt stage.
        let mut out = hidden.clone();
        out.prompt_tokens = None;
        assert!(validate(&out, false, true, true, Some(2), None).is_err());
        let mut out = hidden.clone();
        out.prompt_tokens = Some(1);
        assert!(validate(&out, false, true, true, Some(2), None).is_err());
        // Unexpected prompt_tokens on a tokens stage or later stage.
        assert!(validate(&hidden, false, true, false, None, Some(2)).is_err());
        assert!(validate(&hidden, false, false, false, None, Some(2)).is_err());
        // Wrong hidden width, wrong rows, wrong role.
        let wrong_cols = ShardForwardOutput {
            hidden: Some(tensor(2, 4)),
            logits: None,
            prompt_tokens: None,
        };
        assert!(validate(&wrong_cols, false, false, false, None, Some(2)).is_err());
        let wrong_rows = ShardForwardOutput {
            hidden: Some(tensor(1, 8)),
            logits: None,
            prompt_tokens: None,
        };
        assert!(validate(&wrong_rows, false, false, false, None, Some(2)).is_err());
        let final_logits = ShardForwardOutput {
            hidden: None,
            logits: Some(tensor(2, 16)),
            prompt_tokens: None,
        };
        assert!(validate(&final_logits, false, false, false, None, Some(2)).is_err());
        assert_eq!(
            validate(&final_logits, true, false, false, None, Some(2)),
            Ok((2, None))
        );
        assert!(validate(&hidden, true, false, false, None, Some(2)).is_err());
        let wrong_logits_cols = ShardForwardOutput {
            hidden: None,
            logits: Some(tensor(2, 8)),
            prompt_tokens: None,
        };
        assert!(validate(&wrong_logits_cols, true, false, false, None, Some(2)).is_err());
    }

    #[tokio::test]
    async fn malformed_producer_attribution_excludes_producer_and_uses_spare() {
        let expected_text = whole_reference(&hello(), 4).await;
        let network = Arc::new(LocalNetwork::new());
        let (_, node_a, _) = register_reference(&network, 1, 70).await;
        let node_b = register_mutated_worker(&network, 2, 69, Tamper::WrongRows).await;
        let (_, node_c, _) = register_reference(&network, 3, 64).await;
        let coordinator = coordinator(&network, 95, 100_000, 0);
        let payer = coordinator.node_id();
        let outcome = coordinator
            .chat(reference_request(hello(), 64, 4))
            .await
            .expect("spare ring succeeds");
        assert_eq!(outcome.output, expected_text);
        assert_eq!(outcome.stages.len(), 2);
        assert!(outcome.stages.iter().all(|stage| stage.node != node_b));
        assert_eq!(outcome.stages[0].node, node_a);
        assert_eq!(outcome.stages[1].node, node_c);
        assert_eq!(coordinator.balance(payer).expect("payer").spent, 32);
        assert_eq!(coordinator.balance(node_a).expect("a").earned, 16);
        assert_eq!(coordinator.balance(node_b).expect("b").earned, 0);
        assert_eq!(coordinator.balance(node_c).expect("c").earned, 16);
    }

    #[tokio::test]
    async fn transcript_link_break_is_trust_linkbroken() {
        let network = Arc::new(LocalNetwork::new());
        register_mutated_worker(&network, 1, 70, Tamper::MutateHidden).await;
        register_reference(&network, 2, 64).await;
        let coordinator = coordinator(&network, 95, 100_000, 0);
        let payer = coordinator.node_id();
        let error = coordinator
            .chat(reference_request(hello(), 64, 4))
            .await
            .expect_err("link broken");
        assert!(
            matches!(error, NodeError::Trust(TrustError::LinkBroken(1))),
            "got {error:?}"
        );
        assert_eq!(coordinator.balance(payer).expect("payer").spent, 0);
    }
}
