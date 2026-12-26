#![forbid(unsafe_code)]
//! Worker and coordinator orchestration for the fit-first whole-model path.
//!
//! Flow of one request:
//! 1. the coordinator reads node manifests from the [`Directory`];
//! 2. it finds a node that hosts the model and fits it (whole-model, best fit);
//! 3. it pre-authorizes the maximum cost against the client's credits;
//! 4. it calls the worker, retrying the next fitting node on transport errors;
//! 5. it verifies the receipt chain and binds the receipt to these exact
//!    messages, output, model digest, engine digest, and token count;
//! 6. it settles credits atomically and runs the audit lottery.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use tensornet_core::{
    ChatMessage, DeviceProfile, Digest, GenerateRequest, ModelProfile, NodeId, RECEIPT_SCHEMA_V1,
    ReceiptBody, RequestId, validate_messages, validate_model_id,
};
use tensornet_crypto::{Identity, SignedReceipt, digest, messages_digest, sign_receipt};
use tensornet_engine::shard::{
    DraftProposer, REFERENCE_MAX_SEQUENCE, REFERENCE_MODEL_ID, ShardEngine, reference_model,
    reference_tokenize,
};
use tensornet_engine::{Engine, Generation, mock_model};
use tensornet_ledger::{Account, Ledger, LedgerError};
use tensornet_net::shard::{ShardRequest, ShardResponse};
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, DeltaSender, Directory, InferRequest, InferResponse,
    MANIFEST_SCHEMA_V1, MAX_CONTEXT_TOKENS, MAX_OUTPUT_BYTES, ManifestError, ManifestSource,
    NetError, NodeManifest, NodeService, NodeTransport, STREAM_CHANNEL_CAPACITY,
    SignedNodeManifest, unix_ms_now,
};
use tensornet_sched::SchedError;
use tensornet_trust::{AuditSelector, TrustError, verify_chain};
use thiserror::Error;
use tokio::sync::mpsc;

pub use tensornet_audit::{
    AUDIT_RECORD_DOMAIN, AUDIT_RECORD_SCHEMA_V1, AUDIT_STORE_SCHEMA_V1, AuditError, AuditRecord,
    AuditReplayStatus, AuditStage, AuditStore, AuditStoreConfig, AuditStoreError, AuditTrace,
    DeterministicReplay, MAX_AUDIT_OUTPUT_BYTES, MAX_AUDIT_RING_BATCH_TOKENS,
    MAX_AUDIT_ROLLBACK_TOKENS, MAX_AUDIT_STAGES, MAX_AUDIT_STORE_BYTES,
    MAX_AUDIT_STORE_RECORD_BYTES, MAX_AUDIT_STORE_RECORDS, MAX_AUDIT_TRACE_FORWARD_ROWS,
    MAX_AUDIT_TRACE_OPS, MAX_AUDIT_WAL_BYTES, MAX_AUDIT_WAL_RECORD_BYTES, ReplayKind, ReplayReport,
    ReplayVerifier, RingTrace, RingTraceOp,
};
pub use tensornet_trust::{
    AuditSeed, AuditSeedSource, BEACON_DOMAIN, BEACON_SCHEMA_V1, BeaconEntry, DemoAuditSeedSource,
    LocalBeacon, SignedBeaconEntry,
};

pub use canary::{CANARY_CONTEXT_TOKENS, CANARY_MAX_TOKENS, CANARY_PROMPT, CanaryReport};

pub mod canary;
pub mod local;
pub mod ring;
pub mod shard;

#[cfg(test)]
mod audit_tests;

#[cfg(test)]
mod persistence_tests;

/// Maximum speculative draft tokens per ring round.
pub const MAX_SPECULATION_TOKENS: u32 = 16;

/// Errors from coordinator / worker orchestration.
#[derive(Debug, Error)]
pub enum NodeError {
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("model not hosted by any online node: {0}")]
    ModelNotHosted(String),
    #[error("conflicting digests advertised for model {0}")]
    ConflictingModelDigest(String),
    #[error("no placement: {0}")]
    NoPlacement(#[from] SchedError),
    #[error("insufficient credits: need {needed}, available {available}")]
    InsufficientCredits { available: u64, needed: u64 },
    #[error("no healthy node after {attempts} attempt(s): {last}")]
    NoHealthyNode { attempts: usize, last: String },
    #[error("engine offers no models")]
    NoModelsOffered,
    #[error("transport error: {0}")]
    Transport(#[from] NetError),
    #[error("ledger error: {0}")]
    Ledger(#[from] LedgerError),
    #[error("trust/verification error: {0}")]
    Trust(#[from] TrustError),
    #[error("audit failed: {0}")]
    Audit(#[from] AuditError),
    #[error("audit store failed: {0}")]
    AuditStore(String),
    #[error("receipt does not match response: {0}")]
    ReceiptMismatch(&'static str),
    #[error("ledger lock poisoned")]
    LedgerPoisoned,
    #[error("crypto failure: {0}")]
    Crypto(String),
    #[error("cost calculation overflow")]
    CostOverflow,
    #[error("invalid shard configuration: {0}")]
    ShardConfig(String),
    #[error("draft proposer failed: {0}")]
    Draft(String),
}

/// A node that answers inference requests with a signed receipt.
pub struct Worker {
    identity: Arc<Identity>,
    engine: Arc<dyn Engine>,
    device: DeviceProfile,
    shard_engine: Option<Arc<dyn ShardEngine>>,
    shard_sessions: Mutex<BTreeMap<shard::ShardSessionKey, Arc<shard::ShardWorkerSession>>>,
}

impl Worker {
    #[must_use]
    pub fn new(identity: Arc<Identity>, engine: Arc<dyn Engine>, device: DeviceProfile) -> Self {
        Self {
            identity,
            engine,
            device,
            shard_engine: None,
            shard_sessions: Mutex::new(BTreeMap::new()),
        }
    }

    /// Unsigned manifest body valid from `now_unix_ms` for the default TTL.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] if the advertised engine/device/validity
    /// fields are invalid (for example an engine offering no models).
    pub fn manifest_body_at(&self, now_unix_ms: u64) -> Result<NodeManifest, ManifestError> {
        let body = NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: self.identity.node_id(),
            device: self.device.clone(),
            models: self.engine.models(),
            engine_digest: self.engine.engine_digest(),
            issued_unix_ms: now_unix_ms,
            expires_unix_ms: now_unix_ms.saturating_add(DEFAULT_MANIFEST_TTL_MS),
        };
        body.validate()?;
        Ok(body)
    }

    /// Signs the worker manifest valid from `now_unix_ms` for the default TTL.
    ///
    /// # Errors
    ///
    /// Returns [`ManifestError`] if the manifest is invalid or signing fails.
    pub fn signed_manifest_at(
        &self,
        now_unix_ms: u64,
    ) -> Result<SignedNodeManifest, ManifestError> {
        SignedNodeManifest::sign(&self.identity, self.manifest_body_at(now_unix_ms)?)
    }

    /// Signs the worker manifest using the current wall-clock time.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::InvalidManifest`] if the clock or manifest fields
    /// are invalid.
    pub fn signed_manifest(&self) -> Result<SignedNodeManifest, NetError> {
        let now = unix_ms_now()?;
        Ok(self.signed_manifest_at(now)?)
    }

    fn prepare_request(
        &self,
        request: &InferRequest,
    ) -> Result<(ModelProfile, Digest, GenerateRequest), NetError> {
        validate_model_id(&request.model).map_err(|err| NetError::Handler(err.to_string()))?;
        let models = self.engine.models();
        let model = models
            .iter()
            .find(|model| model.id == request.model)
            .cloned()
            .ok_or_else(|| NetError::Handler(format!("model not offered: {}", request.model)))?;
        validate_messages(&request.messages).map_err(|err| NetError::Handler(err.to_string()))?;
        let input_digest = messages_digest(&request.messages)
            .map_err(|err| NetError::Handler(format!("input digest failed: {err}")))?;
        let generate_request = GenerateRequest {
            request_id: request.request_id.clone(),
            model: request.model.clone(),
            messages: request.messages.clone(),
            max_tokens: request.max_tokens,
            context_tokens: request.context_tokens,
        };
        Ok((model, input_digest, generate_request))
    }

    fn sign_response(
        &self,
        request: InferRequest,
        model: &ModelProfile,
        input_digest: Digest,
        generation: Generation,
    ) -> Result<InferResponse, NetError> {
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce)
            .map_err(|err| NetError::Handler(format!("OS random source unavailable: {err}")))?;
        let issued_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| NetError::Handler("system clock is before the unix epoch".to_owned()))?
            .as_millis();
        let issued_unix_ms = u64::try_from(issued_unix_ms).unwrap_or(u64::MAX);

        let body = ReceiptBody {
            schema: RECEIPT_SCHEMA_V1,
            request_id: request.request_id.clone(),
            chunk: 0,
            layer_lo: 0,
            layer_hi: model.layers,
            model_digest: model.digest,
            engine_digest: self.engine.engine_digest(),
            input_digest,
            output_digest: digest(generation.text.as_bytes()),
            accepted_tokens: generation.completion_tokens,
            nonce,
            issued_unix_ms,
        };
        let receipt = sign_receipt(&self.identity, body)
            .map_err(|err| NetError::Handler(format!("receipt signing failed: {err}")))?;
        Ok(InferResponse {
            request_id: request.request_id,
            output: generation.text,
            prompt_tokens: generation.prompt_tokens,
            completion_tokens: generation.completion_tokens,
            receipt,
        })
    }

    /// Serves one request and signs a receipt binding the work.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::Handler`] when the model id is malformed or the
    /// model is not offered, the engine rejects the request, the OS RNG or
    /// clock fails, or signing fails.
    pub async fn handle_infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        let (model, input_digest, generate_request) = self.prepare_request(&request)?;
        let generation = self
            .engine
            .generate(&generate_request)
            .await
            .map_err(|err| NetError::Handler(err.to_string()))?;
        self.sign_response(request, &model, input_digest, generation)
    }

    /// Serves one streaming request: forwards engine deltas to `deltas` and
    /// signs the same receipt as [`Self::handle_infer`] over the complete
    /// assembled output and final token counts.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::handle_infer`].
    pub async fn handle_infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        let (model, input_digest, generate_request) = self.prepare_request(&request)?;
        let generation = self
            .engine
            .generate_stream(&generate_request, deltas)
            .await
            .map_err(|err| NetError::Handler(err.to_string()))?;
        self.sign_response(request, &model, input_digest, generation)
    }
}

#[async_trait]
impl NodeService for Worker {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.handle_infer(request).await
    }

    async fn infer_stream(
        &self,
        request: InferRequest,
        deltas: DeltaSender,
    ) -> Result<InferResponse, NetError> {
        self.handle_infer_stream(request, deltas).await
    }

    async fn shard(&self, request: ShardRequest) -> Result<ShardResponse, NetError> {
        self.handle_shard(None, request).await
    }

    async fn shard_from(
        &self,
        caller: NodeId,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        self.handle_shard(Some(caller), request).await
    }
}

#[async_trait]
impl ManifestSource for Worker {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
        Ok(vec![self.signed_manifest()?])
    }
}

/// Request to the coordinator for one chat completion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// Coordinator's estimate of KV-cache tokens needed for the messages.
    pub context_tokens: u32,
    pub max_tokens: u32,
}

/// Verified outcome of one stage in a whole-model or ring completion.
#[derive(Clone, Debug)]
pub struct StageOutcome {
    pub node: NodeId,
    pub layer_lo: u32,
    pub layer_hi: u32,
    pub cost: u64,
    pub receipt: SignedReceipt,
}

/// Verified result of one chat completion.
#[derive(Clone, Debug)]
pub struct ChatOutcome {
    pub request_id: RequestId,
    pub node: NodeId,
    pub output: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Credits charged = `completion_tokens * model.layers`.
    pub cost: u64,
    pub receipt: SignedReceipt,
    pub audit_selected: bool,
    /// Per-stage receipts in layer order (one whole-model stage or ring stages).
    pub stages: Vec<StageOutcome>,
    /// Compute-replay audit status (separate from receipt binding).
    pub audit_replay: AuditReplayStatus,
    /// Audit evidence when replay was attempted for a selected or forced completion.
    pub audit_record: Option<AuditRecord>,
}

#[derive(Debug)]
enum PreparedPlacement {
    Whole {
        ranking: Vec<NodeId>,
    },
    Ring {
        candidates: Vec<(NodeId, DeviceProfile)>,
        context_tokens: u32,
    },
}

/// Fully validated, pre-authorized chat request ready for execution.
///
/// Built by [`Coordinator::prepare_chat`] without contacting any worker. It
/// pins the request id, verified model, placement, and verified manifests so
/// it can be executed non-streaming ([`Coordinator::chat_prepared`]) or
/// streaming ([`Coordinator::chat_prepared_stream`]).
#[derive(Debug)]
pub struct PreparedChat {
    request: ChatRequest,
    client: NodeId,
    model: ModelProfile,
    placement: PreparedPlacement,
    manifests: BTreeMap<NodeId, NodeManifest>,
    request_id: RequestId,
    infer_context_tokens: u32,
    ring_prompt_tokens: Option<u32>,
}

impl PreparedChat {
    /// Request id sent to workers and bound by the signed receipt.
    #[must_use]
    pub fn request_id(&self) -> &RequestId {
        &self.request_id
    }

    #[cfg(test)]
    fn whole_ranking(&self) -> &[NodeId] {
        match &self.placement {
            PreparedPlacement::Whole { ranking } => ranking,
            PreparedPlacement::Ring { .. } => panic!("expected whole placement"),
        }
    }

    fn infer_request(&self) -> InferRequest {
        InferRequest {
            request_id: self.request_id.clone(),
            model: self.model.id.clone(),
            messages: self.request.messages.clone(),
            max_tokens: self.request.max_tokens,
            context_tokens: self.infer_context_tokens,
        }
    }
}

struct FinishContext<'a> {
    client: NodeId,
    node: NodeId,
    model: &'a ModelProfile,
    request: &'a ChatRequest,
    manifest: &'a NodeManifest,
    infer_context_tokens: u32,
}

/// Client-side coordinator: placement, receipt verification, settlement.
pub struct Coordinator {
    identity: Arc<Identity>,
    directory: Arc<dyn Directory>,
    transport: Arc<dyn NodeTransport>,
    ledger: Mutex<Ledger>,
    audit: AuditSelector,
    audit_seed: Arc<dyn AuditSeedSource>,
    replay: Arc<dyn ReplayVerifier>,
    audit_store: Option<Mutex<AuditStore>>,
    max_attempts: usize,
    speculation_k: u32,
    draft: Option<Arc<dyn DraftProposer>>,
}

impl Coordinator {
    /// Builds a coordinator. When `starter_credit > 0` and the identity has
    /// not received a starter grant yet, it is granted once.
    ///
    /// # Errors
    ///
    /// Returns a ledger or trust error if setup fails.
    pub fn new(
        identity: Arc<Identity>,
        directory: Arc<dyn Directory>,
        transport: Arc<dyn NodeTransport>,
        mut ledger: Ledger,
        audit: AuditSelector,
        starter_credit: u64,
    ) -> Result<Self, NodeError> {
        if starter_credit > 0 {
            match ledger.grant_starter(identity.node_id(), starter_credit) {
                Ok(()) | Err(LedgerError::StarterAlreadyGranted(_)) => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(Self {
            identity,
            directory,
            transport,
            ledger: Mutex::new(ledger),
            audit,
            audit_seed: Arc::new(DemoAuditSeedSource),
            replay: Arc::new(DeterministicReplay),
            audit_store: None,
            max_attempts: 3,
            speculation_k: 0,
            draft: None,
        })
    }

    /// Configures the audit seed source (called after worker commitment).
    #[must_use]
    pub fn with_audit_seed_source(mut self, source: Arc<dyn AuditSeedSource>) -> Self {
        self.audit_seed = source;
        self
    }

    /// Configures the compute-replay verifier used for selected completions.
    #[must_use]
    pub fn with_replay_verifier(mut self, verifier: Arc<dyn ReplayVerifier>) -> Self {
        self.replay = verifier;
        self
    }

    /// Configures the durable audit record store.
    ///
    /// When configured, every validated audit record (verified, unavailable,
    /// or mismatch evidence, including forced canary probes) is appended before
    /// replay verification. A store failure rejects the completion without
    /// replay, slashing, or settlement.
    #[must_use]
    pub fn with_audit_store(mut self, store: AuditStore) -> Self {
        self.audit_store = Some(Mutex::new(store));
        self
    }

    /// Enables speculative drafting with `k` draft tokens per round.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::InvalidRequest`] unless `k` is in
    /// `1..=MAX_SPECULATION_TOKENS`.
    pub fn with_speculation(
        mut self,
        k: u32,
        draft: Arc<dyn DraftProposer>,
    ) -> Result<Self, NodeError> {
        if k == 0 || k > MAX_SPECULATION_TOKENS {
            return Err(NodeError::InvalidRequest(format!(
                "speculation k must be 1..={MAX_SPECULATION_TOKENS}, got {k}"
            )));
        }
        self.speculation_k = k;
        self.draft = Some(draft);
        Ok(self)
    }

    /// Client node id.
    #[must_use]
    pub fn node_id(&self) -> NodeId {
        self.identity.node_id()
    }

    /// Current account snapshot for `node`.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::LedgerPoisoned`] if the ledger mutex is poisoned.
    pub fn balance(&self, node: NodeId) -> Result<Account, NodeError> {
        self.ledger
            .lock()
            .map(|ledger| ledger.account(node))
            .map_err(|_| NodeError::LedgerPoisoned)
    }

    /// Lists models advertised by online nodes, sorted by id.
    ///
    /// # Errors
    ///
    /// Returns transport errors or [`NodeError::ConflictingModelDigest`].
    pub async fn models(&self) -> Result<Vec<ModelProfile>, NodeError> {
        let now = manifest_check_time()?;
        let view = self.directory.directory_view().await?;
        let manifests = view.verified_manifests_at(now);
        let canonical_mock = mock_model();
        let canonical_reference = reference_model();
        let mut unique: BTreeMap<String, ModelProfile> = BTreeMap::new();
        let mut conflicting_reserved: BTreeMap<String, Digest> = BTreeMap::new();
        for manifest in manifests {
            for model in manifest.models {
                let canonical = if model.id == canonical_mock.id {
                    Some(&canonical_mock)
                } else if model.id == canonical_reference.id {
                    Some(&canonical_reference)
                } else {
                    None
                };
                if let Some(canonical) = canonical
                    && &model != canonical
                {
                    if model.digest == canonical.digest {
                        continue;
                    }
                    if let Some(existing) = unique.get(&model.id)
                        && existing.digest != model.digest
                    {
                        return Err(NodeError::ConflictingModelDigest(model.id));
                    }
                    match conflicting_reserved.get(&model.id) {
                        Some(digest) if *digest != model.digest => {
                            return Err(NodeError::ConflictingModelDigest(model.id));
                        }
                        Some(_) => {}
                        None => {
                            conflicting_reserved.insert(model.id.clone(), model.digest);
                        }
                    }
                    continue;
                }
                let id = model.id.clone();
                if let Some(conflict) = conflicting_reserved.get(&id)
                    && *conflict != model.digest
                {
                    return Err(NodeError::ConflictingModelDigest(id));
                }
                if let Some(existing) = unique.get(&id) {
                    if existing.digest != model.digest {
                        return Err(NodeError::ConflictingModelDigest(id));
                    }
                } else {
                    unique.insert(id, model);
                }
            }
        }
        Ok(unique.into_values().collect())
    }

    /// Validates `request`, fetches and verifies directory manifests, selects
    /// placement, checks the client's credit pre-authorization, and ranks
    /// candidate nodes — all without contacting any worker.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid requests, missing or conflicting models,
    /// missing placement, insufficient credits, or directory/manifest
    /// failures.
    pub async fn prepare_chat(&self, request: ChatRequest) -> Result<PreparedChat, NodeError> {
        validate_messages(&request.messages)
            .map_err(|err| NodeError::InvalidRequest(err.to_string()))?;
        validate_model_id(&request.model)
            .map_err(|err| NodeError::InvalidRequest(err.to_string()))?;
        if request.max_tokens == 0 {
            return Err(NodeError::InvalidRequest(
                "max_tokens must be at least 1".to_owned(),
            ));
        }
        if request.context_tokens == 0 || request.context_tokens > MAX_CONTEXT_TOKENS {
            return Err(NodeError::InvalidRequest(format!(
                "context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {}",
                request.context_tokens
            )));
        }

        let now = manifest_check_time()?;
        let view = self.directory.directory_view().await?;
        let verified = view.verified_manifests_at(now);
        let Some(model) = find_unique_model(&verified, &request.model)? else {
            return Err(NodeError::ModelNotHosted(request.model.clone()));
        };
        let canonical_mock = mock_model();
        let canonical_reference = reference_model();
        if (model.id == canonical_mock.id && model != canonical_mock)
            || (model.id == canonical_reference.id && model != canonical_reference)
        {
            return Err(NodeError::InvalidRequest(format!(
                "model profile for reserved model id {} does not match the canonical profile",
                model.id
            )));
        }
        // Deduplicate duplicate manifests for one node deterministically:
        // newest `issued_unix_ms` wins; ties keep the first encountered, the
        // same rule the iroh directory client uses.
        let mut manifests: BTreeMap<NodeId, NodeManifest> = BTreeMap::new();
        for manifest in verified {
            let node_id = manifest.node_id;
            match manifests.get(&node_id) {
                Some(existing) if existing.issued_unix_ms >= manifest.issued_unix_ms => {}
                _ => {
                    manifests.insert(node_id, manifest);
                }
            }
        }
        let candidates: Vec<(NodeId, DeviceProfile)> = manifests
            .values()
            .filter(|manifest| {
                let reserved = model.id == canonical_mock.id || model.id == canonical_reference.id;
                manifest.models.iter().any(|candidate| {
                    if reserved {
                        candidate == &model
                    } else {
                        candidate.id == model.id && candidate.digest == model.digest
                    }
                })
            })
            .map(|manifest| (manifest.node_id, manifest.device.clone()))
            .collect();

        let client = self.identity.node_id();
        let max_cost = u64::from(model.layers)
            .checked_mul(u64::from(request.max_tokens))
            .ok_or(NodeError::CostOverflow)?;
        let available = self.balance(client)?.available();
        if available < max_cost {
            return Err(NodeError::InsufficientCredits {
                available,
                needed: max_cost,
            });
        }

        let is_reference =
            model.id == REFERENCE_MODEL_ID && model.digest == reference_model().digest;
        let (placement, infer_context_tokens, ring_prompt_tokens) = if is_reference {
            let prompt_tokens = reference_tokenize(&request.messages)
                .map_err(|err| NodeError::InvalidRequest(err.to_string()))?;
            let prompt_count = u32::try_from(prompt_tokens.len())
                .map_err(|_| NodeError::InvalidRequest("too many prompt tokens".to_owned()))?;
            let needed_u64 = u64::from(prompt_count) + u64::from(request.max_tokens);
            if needed_u64 > u64::from(REFERENCE_MAX_SEQUENCE) {
                return Err(NodeError::InvalidRequest(format!(
                    "reference shard sequence length {needed_u64} exceeds maximum {REFERENCE_MAX_SEQUENCE}"
                )));
            }
            let needed = u32::try_from(needed_u64)
                .map_err(|_| NodeError::InvalidRequest("sequence length overflow".to_owned()))?;
            let planning_context = request
                .context_tokens
                .max(needed)
                .min(REFERENCE_MAX_SEQUENCE);
            let ranking =
                tensornet_sched::rank_whole_model_candidates(&model, planning_context, &candidates);
            let placement = if ranking.is_empty() {
                let plan = tensornet_sched::plan_ring(
                    &model,
                    planning_context,
                    &candidates,
                    &BTreeSet::new(),
                )?;
                debug_assert!(!plan.stages.is_empty());
                PreparedPlacement::Ring {
                    candidates: candidates.clone(),
                    context_tokens: planning_context,
                }
            } else {
                PreparedPlacement::Whole { ranking }
            };
            (placement, planning_context, Some(prompt_count))
        } else {
            // Preserve the existing whole-model error for non-reference models.
            let _ =
                tensornet_sched::choose_whole_model(&model, request.context_tokens, &candidates)?;
            let ranking = tensornet_sched::rank_whole_model_candidates(
                &model,
                request.context_tokens,
                &candidates,
            );
            (
                PreparedPlacement::Whole { ranking },
                request.context_tokens,
                None,
            )
        };

        Ok(PreparedChat {
            request,
            client,
            model,
            placement,
            manifests,
            request_id: RequestId::new_random(),
            infer_context_tokens,
            ring_prompt_tokens,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn audit_completion(
        &self,
        request_id: &RequestId,
        receipts: &[SignedReceipt],
        costs: &[u64],
        force: bool,
        build_record: impl FnOnce(AuditSeed) -> AuditRecord,
    ) -> Result<(bool, AuditReplayStatus, Option<AuditRecord>), NodeError> {
        if !force && self.audit.rate_bps() == 0 {
            return Ok((false, AuditReplayStatus::NotSelected, None));
        }
        let seed = self.audit_seed.seed_for(request_id)?;
        seed.validate()?;
        let selected = self.audit.selects(&seed.value, receipts)?;
        if !selected && !force {
            return Ok((false, AuditReplayStatus::NotSelected, None));
        }
        let record = build_record(seed);
        record.validate().map_err(NodeError::Audit)?;
        if let Some(store) = &self.audit_store {
            let mut guard = store
                .lock()
                .map_err(|_| NodeError::AuditStore("audit store lock poisoned".to_owned()))?;
            guard
                .append(&record)
                .map_err(|err| NodeError::AuditStore(err.to_string()))?;
        }
        match self.replay.verify(&record).await {
            Ok(_) => Ok((selected, AuditReplayStatus::Verified, Some(record))),
            Err(err) if !force && err.is_unsupported() => {
                Ok((selected, AuditReplayStatus::Unavailable, Some(record)))
            }
            Err(err) => {
                if let Some((index, node)) = err.culprit() {
                    let bound = costs.get(index).copied().unwrap_or(0);
                    let mut ledger = self.ledger.lock().map_err(|_| NodeError::LedgerPoisoned)?;
                    let stake = ledger.account(node).stake_locked;
                    let amount = stake.min(bound);
                    if amount > 0 {
                        ledger.slash(node, amount)?;
                    }
                }
                Err(NodeError::Audit(err))
            }
        }
    }

    async fn chat_prepared_impl(
        &self,
        prepared: &PreparedChat,
        force_audit: bool,
    ) -> Result<ChatOutcome, NodeError> {
        let PreparedPlacement::Whole { ranking } = &prepared.placement else {
            return self.chat_ring_prepared(prepared, None, force_audit).await;
        };
        let mut last_error: Option<String> = None;
        let mut attempts = 0usize;
        for node in ranking.iter().take(self.max_attempts) {
            attempts += 1;
            match self.transport.infer(*node, prepared.infer_request()).await {
                Ok(response) => {
                    return self
                        .finish_for(prepared, *node, response, force_audit, None)
                        .await;
                }
                Err(err) => last_error = Some(err.to_string()),
            }
        }
        Err(NodeError::NoHealthyNode {
            attempts,
            last: last_error.unwrap_or_else(|| "no candidate nodes".to_owned()),
        })
    }

    /// Runs one chat completion end to end with receipt verification and
    /// credit settlement.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid requests, missing models, missing
    /// placement, insufficient credits, exhausted node attempts, or failed
    /// receipt verification.
    pub async fn chat(&self, request: ChatRequest) -> Result<ChatOutcome, NodeError> {
        let prepared = self.prepare_chat(request).await?;
        self.chat_prepared(&prepared).await
    }

    /// Executes a prepared chat non-streaming.
    ///
    /// Whole-model placement tries ranked candidates in order and verifies the
    /// single signed receipt. Ring placement opens every stage, chains
    /// prompt/token forwards, finalizes each stage into a signed receipt
    /// chain, verifies and settles every stage atomically, and runs chain
    /// audit selection; retryable stage failures exclude the failed (and
    /// unclosed) nodes and replan with a fresh prompt prefill up to
    /// `max_attempts`.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::NoHealthyNode`] when attempts are exhausted or a
    /// replan is impossible, [`NodeError::NoPlacement`] if initial ring
    /// planning fails, or verification/ledger/trust errors from a completed
    /// attempt.
    pub async fn chat_prepared(&self, prepared: &PreparedChat) -> Result<ChatOutcome, NodeError> {
        self.chat_prepared_impl(prepared, false).await
    }

    /// Runs one streaming chat completion end to end with receipt
    /// verification and credit settlement at completion.
    ///
    /// Deltas are forwarded to `deltas` as they arrive. The coordinator may
    /// try the next candidate only while no delta has been forwarded to the
    /// caller; once any delta reached the caller, a failure ends the request
    /// without fallback or settlement.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::prepare_chat`], plus
    /// [`NodeError::NoHealthyNode`] and `NodeError::Transport` with
    /// `"stream consumer disconnected"` when the caller dropped its delta
    /// receiver (no settlement occurs).
    pub async fn chat_stream(
        &self,
        request: ChatRequest,
        deltas: DeltaSender,
    ) -> Result<ChatOutcome, NodeError> {
        let prepared = self.prepare_chat(request).await?;
        self.chat_prepared_stream(&prepared, deltas).await
    }

    /// Executes a prepared chat while forwarding text deltas.
    ///
    /// Whole-model placement behaves as before: retries ranked candidates
    /// before any delta, verifies the single terminal receipt, and settles.
    /// Ring placement opens/prefills stages; delta emission starts with the
    /// first generated token, and every shard RPC is raced against receiver
    /// closure. Retryable stage failures before any emitted delta exclude the
    /// failed/unclosed nodes and replan; failures after a delta end with
    /// `NodeError::NoHealthyNode` without retry or settlement. Receipt-chain
    /// verification, per-stage batch settlement, and chain audit selection
    /// happen only after all stage finalize receipts arrive.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::chat_prepared`], plus
    /// `NodeError::Transport` with `"stream consumer disconnected"` when the
    /// caller dropped its delta receiver (after cleanup, with no settlement).
    /// Forwarded deltas must assemble to the final signed output; a mismatch
    /// or oversized stream fails verification without settlement.
    pub async fn chat_prepared_stream(
        &self,
        prepared: &PreparedChat,
        deltas: DeltaSender,
    ) -> Result<ChatOutcome, NodeError> {
        let PreparedPlacement::Whole { ranking } = &prepared.placement else {
            return self.chat_ring_prepared(prepared, Some(deltas), false).await;
        };
        let mut last_error: Option<String> = None;
        let mut attempts = 0usize;
        for node in ranking.iter().take(self.max_attempts) {
            attempts += 1;
            let (attempt_tx, mut attempt_rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
            let emitted = Arc::new(AtomicBool::new(false));
            let mut forwarder = tokio::spawn({
                let caller_deltas = deltas.clone();
                let emitted = Arc::clone(&emitted);
                async move {
                    let mut assembled = String::new();
                    loop {
                        let next = tokio::select! {
                            biased;
                            () = caller_deltas.closed() => {
                                return Err(ForwardFailure::ConsumerClosed);
                            }
                            delta = attempt_rx.recv() => delta,
                        };
                        let Some(delta) = next else {
                            break;
                        };
                        if delta.is_empty() {
                            continue;
                        }
                        let total = assembled
                            .len()
                            .checked_add(delta.len())
                            .ok_or(ForwardFailure::TooLong)?;
                        if total > MAX_OUTPUT_BYTES {
                            return Err(ForwardFailure::TooLong);
                        }
                        assembled.push_str(&delta);
                        emitted.store(true, Ordering::SeqCst);
                        if caller_deltas.send(delta).await.is_err() {
                            return Err(ForwardFailure::ConsumerClosed);
                        }
                    }
                    if caller_deltas.is_closed() {
                        return Err(ForwardFailure::ConsumerClosed);
                    }
                    Ok(assembled)
                }
            });
            let mut attempt_future =
                self.transport
                    .infer_stream(*node, prepared.infer_request(), attempt_tx);
            enum OutcomeRace {
                Closed,
                Forwarded(Result<Result<String, ForwardFailure>, tokio::task::JoinError>),
                Outcome(Box<Result<InferResponse, NetError>>),
            }
            let raced = tokio::select! {
                biased;
                () = deltas.closed() => OutcomeRace::Closed,
                forward_result = &mut forwarder => OutcomeRace::Forwarded(forward_result),
                outcome_result = &mut attempt_future => OutcomeRace::Outcome(Box::new(outcome_result)),
            };
            let (outcome, assembled) = match raced {
                OutcomeRace::Closed => {
                    // The caller went away before the transport returned:
                    // drop the attempt future (cancelling transports that
                    // observe cancellation / drop) and let the forwarder
                    // observe caller closure.
                    let _ = forwarder.await;
                    return Err(consumer_disconnected());
                }
                OutcomeRace::Forwarded(forward_result) => {
                    let forward_result = forward_result.map_err(|err| {
                        NodeError::Transport(NetError::Transport(format!(
                            "stream forwarder task failed: {err}"
                        )))
                    })?;
                    match forward_result {
                        Err(failure) => return Err(forward_failure_error(failure)),
                        Ok(assembled) => (attempt_future.await, Ok(assembled)),
                    }
                }
                OutcomeRace::Outcome(outcome) => {
                    let assembled = forwarder.await.map_err(|err| {
                        NodeError::Transport(NetError::Transport(format!(
                            "stream forwarder task failed: {err}"
                        )))
                    })?;
                    (*outcome, assembled)
                }
            };
            if deltas.is_closed() {
                return Err(consumer_disconnected());
            }
            let assembled = assembled.map_err(forward_failure_error)?;
            match outcome {
                Ok(response) => {
                    if assembled != response.output {
                        return Err(NodeError::ReceiptMismatch(
                            "streamed chunks do not match final output",
                        ));
                    }
                    return self
                        .finish_for(prepared, *node, response, false, Some(&deltas))
                        .await;
                }
                Err(err) => {
                    if emitted.load(Ordering::SeqCst) {
                        return Err(NodeError::NoHealthyNode {
                            attempts,
                            last: err.to_string(),
                        });
                    }
                    last_error = Some(err.to_string());
                }
            }
        }
        Err(NodeError::NoHealthyNode {
            attempts,
            last: last_error.unwrap_or_else(|| "no candidate nodes".to_owned()),
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn finish_for(
        &self,
        prepared: &PreparedChat,
        node: NodeId,
        response: InferResponse,
        force_audit: bool,
        deltas: Option<&DeltaSender>,
    ) -> Result<ChatOutcome, NodeError> {
        let manifest = prepared
            .manifests
            .get(&node)
            .ok_or(NodeError::ReceiptMismatch(
                "selected node vanished from directory",
            ))?;
        let context = FinishContext {
            client: prepared.client,
            node,
            model: &prepared.model,
            request: &prepared.request,
            manifest,
            infer_context_tokens: prepared.infer_context_tokens,
        };
        self.finish_request(
            &context,
            prepared.request_id.clone(),
            response,
            force_audit,
            deltas,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn finish_request(
        &self,
        context: &FinishContext<'_>,
        request_id: RequestId,
        response: InferResponse,
        force_audit: bool,
        deltas: Option<&DeltaSender>,
    ) -> Result<ChatOutcome, NodeError> {
        let FinishContext {
            client,
            node,
            model,
            request,
            manifest,
            infer_context_tokens,
        } = context;
        if response.request_id != request_id {
            return Err(NodeError::ReceiptMismatch("response request id mismatch"));
        }
        if response.receipt.signer != *node {
            return Err(NodeError::ReceiptMismatch(
                "receipt signer is not the selected node",
            ));
        }
        verify_chain(
            &request_id,
            std::slice::from_ref(&response.receipt),
            Some(model.layers),
        )?;
        let body = &response.receipt.body;
        if body.model_digest != model.digest {
            return Err(NodeError::ReceiptMismatch("model digest mismatch"));
        }
        if body.engine_digest != manifest.engine_digest {
            return Err(NodeError::ReceiptMismatch("engine digest mismatch"));
        }
        let expected_input =
            messages_digest(&request.messages).map_err(|err| NodeError::Crypto(err.to_string()))?;
        if body.input_digest != expected_input {
            return Err(NodeError::ReceiptMismatch("input digest mismatch"));
        }
        if body.output_digest != digest(response.output.as_bytes()) {
            return Err(NodeError::ReceiptMismatch("output digest mismatch"));
        }
        if body.accepted_tokens != response.completion_tokens {
            return Err(NodeError::ReceiptMismatch("accepted token count mismatch"));
        }
        // Never settle more than the client pre-authorized: the coordinator
        // only checked available credits against max_tokens * layers.
        if response.completion_tokens > request.max_tokens {
            return Err(NodeError::ReceiptMismatch(
                "completion tokens exceed max_tokens",
            ));
        }
        if response.output.len() > MAX_OUTPUT_BYTES {
            return Err(NodeError::ReceiptMismatch("output exceeds maximum size"));
        }

        let cost = u64::from(response.completion_tokens)
            .checked_mul(u64::from(model.layers))
            .ok_or(NodeError::CostOverflow)?;
        let (audit_selected, audit_replay, audit_record) = guard_stream_audit(
            deltas,
            self.audit_completion(
                &request_id,
                std::slice::from_ref(&response.receipt),
                &[cost],
                force_audit,
                |seed| AuditRecord {
                    schema: AUDIT_RECORD_SCHEMA_V1,
                    request_id: request_id.clone(),
                    model: (*model).clone(),
                    messages: request.messages.clone(),
                    context_tokens: *infer_context_tokens,
                    max_tokens: request.max_tokens,
                    output: response.output.clone(),
                    prompt_tokens: response.prompt_tokens,
                    completion_tokens: response.completion_tokens,
                    cost,
                    stages: vec![AuditStage {
                        node: *node,
                        layer_lo: 0,
                        layer_hi: model.layers,
                        cost,
                        receipt: response.receipt.clone(),
                    }],
                    trace: AuditTrace::Whole,
                    seed,
                },
            ),
        )
        .await?;
        if let Some(deltas) = deltas
            && deltas.is_closed()
        {
            return Err(consumer_disconnected());
        }
        // A verified empty completion is valid and free: nothing to settle.
        if cost > 0 {
            let mut ledger = self.ledger.lock().map_err(|_| NodeError::LedgerPoisoned)?;
            ledger.settle_work(*client, *node, cost)?;
        }
        let stage = StageOutcome {
            node: *node,
            layer_lo: 0,
            layer_hi: model.layers,
            cost,
            receipt: response.receipt.clone(),
        };
        Ok(ChatOutcome {
            request_id,
            node: *node,
            output: response.output,
            prompt_tokens: response.prompt_tokens,
            completion_tokens: response.completion_tokens,
            cost,
            receipt: response.receipt,
            audit_selected,
            stages: vec![stage],
            audit_replay,
            audit_record,
        })
    }
}

enum ForwardFailure {
    ConsumerClosed,
    TooLong,
}

fn consumer_disconnected() -> NodeError {
    NodeError::Transport(NetError::Transport(
        "stream consumer disconnected".to_owned(),
    ))
}

pub(crate) async fn guard_stream_audit<F, T>(
    deltas: Option<&DeltaSender>,
    audit: F,
) -> Result<T, NodeError>
where
    F: Future<Output = Result<T, NodeError>>,
{
    match deltas {
        Some(deltas) => {
            tokio::select! {
                biased;
                () = deltas.closed() => Err(consumer_disconnected()),
                result = audit => result,
            }
        }
        None => audit.await,
    }
}

fn forward_failure_error(failure: ForwardFailure) -> NodeError {
    match failure {
        ForwardFailure::ConsumerClosed => consumer_disconnected(),
        ForwardFailure::TooLong => {
            NodeError::ReceiptMismatch("streamed output exceeds maximum size")
        }
    }
}

fn manifest_check_time() -> Result<u64, NodeError> {
    unix_ms_now().map_err(|err| NodeError::Transport(NetError::InvalidManifest(err)))
}

fn find_unique_model(
    manifests: &[NodeManifest],
    model_id: &str,
) -> Result<Option<ModelProfile>, NodeError> {
    let canonical_mock = mock_model();
    let canonical_reference = reference_model();
    let canonical = if model_id == canonical_mock.id {
        Some(canonical_mock)
    } else if model_id == canonical_reference.id {
        Some(canonical_reference)
    } else {
        None
    };
    let mut selected: Option<ModelProfile> = None;
    let mut saw_non_canonical = false;
    let mut conflicting_digest: Option<Digest> = None;
    for manifest in manifests {
        for model in &manifest.models {
            if model.id != model_id {
                continue;
            }
            if let Some(canonical) = &canonical
                && model != canonical
            {
                if model.digest == canonical.digest {
                    saw_non_canonical = true;
                    continue;
                }
                if let Some(existing) = &selected
                    && existing.digest != model.digest
                {
                    return Err(NodeError::ConflictingModelDigest(model.id.clone()));
                }
                if let Some(existing) = conflicting_digest
                    && existing != model.digest
                {
                    return Err(NodeError::ConflictingModelDigest(model.id.clone()));
                }
                conflicting_digest = Some(model.digest);
                continue;
            }
            if let Some(existing) = conflicting_digest
                && existing != model.digest
            {
                return Err(NodeError::ConflictingModelDigest(model.id.clone()));
            }
            match &selected {
                Some(existing) if existing.digest != model.digest => {
                    return Err(NodeError::ConflictingModelDigest(model.id.clone()));
                }
                Some(_) => {}
                None => selected = Some(model.clone()),
            }
        }
    }
    if selected.is_none() && saw_non_canonical {
        return Err(NodeError::InvalidRequest(format!(
            "model profile for reserved model id {model_id} does not match the canonical profile"
        )));
    }
    if selected.is_none() && conflicting_digest.is_some() {
        return Err(NodeError::InvalidRequest(format!(
            "model profile for reserved model id {model_id} does not match the canonical profile"
        )));
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use tensornet_core::{DeviceKind, Digest, RequestId};
    use tensornet_engine::{DELTA_CHANNEL_CAPACITY, MOCK_MAX_TOKENS, MockEngine};
    use tensornet_net::{
        DeltaSender, DirectoryView, InferRequest, LocalNetwork, NetError, NodeService,
        NodeTransport, REVOCATION_SCHEMA_V1, Revocation, RevocationReason, STREAM_CHANNEL_CAPACITY,
        SignedRevocation,
    };
    use tensornet_trust::verify_chain;
    use tokio::sync::{Notify, mpsc};

    use crate::local::build_local_swarm;

    fn request(max_tokens: u32) -> ChatRequest {
        ChatRequest {
            model: "mock-tiny".to_owned(),
            messages: vec![ChatMessage::new("user", "hello tensornet")],
            context_tokens: 32,
            max_tokens,
        }
    }

    fn signed_manifest_for(
        identity: &Identity,
        device: DeviceProfile,
        model: ModelProfile,
        engine_digest: Digest,
        issued_unix_ms: u64,
        expires_unix_ms: u64,
    ) -> SignedNodeManifest {
        let body = NodeManifest {
            schema: MANIFEST_SCHEMA_V1,
            node_id: identity.node_id(),
            device,
            models: vec![model],
            engine_digest,
            issued_unix_ms,
            expires_unix_ms,
        };
        SignedNodeManifest::sign(identity, body).expect("sign test manifest")
    }

    fn signed_now(
        identity: &Identity,
        device: DeviceProfile,
        model: ModelProfile,
        engine_digest: Digest,
    ) -> SignedNodeManifest {
        let now = unix_ms_now().expect("clock");
        signed_manifest_for(
            identity,
            device,
            model,
            engine_digest,
            now,
            now + DEFAULT_MANIFEST_TTL_MS,
        )
    }

    #[tokio::test]
    async fn worker_manifest_source_returns_current_valid_manifest() {
        let identity = Arc::new(Identity::from_seed([111u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Worker::new(
            Arc::clone(&identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        );
        let manifests = ManifestSource::manifests(&worker)
            .await
            .expect("manifest source");
        assert_eq!(manifests.len(), 1);
        let now = unix_ms_now().expect("clock");
        manifests[0].verify_at(now).expect("manifest verifies");
        assert_eq!(manifests[0].manifest.node_id, identity.node_id());
        assert!(
            manifests[0]
                .manifest
                .models
                .iter()
                .any(|model| model.id == "mock-tiny")
        );
    }

    #[tokio::test]
    async fn demo_swarm_runs_end_to_end_with_credits_and_receipt() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let outcome = swarm.coordinator.chat(request(24)).await.expect("chat");

        assert_eq!(outcome.node, swarm.worker_id);
        assert!(!outcome.output.is_empty());
        assert_eq!(outcome.completion_tokens, 24);
        assert_eq!(outcome.cost, 288);
        assert!(!outcome.audit_selected);
        verify_chain(
            &outcome.request_id,
            std::slice::from_ref(&outcome.receipt),
            Some(12),
        )
        .expect("receipt verifies");
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            100_000 - 288
        );
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.worker_id)
                .expect("balance")
                .earned,
            288
        );
    }

    #[tokio::test]
    async fn audit_selector_always_selects_at_full_rate() {
        let swarm = build_local_swarm(100_000, 10_000)
            .await
            .expect("build swarm");
        let outcome = swarm.coordinator.chat(request(8)).await.expect("chat");
        assert!(outcome.audit_selected);
        assert_eq!(outcome.cost, 96);
    }

    #[tokio::test]
    async fn insufficient_credits_is_rejected_before_generation() {
        let swarm = build_local_swarm(10, 0).await.expect("build swarm");
        let error = swarm
            .coordinator
            .chat(request(32))
            .await
            .expect_err("must fail");
        assert!(matches!(
            error,
            NodeError::InsufficientCredits {
                available: 10,
                needed: 384
            }
        ));
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            10
        );
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.worker_id)
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn invalid_requests_are_rejected() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let mut empty_messages = request(8);
        empty_messages.messages.clear();
        assert!(matches!(
            swarm.coordinator.chat(empty_messages).await,
            Err(NodeError::InvalidRequest(_))
        ));
        let blank_content = ChatRequest {
            messages: vec![ChatMessage::new("user", "   ")],
            ..request(8)
        };
        assert!(matches!(
            swarm.coordinator.chat(blank_content).await,
            Err(NodeError::InvalidRequest(_))
        ));
        assert!(matches!(
            swarm.coordinator.chat(request(0)).await,
            Err(NodeError::InvalidRequest(_))
        ));
        let bad_model = ChatRequest {
            model: "bad id".to_owned(),
            ..request(8)
        };
        assert!(matches!(
            swarm.coordinator.chat(bad_model).await,
            Err(NodeError::InvalidRequest(_))
        ));
        let missing = ChatRequest {
            model: "nope".to_owned(),
            ..request(8)
        };
        assert!(matches!(
            swarm.coordinator.chat(missing).await,
            Err(NodeError::ModelNotHosted(model)) if model == "nope"
        ));
    }

    #[tokio::test]
    async fn models_lists_mock_tiny() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let models = swarm.coordinator.models().await.expect("models");
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "mock-tiny");
    }

    #[tokio::test]
    async fn oversized_max_tokens_yields_no_healthy_node() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let error = swarm
            .coordinator
            .chat(request(MOCK_MAX_TOKENS + 1))
            .await
            .expect_err("must fail");
        assert!(matches!(
            error,
            NodeError::NoHealthyNode { attempts: 1, .. }
        ));
        // Credits must be untouched after a failed attempt.
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            100_000
        );
    }

    struct TamperingService {
        inner: Arc<Worker>,
    }

    #[async_trait]
    impl NodeService for TamperingService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let mut response = self.inner.handle_infer(request).await?;
            response.output.push_str(" tampered");
            Ok(response)
        }
    }

    struct FailingService;

    #[async_trait]
    impl NodeService for FailingService {
        async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
            Err(NetError::Handler("synthetic node failure".to_owned()))
        }
    }

    #[tokio::test]
    async fn tampered_output_is_caught_and_not_settled() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([21u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::AppleSilicon,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        network
            .register(
                worker.signed_manifest().expect("signed manifest"),
                Arc::new(TamperingService {
                    inner: Arc::clone(&worker),
                }),
            )
            .await
            .expect("register");

        let client = Arc::new(Identity::from_seed([22u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");

        let error = coordinator
            .chat(request(8))
            .await
            .expect_err("tamper must be caught");
        assert!(matches!(
            error,
            NodeError::ReceiptMismatch("output digest mismatch")
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn failing_node_falls_back_to_next_candidate() {
        let network = Arc::new(LocalNetwork::new());
        let failing_id = Arc::new(Identity::from_seed([31u8; 32]));
        let good_id = Arc::new(Identity::from_seed([32u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());

        // Failing node advertises LESS usable memory, so best-fit ranking
        // selects it first; its handler fails and the coordinator must retry.
        let failing_worker = Worker::new(
            Arc::clone(&failing_id),
            Arc::clone(&engine),
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_536,
                reserve_mb: 512,
            },
        );
        let failing_manifest = failing_worker.signed_manifest().expect("signed manifest");
        network
            .register(failing_manifest, Arc::new(FailingService))
            .await
            .expect("register failing");

        let good_worker = Arc::new(Worker::new(
            Arc::clone(&good_id),
            engine,
            DeviceProfile {
                kind: DeviceKind::AppleSilicon,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        network
            .register(
                good_worker.signed_manifest().expect("signed manifest"),
                good_worker,
            )
            .await
            .expect("register good");

        let client = Arc::new(Identity::from_seed([33u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");

        let outcome = coordinator
            .chat(request(8))
            .await
            .expect("fallback succeeds");
        assert_eq!(outcome.node, good_id.node_id());
        assert_eq!(outcome.cost, 96);
        assert_eq!(
            coordinator
                .balance(good_id.node_id())
                .expect("balance")
                .earned,
            96
        );
        assert_eq!(
            coordinator
                .balance(failing_id.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    /// Signs a receipt claiming more output tokens than the request allowed.
    struct OverbillingService {
        identity: Identity,
        model: ModelProfile,
        engine_digest: tensornet_core::Digest,
    }

    #[async_trait]
    impl NodeService for OverbillingService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let output = "overbilled".to_owned();
            let completion_tokens = request.max_tokens + 50;
            let receipt = sign_receipt(
                &self.identity,
                ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id: request.request_id.clone(),
                    chunk: 0,
                    layer_lo: 0,
                    layer_hi: self.model.layers,
                    model_digest: self.model.digest,
                    engine_digest: self.engine_digest,
                    input_digest: messages_digest(&request.messages).expect("digest"),
                    output_digest: digest(output.as_bytes()),
                    accepted_tokens: completion_tokens,
                    nonce: [7u8; 16],
                    issued_unix_ms: 1,
                },
            )
            .map_err(|err| NetError::Handler(err.to_string()))?;
            Ok(InferResponse {
                request_id: request.request_id,
                output,
                prompt_tokens: 1,
                completion_tokens,
                receipt,
            })
        }
    }

    #[tokio::test]
    async fn overbilling_attempt_is_rejected_and_not_settled() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([61u8; 32]));
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let manifest = signed_now(
            &identity,
            DeviceProfile {
                kind: DeviceKind::Gpu,
                memory_mb: 16_384,
                reserve_mb: 2_048,
            },
            model.clone(),
            engine.engine_digest(),
        );
        network
            .register(
                manifest,
                Arc::new(OverbillingService {
                    identity: (*identity).clone(),
                    model: model.clone(),
                    engine_digest: engine.engine_digest(),
                }),
            )
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([62u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");

        let error = coordinator.chat(request(8)).await.expect_err("must reject");
        assert!(matches!(
            error,
            NodeError::ReceiptMismatch("completion tokens exceed max_tokens")
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    /// Returns a correctly signed receipt for an empty, zero-token completion.
    struct ZeroTokenService {
        identity: Identity,
        model: ModelProfile,
        engine_digest: tensornet_core::Digest,
    }

    #[async_trait]
    impl NodeService for ZeroTokenService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            let output = String::new();
            let receipt = sign_receipt(
                &self.identity,
                ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id: request.request_id.clone(),
                    chunk: 0,
                    layer_lo: 0,
                    layer_hi: self.model.layers,
                    model_digest: self.model.digest,
                    engine_digest: self.engine_digest,
                    input_digest: messages_digest(&request.messages).expect("digest"),
                    output_digest: digest(output.as_bytes()),
                    accepted_tokens: 0,
                    nonce: [8u8; 16],
                    issued_unix_ms: 1,
                },
            )
            .map_err(|err| NetError::Handler(err.to_string()))?;
            Ok(InferResponse {
                request_id: request.request_id,
                output,
                prompt_tokens: 1,
                completion_tokens: 0,
                receipt,
            })
        }
    }

    #[tokio::test]
    async fn verified_zero_token_completion_is_free_and_settles_nothing() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([81u8; 32]));
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let manifest = signed_now(
            &identity,
            DeviceProfile {
                kind: DeviceKind::Gpu,
                memory_mb: 16_384,
                reserve_mb: 2_048,
            },
            model.clone(),
            engine.engine_digest(),
        );
        network
            .register(
                manifest,
                Arc::new(ZeroTokenService {
                    identity: (*identity).clone(),
                    model,
                    engine_digest: engine.engine_digest(),
                }),
            )
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([82u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100,
        )
        .expect("coordinator");
        let outcome = coordinator.chat(request(8)).await.expect("chat");
        assert_eq!(outcome.output, "");
        assert_eq!(outcome.completion_tokens, 0);
        assert_eq!(outcome.cost, 0);
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100
        );
        assert_eq!(
            coordinator
                .balance(identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    /// Registers a valid-looking node whose handler returns a receipt signed
    /// by a different identity than the node id it advertised.
    struct WrongSignerService {
        inner: Arc<Worker>,
    }

    #[async_trait]
    impl NodeService for WrongSignerService {
        async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
            self.inner.handle_infer(request).await
        }
    }

    #[tokio::test]
    async fn receipt_signed_by_wrong_node_is_rejected() {
        let network = Arc::new(LocalNetwork::new());
        let advertised = Arc::new(Identity::from_seed([71u8; 32]));
        let signer = Arc::new(Identity::from_seed([72u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let signer_worker = Arc::new(Worker::new(
            Arc::clone(&signer),
            Arc::clone(&engine),
            DeviceProfile {
                kind: DeviceKind::Gpu,
                memory_mb: 16_384,
                reserve_mb: 2_048,
            },
        ));
        let now = unix_ms_now().expect("clock");
        let mut manifest = signer_worker.manifest_body_at(now).expect("manifest body");
        manifest.node_id = advertised.node_id();
        let manifest =
            SignedNodeManifest::sign(&advertised, manifest).expect("sign advertised manifest");
        network
            .register(
                manifest,
                Arc::new(WrongSignerService {
                    inner: signer_worker,
                }),
            )
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([73u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let error = coordinator.chat(request(8)).await.expect_err("must reject");
        assert!(matches!(
            error,
            NodeError::ReceiptMismatch("receipt signer is not the selected node")
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(signer.node_id())
                .expect("balance")
                .earned,
            0
        );
        let _ = advertised;
    }

    #[tokio::test]
    async fn conflicting_model_digests_are_rejected() {
        let network = Arc::new(LocalNetwork::new());
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        for seed in [41u8, 42u8] {
            let identity = Arc::new(Identity::from_seed([seed; 32]));
            let worker = Arc::new(Worker::new(
                Arc::clone(&identity),
                Arc::clone(&engine),
                DeviceProfile {
                    kind: DeviceKind::Gpu,
                    memory_mb: 16_384,
                    reserve_mb: 2_048,
                },
            ));
            let now = unix_ms_now().expect("clock");
            let mut manifest = worker.manifest_body_at(now).expect("manifest body");
            if seed == 42 {
                manifest.models[0].digest[0] ^= 0xff;
            }
            let manifest = SignedNodeManifest::sign(&identity, manifest).expect("sign manifest");
            network.register(manifest, worker).await.expect("register");
        }
        let client = Arc::new(Identity::from_seed([43u8; 32]));
        let coordinator = Coordinator::new(
            client,
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        assert!(matches!(
            coordinator.models().await,
            Err(NodeError::ConflictingModelDigest(model)) if model == "mock-tiny"
        ));
        assert!(matches!(
            coordinator.chat(request(8)).await,
            Err(NodeError::ConflictingModelDigest(_))
        ));
    }

    struct StaticDirectory {
        manifests: Vec<SignedNodeManifest>,
    }

    #[async_trait]
    impl Directory for StaticDirectory {
        async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
            Ok(self.manifests.clone())
        }
    }

    #[tokio::test]
    async fn malicious_directory_entries_are_filtered_before_selection() {
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let device = DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 4_096,
            reserve_mb: 1_024,
        };
        let engine_digest = engine.engine_digest();
        let now = unix_ms_now().expect("clock");

        let good_id = Identity::from_seed([101u8; 32]);
        let bad_id = Identity::from_seed([102u8; 32]);
        let expired_id = Identity::from_seed([103u8; 32]);
        let future_id = Identity::from_seed([104u8; 32]);

        let valid = signed_now(&good_id, device.clone(), model.clone(), engine_digest);

        // Tampered after signing; claims the same model id with a different digest.
        let mut tampered = signed_now(&bad_id, device.clone(), model.clone(), engine_digest);
        tampered.manifest.models[0].digest[0] ^= 0xff;

        let expired = signed_manifest_for(
            &expired_id,
            device.clone(),
            model.clone(),
            engine_digest,
            now - 10_000,
            now - 5_000,
        );
        let future_issued = now + tensornet_net::MAX_MANIFEST_CLOCK_SKEW_MS + 60_000;
        let future = signed_manifest_for(
            &future_id,
            device.clone(),
            model.clone(),
            engine_digest,
            future_issued,
            future_issued + 60_000,
        );

        // View verification keeps only the valid entry.
        let kept = DirectoryView {
            manifests: vec![
                valid.clone(),
                tampered.clone(),
                expired.clone(),
                future.clone(),
            ],
            revocations: vec![],
        }
        .verified_manifests_at(now);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].node_id, good_id.node_id());

        // A tampered conflicting entry must not poison the model list.
        let client = Arc::new(Identity::from_seed([105u8; 32]));
        let directory = Arc::new(StaticDirectory {
            manifests: vec![valid, tampered.clone(), expired.clone(), future],
        });
        let network = Arc::new(LocalNetwork::new());
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            directory,
            network.clone(),
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let models = coordinator.models().await.expect("valid manifest wins");
        assert_eq!(models, vec![model.clone()]);
        assert_eq!(models[0].digest, model.digest);

        // With only invalid entries there is no model and chat refuses locally.
        let invalid_directory = Arc::new(StaticDirectory {
            manifests: vec![tampered, expired],
        });
        let coordinator = Coordinator::new(
            client,
            invalid_directory,
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        assert!(coordinator.models().await.expect("models").is_empty());
        assert!(matches!(
            coordinator.chat(request(8)).await,
            Err(NodeError::ModelNotHosted(model)) if model == "mock-tiny"
        ));
    }

    #[test]
    fn worker_rejects_unoffered_model() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let identity = Arc::new(Identity::from_seed([51u8; 32]));
            let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
            let worker = Worker::new(
                identity,
                engine,
                DeviceProfile {
                    kind: DeviceKind::Cpu,
                    memory_mb: 1_024,
                    reserve_mb: 256,
                },
            );
            let error = worker
                .handle_infer(InferRequest {
                    request_id: RequestId::parse("req-x").expect("valid id"),
                    model: "missing".to_owned(),
                    messages: vec![ChatMessage::new("user", "hi")],
                    max_tokens: 4,
                    context_tokens: 4,
                })
                .await
                .expect_err("must reject");
            assert!(matches!(error, NetError::Handler(message) if message.contains("missing")));

            let error = worker
                .handle_infer(InferRequest {
                    request_id: RequestId::parse("req-y").expect("valid id"),
                    model: "bad id".to_owned(),
                    messages: vec![ChatMessage::new("user", "hi")],
                    max_tokens: 4,
                    context_tokens: 4,
                })
                .await
                .expect_err("must reject malformed model id");
            assert!(matches!(error, NetError::Handler(message) if message.contains("model id")));
        });
    }

    fn collector_channel(capacity: usize) -> (DeltaSender, tokio::task::JoinHandle<Vec<String>>) {
        let (tx, mut rx) = mpsc::channel::<String>(capacity);
        let handle = tokio::spawn(async move {
            let mut deltas = Vec::new();
            while let Some(delta) = rx.recv().await {
                assert!(!delta.is_empty());
                deltas.push(delta);
            }
            deltas
        });
        (tx, handle)
    }

    #[tokio::test]
    async fn worker_stream_forwards_deltas_and_signs_receipt_over_final_output() {
        let identity = Arc::new(Identity::from_seed([110u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Worker::new(
            Arc::clone(&identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        );
        let infer_request = InferRequest {
            request_id: RequestId::parse("req-stream").expect("valid id"),
            model: "mock-tiny".to_owned(),
            messages: vec![ChatMessage::new("user", "hello tensornet")],
            max_tokens: 12,
            context_tokens: 32,
        };
        let (tx, collect) = collector_channel(DELTA_CHANNEL_CAPACITY);
        let response = worker
            .handle_infer_stream(infer_request.clone(), tx)
            .await
            .expect("stream");
        let deltas = collect.await.expect("collect");
        assert!(deltas.len() > 1, "expected token deltas, got {deltas:?}");
        assert_eq!(deltas.concat(), response.output);
        assert_eq!(response.completion_tokens, 12);
        verify_chain(
            &response.request_id,
            std::slice::from_ref(&response.receipt),
            Some(12),
        )
        .expect("receipt chain verifies");
        let body = &response.receipt.body;
        assert_eq!(body.output_digest, digest(response.output.as_bytes()));
        assert_eq!(body.accepted_tokens, response.completion_tokens);
        assert_eq!(
            body.input_digest,
            messages_digest(&infer_request.messages).expect("input digest")
        );
        assert_eq!(
            body.model_digest,
            worker.signed_manifest().expect("manifest").manifest.models[0].digest
        );
    }

    #[tokio::test]
    async fn coordinator_chat_stream_settles_only_after_verified_completion() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let prepared = swarm
            .coordinator
            .prepare_chat(request(24))
            .await
            .expect("prepare");
        let request_id = prepared.request_id().clone();
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            100_000,
            "prepare_chat must not settle or pre-charge"
        );
        let (tx, collect) = collector_channel(DELTA_CHANNEL_CAPACITY);
        let outcome = swarm
            .coordinator
            .chat_prepared_stream(&prepared, tx)
            .await
            .expect("stream chat");
        let deltas = collect.await.expect("collect");
        assert_eq!(outcome.request_id, request_id);
        assert_eq!(deltas.concat(), outcome.output);
        assert!(deltas.len() > 1, "mock engine should stream per word");
        assert_eq!(outcome.node, swarm.worker_id);
        assert_eq!(outcome.completion_tokens, 24);
        assert_eq!(outcome.cost, 288);
        verify_chain(
            &outcome.request_id,
            std::slice::from_ref(&outcome.receipt),
            Some(12),
        )
        .expect("receipt verifies");
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            100_000 - 288
        );
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.worker_id)
                .expect("balance")
                .earned,
            288
        );

        // chat_prepared remains the non-streaming execution path.
        let prepared = swarm
            .coordinator
            .prepare_chat(request(8))
            .await
            .expect("prepare second");
        let outcome = swarm
            .coordinator
            .chat_prepared(&prepared)
            .await
            .expect("prepared non-stream chat");
        assert_eq!(outcome.request_id, *prepared.request_id());
        assert_eq!(outcome.cost, 96);
    }

    struct PanickingTransport;

    #[async_trait]
    impl NodeTransport for PanickingTransport {
        async fn infer(
            &self,
            _node: NodeId,
            _request: InferRequest,
        ) -> Result<InferResponse, NetError> {
            panic!("prepare_chat must not call transport.infer");
        }

        async fn infer_stream(
            &self,
            _node: NodeId,
            _request: InferRequest,
            _deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            panic!("prepare_chat must not call transport.infer_stream");
        }
    }

    #[tokio::test]
    async fn prepare_chat_runs_preflight_without_worker_rpc() {
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let worker_identity = Identity::from_seed([120u8; 32]);
        let manifest = signed_now(
            &worker_identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
            model,
            engine.engine_digest(),
        );
        let directory = Arc::new(StaticDirectory {
            manifests: vec![manifest],
        });
        let client = Arc::new(Identity::from_seed([121u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            directory,
            Arc::new(PanickingTransport),
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");

        let prepared = coordinator
            .prepare_chat(request(8))
            .await
            .expect("prepare without transport");
        assert!(!prepared.request_id().as_str().is_empty());
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );

        let mut empty_messages = request(8);
        empty_messages.messages.clear();
        assert!(matches!(
            coordinator.prepare_chat(empty_messages).await,
            Err(NodeError::InvalidRequest(_))
        ));
        assert!(matches!(
            coordinator.prepare_chat(request(0)).await,
            Err(NodeError::InvalidRequest(_))
        ));
        let missing = ChatRequest {
            model: "nope".to_owned(),
            ..request(8)
        };
        assert!(matches!(
            coordinator.prepare_chat(missing).await,
            Err(NodeError::ModelNotHosted(model)) if model == "nope"
        ));

        let poor_swarm = build_local_swarm(10, 0).await.expect("build swarm");
        assert!(matches!(
            poor_swarm.coordinator.prepare_chat(request(32)).await,
            Err(NodeError::InsufficientCredits {
                available: 10,
                needed: 384
            })
        ));
        assert_eq!(
            poor_swarm
                .coordinator
                .balance(poor_swarm.client_id)
                .expect("balance")
                .available(),
            10
        );
    }

    struct EmitThenFailService;

    #[async_trait]
    impl NodeService for EmitThenFailService {
        async fn infer(&self, _request: InferRequest) -> Result<InferResponse, NetError> {
            Err(NetError::Handler("synthetic mid-stream failure".to_owned()))
        }

        async fn infer_stream(
            &self,
            _request: InferRequest,
            deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            let _ = deltas.send("partial".to_owned()).await;
            Err(NetError::Handler("synthetic mid-stream failure".to_owned()))
        }
    }

    #[tokio::test]
    async fn stream_falls_back_before_any_delta_but_not_after_emitting() {
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let model = engine.models()[0].clone();
        let good_identity = Arc::new(Identity::from_seed([132u8; 32]));
        let good_worker = Arc::new(Worker::new(
            Arc::clone(&good_identity),
            Arc::clone(&engine),
            DeviceProfile {
                kind: DeviceKind::AppleSilicon,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        let good_manifest = good_worker.signed_manifest().expect("good manifest");

        // (a) Zero-delta failure on the first-ranked node falls back.
        let failing_identity = Arc::new(Identity::from_seed([131u8; 32]));
        let failing_manifest = signed_now(
            &failing_identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_536,
                reserve_mb: 512,
            },
            model.clone(),
            engine.engine_digest(),
        );
        let network = Arc::new(LocalNetwork::new());
        network
            .register(failing_manifest, Arc::new(FailingService))
            .await
            .expect("register failing");
        network
            .register(good_manifest.clone(), good_worker.clone())
            .await
            .expect("register good");
        let client = Arc::new(Identity::from_seed([133u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let (tx, collect) = collector_channel(DELTA_CHANNEL_CAPACITY);
        let outcome = coordinator
            .chat_stream(request(8), tx)
            .await
            .expect("fallback before delta succeeds");
        let deltas = collect.await.expect("collect");
        assert_eq!(outcome.node, good_identity.node_id());
        assert_eq!(deltas.concat(), outcome.output);
        assert_eq!(outcome.cost, 96);
        assert_eq!(
            coordinator
                .balance(good_identity.node_id())
                .expect("balance")
                .earned,
            96
        );
        assert_eq!(
            coordinator
                .balance(failing_identity.node_id())
                .expect("balance")
                .earned,
            0
        );

        // (b) A failure after a forwarded delta must not fall back or settle.
        let network = Arc::new(LocalNetwork::new());
        let emitter_identity = Arc::new(Identity::from_seed([141u8; 32]));
        let emitter_manifest = signed_now(
            &emitter_identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_536,
                reserve_mb: 512,
            },
            model,
            engine.engine_digest(),
        );
        network
            .register(emitter_manifest, Arc::new(EmitThenFailService))
            .await
            .expect("register emitter");
        network
            .register(good_manifest, good_worker)
            .await
            .expect("register good again");
        let client = Arc::new(Identity::from_seed([142u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let (tx, collect) = collector_channel(DELTA_CHANNEL_CAPACITY);
        let error = coordinator
            .chat_stream(request(8), tx)
            .await
            .expect_err("mid-stream failure must not fall back");
        let deltas = collect.await.expect("collect");
        assert_eq!(deltas, vec!["partial".to_owned()]);
        assert!(
            matches!(error, NodeError::NoHealthyNode { attempts: 1, ref last } if last.contains("synthetic mid-stream failure")),
            "got {error:?}"
        );
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(emitter_identity.node_id())
                .expect("balance")
                .earned,
            0
        );
        assert_eq!(
            coordinator
                .balance(good_identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn stream_verification_failure_after_deltas_does_not_settle() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([151u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::AppleSilicon,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
        ));
        network
            .register(
                worker.signed_manifest().expect("signed manifest"),
                Arc::new(TamperingService {
                    inner: Arc::clone(&worker),
                }),
            )
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([152u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let (tx, collect) = collector_channel(DELTA_CHANNEL_CAPACITY);
        let error = coordinator
            .chat_stream(request(8), tx)
            .await
            .expect_err("tampered stream must be rejected");
        let deltas = collect.await.expect("collect");
        assert_eq!(deltas.len(), 1);
        assert!(deltas[0].ends_with(" tampered"), "got {deltas:?}");
        assert!(matches!(
            error,
            NodeError::ReceiptMismatch("output digest mismatch")
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn stream_consumer_disconnect_cancels_and_suppresses_settlement() {
        let swarm = build_local_swarm(100_000, 0).await.expect("build swarm");
        let coordinator = Arc::clone(&swarm.coordinator);
        let (tx, mut rx) = mpsc::channel::<String>(1);
        let task = tokio::spawn(async move { coordinator.chat_stream(request(24), tx).await });
        let first = rx.recv().await.expect("first delta");
        assert!(!first.is_empty());
        drop(rx);
        let error = task
            .await
            .expect("join")
            .expect_err("disconnected stream must fail");
        assert!(
            matches!(
                error,
                NodeError::Transport(NetError::Transport(ref message))
                    if message.contains("stream consumer disconnected")
            ),
            "got {error:?}"
        );
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.client_id)
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            swarm
                .coordinator
                .balance(swarm.worker_id)
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn stream_zero_token_completion_is_free_and_settles_nothing() {
        let network = Arc::new(LocalNetwork::new());
        let identity = Arc::new(Identity::from_seed([161u8; 32]));
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let manifest = signed_now(
            &identity,
            DeviceProfile {
                kind: DeviceKind::Gpu,
                memory_mb: 16_384,
                reserve_mb: 2_048,
            },
            model.clone(),
            engine.engine_digest(),
        );
        network
            .register(
                manifest,
                Arc::new(ZeroTokenService {
                    identity: (*identity).clone(),
                    model,
                    engine_digest: engine.engine_digest(),
                }),
            )
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([162u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network,
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100,
        )
        .expect("coordinator");
        let (tx, collect) = collector_channel(STREAM_CHANNEL_CAPACITY);
        let outcome = coordinator
            .chat_stream(request(8), tx)
            .await
            .expect("zero-token stream");
        let deltas = collect.await.expect("collect");
        assert!(deltas.is_empty());
        assert_eq!(outcome.output, "");
        assert_eq!(outcome.completion_tokens, 0);
        assert_eq!(outcome.cost, 0);
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100
        );
        assert_eq!(
            coordinator
                .balance(identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    struct PendingTransport {
        entered: Arc<Notify>,
    }

    #[async_trait]
    impl NodeTransport for PendingTransport {
        async fn infer(
            &self,
            _node: NodeId,
            _request: InferRequest,
        ) -> Result<InferResponse, NetError> {
            panic!("streaming path must not call infer");
        }

        async fn infer_stream(
            &self,
            _node: NodeId,
            _request: InferRequest,
            _deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            self.entered.notify_one();
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            Err(NetError::Transport(
                "pending transport timed out".to_owned(),
            ))
        }
    }

    #[tokio::test]
    async fn stream_consumer_disconnect_before_first_delta_cancels_and_suppresses_settlement() {
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let worker_identity = Identity::from_seed([171u8; 32]);
        let manifest = signed_now(
            &worker_identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
            model,
            engine.engine_digest(),
        );
        let directory = Arc::new(StaticDirectory {
            manifests: vec![manifest],
        });
        let entered = Arc::new(Notify::new());
        let client = Arc::new(Identity::from_seed([172u8; 32]));
        let coordinator = Arc::new(
            Coordinator::new(
                Arc::clone(&client),
                directory,
                Arc::new(PendingTransport {
                    entered: Arc::clone(&entered),
                }),
                Ledger::new(),
                AuditSelector::new(0).expect("selector"),
                100_000,
            )
            .expect("coordinator"),
        );
        let (tx, rx) = mpsc::channel::<String>(STREAM_CHANNEL_CAPACITY);
        let task = tokio::spawn({
            let coordinator = Arc::clone(&coordinator);
            async move { coordinator.chat_stream(request(8), tx).await }
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), entered.notified())
            .await
            .expect("transport entered");
        drop(rx);
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), task)
            .await
            .expect("cancellation must not wait for the pending transport")
            .expect("join");
        let error = result.expect_err("disconnected caller must fail");
        assert!(
            matches!(
                error,
                NodeError::Transport(NetError::Transport(ref message))
                    if message.contains("stream consumer disconnected")
            ),
            "got {error:?}"
        );
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(worker_identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    struct MismatchTransport {
        inner: Arc<Worker>,
    }

    #[async_trait]
    impl NodeTransport for MismatchTransport {
        async fn infer(
            &self,
            _node: NodeId,
            request: InferRequest,
        ) -> Result<InferResponse, NetError> {
            self.inner.handle_infer(request).await
        }

        async fn infer_stream(
            &self,
            _node: NodeId,
            request: InferRequest,
            deltas: DeltaSender,
        ) -> Result<InferResponse, NetError> {
            let response = self.inner.handle_infer(request).await?;
            if deltas.send("not the output".to_owned()).await.is_err() {
                return Err(NetError::Transport(
                    "stream consumer disconnected".to_owned(),
                ));
            }
            Ok(response)
        }
    }

    #[tokio::test]
    async fn stream_mismatched_deltas_are_rejected_without_settlement() {
        let worker_identity = Arc::new(Identity::from_seed([173u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&worker_identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        ));
        let manifest = worker.signed_manifest().expect("manifest");
        let directory = Arc::new(StaticDirectory {
            manifests: vec![manifest],
        });
        let client = Arc::new(Identity::from_seed([174u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            directory,
            Arc::new(MismatchTransport { inner: worker }),
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        let (tx, collect) = collector_channel(STREAM_CHANNEL_CAPACITY);
        let error = coordinator
            .chat_stream(request(8), tx)
            .await
            .expect_err("mismatched chunks must fail");
        let deltas = collect.await.expect("collect");
        assert_eq!(deltas, vec!["not the output".to_owned()]);
        assert!(matches!(
            error,
            NodeError::ReceiptMismatch("streamed chunks do not match final output")
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(worker_identity.node_id())
                .expect("balance")
                .earned,
            0
        );
    }

    #[tokio::test]
    async fn duplicate_manifests_for_one_node_keep_newest_issue_deterministically() {
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let identity = Identity::from_seed([175u8; 32]);
        let now = unix_ms_now().expect("clock");
        let older = signed_manifest_for(
            &identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 1_536,
                reserve_mb: 512,
            },
            model.clone(),
            engine.engine_digest(),
            now - 1_000,
            now + 60_000,
        );
        let newer = signed_manifest_for(
            &identity,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 8_192,
                reserve_mb: 2_048,
            },
            model,
            engine.engine_digest(),
            now,
            now + 60_000,
        );
        for manifests in [
            vec![older.clone(), newer.clone()],
            vec![newer.clone(), older.clone()],
        ] {
            let directory = Arc::new(StaticDirectory { manifests });
            let client = Arc::new(Identity::from_seed([176u8; 32]));
            let coordinator = Coordinator::new(
                Arc::clone(&client),
                directory,
                Arc::new(PanickingTransport),
                Ledger::new(),
                AuditSelector::new(0).expect("selector"),
                100_000,
            )
            .expect("coordinator");
            let prepared = coordinator.prepare_chat(request(8)).await.expect("prepare");
            assert_eq!(prepared.whole_ranking(), vec![identity.node_id()]);
            let manifest = prepared
                .manifests
                .get(&identity.node_id())
                .expect("manifest");
            assert_eq!(manifest.issued_unix_ms, now);
            assert_eq!(manifest.device.memory_mb, 8_192);
        }
    }

    fn self_revocation(
        identity: &Identity,
        issued_unix_ms: u64,
        reason: RevocationReason,
    ) -> SignedRevocation {
        SignedRevocation::sign(
            identity,
            Revocation {
                schema: REVOCATION_SCHEMA_V1,
                node_id: identity.node_id(),
                issued_unix_ms,
                reason,
            },
        )
        .expect("sign revocation")
    }

    #[tokio::test]
    async fn revoked_local_node_is_excluded_from_models_and_chat() {
        let network = Arc::new(LocalNetwork::new());
        let worker_identity = Arc::new(Identity::from_seed([181u8; 32]));
        let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
        let worker = Arc::new(Worker::new(
            Arc::clone(&worker_identity),
            engine,
            DeviceProfile {
                kind: DeviceKind::Cpu,
                memory_mb: 4_096,
                reserve_mb: 1_024,
            },
        ));
        network
            .register(worker.signed_manifest().expect("manifest"), worker)
            .await
            .expect("register");
        let client = Arc::new(Identity::from_seed([182u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            network.clone(),
            network.clone(),
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        assert_eq!(coordinator.models().await.expect("models").len(), 1);

        let now = unix_ms_now().expect("clock");
        network
            .revoke(self_revocation(
                &worker_identity,
                now,
                RevocationReason::Compromised,
            ))
            .await
            .expect("revoke");
        assert!(coordinator.models().await.expect("models").is_empty());
        let error = coordinator
            .chat(request(8))
            .await
            .expect_err("revoked host must not be chosen");
        assert!(matches!(
            error,
            NodeError::ModelNotHosted(ref model) if model == "mock-tiny"
        ));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        assert_eq!(
            coordinator
                .balance(worker_identity.node_id())
                .expect("balance")
                .earned,
            0
        );
        // Direct loopback inference is also rejected.
        let direct = network
            .infer(
                worker_identity.node_id(),
                InferRequest {
                    request_id: RequestId::new_random(),
                    model: "mock-tiny".to_owned(),
                    messages: vec![ChatMessage::new("user", "hi")],
                    max_tokens: 4,
                    context_tokens: 32,
                },
            )
            .await
            .expect_err("revoked node must reject direct inference");
        assert!(
            matches!(direct, NetError::Handler(ref message) if message.contains("revoked")),
            "got {direct:?}"
        );
    }

    struct ViewDirectory {
        view: DirectoryView,
    }

    #[async_trait]
    impl Directory for ViewDirectory {
        async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError> {
            Ok(self.view.manifests.clone())
        }

        async fn directory_view(&self) -> Result<DirectoryView, NetError> {
            Ok(self.view.clone())
        }
    }

    #[tokio::test]
    async fn directory_view_revocation_excludes_manifest_and_ignores_invalid_revocation() {
        let engine = MockEngine::new();
        let model = engine.models()[0].clone();
        let engine_digest = engine.engine_digest();
        let device = DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 4_096,
            reserve_mb: 1_024,
        };
        let now = unix_ms_now().expect("clock");
        let revoked_identity = Identity::from_seed([183u8; 32]);
        let good_identity = Identity::from_seed([184u8; 32]);
        let revoked_manifest = signed_now(
            &revoked_identity,
            device.clone(),
            model.clone(),
            engine_digest,
        );
        let good_manifest = signed_now(&good_identity, device, model, engine_digest);
        let mut tampered_revocation =
            self_revocation(&good_identity, now, RevocationReason::Retired);
        tampered_revocation.signature[0] ^= 0xff;
        let view = DirectoryView {
            manifests: vec![revoked_manifest, good_manifest],
            revocations: vec![
                self_revocation(&revoked_identity, now, RevocationReason::Retired),
                tampered_revocation,
            ],
        };
        let directory = Arc::new(ViewDirectory { view: view.clone() });
        let client = Arc::new(Identity::from_seed([185u8; 32]));
        let coordinator = Coordinator::new(
            Arc::clone(&client),
            directory,
            Arc::new(PanickingTransport),
            Ledger::new(),
            AuditSelector::new(0).expect("selector"),
            100_000,
        )
        .expect("coordinator");
        assert_eq!(coordinator.models().await.expect("models").len(), 1);
        let prepared = coordinator
            .prepare_chat(request(8))
            .await
            .expect("prepare with good node");
        assert_eq!(prepared.whole_ranking(), vec![good_identity.node_id()]);
        assert!(!prepared.manifests.contains_key(&revoked_identity.node_id()));
        assert_eq!(
            coordinator
                .balance(client.node_id())
                .expect("balance")
                .available(),
            100_000
        );
        // The revoked manifest remains hidden even if a directory still lists
        // it alongside the revocation.
        assert_eq!(view.verified_manifests_at(now).len(), 1);
    }
}
