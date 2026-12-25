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

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use tensornet_core::{
    ChatMessage, DeviceProfile, GenerateRequest, ModelProfile, NodeId, RECEIPT_SCHEMA_V1,
    ReceiptBody, RequestId, validate_messages, validate_model_id,
};
use tensornet_crypto::{Identity, SignedReceipt, digest, messages_digest, sign_receipt};
use tensornet_engine::Engine;
use tensornet_ledger::{Account, Ledger, LedgerError};
use tensornet_net::{
    DEFAULT_MANIFEST_TTL_MS, Directory, InferRequest, InferResponse, MANIFEST_SCHEMA_V1,
    ManifestError, ManifestSource, NetError, NodeManifest, NodeService, NodeTransport,
    SignedNodeManifest, unix_ms_now,
};
use tensornet_sched::SchedError;
use tensornet_trust::{AuditSelector, TrustError, audit_seed_for, verify_chain};
use thiserror::Error;

pub mod local;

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
    #[error("receipt does not match response: {0}")]
    ReceiptMismatch(&'static str),
    #[error("ledger lock poisoned")]
    LedgerPoisoned,
    #[error("crypto failure: {0}")]
    Crypto(String),
    #[error("cost calculation overflow")]
    CostOverflow,
}

/// A node that answers inference requests with a signed receipt.
pub struct Worker {
    identity: Arc<Identity>,
    engine: Arc<dyn Engine>,
    device: DeviceProfile,
}

impl Worker {
    #[must_use]
    pub fn new(identity: Arc<Identity>, engine: Arc<dyn Engine>, device: DeviceProfile) -> Self {
        Self {
            identity,
            engine,
            device,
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

    /// Serves one request and signs a receipt binding the work.
    ///
    /// # Errors
    ///
    /// Returns [`NetError::Handler`] when the model id is malformed or the
    /// model is not offered, the engine rejects the request, the OS RNG or
    /// clock fails, or signing fails.
    pub async fn handle_infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        validate_model_id(&request.model).map_err(|err| NetError::Handler(err.to_string()))?;
        let models = self.engine.models();
        let model = models
            .iter()
            .find(|model| model.id == request.model)
            .ok_or_else(|| NetError::Handler(format!("model not offered: {}", request.model)))?;
        validate_messages(&request.messages).map_err(|err| NetError::Handler(err.to_string()))?;
        let input_digest = messages_digest(&request.messages)
            .map_err(|err| NetError::Handler(format!("input digest failed: {err}")))?;
        let generation = self
            .engine
            .generate(&GenerateRequest {
                request_id: request.request_id.clone(),
                model: request.model.clone(),
                messages: request.messages.clone(),
                max_tokens: request.max_tokens,
                context_tokens: request.context_tokens,
            })
            .await
            .map_err(|err| NetError::Handler(err.to_string()))?;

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
}

#[async_trait]
impl NodeService for Worker {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.handle_infer(request).await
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
}

struct FinishContext<'a> {
    client: NodeId,
    node: NodeId,
    model: &'a ModelProfile,
    request: &'a ChatRequest,
    manifest: &'a NodeManifest,
}

/// Client-side coordinator: placement, receipt verification, settlement.
pub struct Coordinator {
    identity: Arc<Identity>,
    directory: Arc<dyn Directory>,
    transport: Arc<dyn NodeTransport>,
    ledger: Mutex<Ledger>,
    audit: AuditSelector,
    max_attempts: usize,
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
            max_attempts: 3,
        })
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
        let signed = self.directory.manifests().await?;
        let manifests = verified_manifests_at(signed, now);
        let mut unique: BTreeMap<String, ModelProfile> = BTreeMap::new();
        for manifest in manifests {
            for model in manifest.models {
                let id = model.id.clone();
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

    /// Runs one chat completion end to end with receipt verification and
    /// credit settlement.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid requests, missing models, missing
    /// placement, insufficient credits, exhausted node attempts, or failed
    /// receipt verification.
    pub async fn chat(&self, request: ChatRequest) -> Result<ChatOutcome, NodeError> {
        validate_messages(&request.messages)
            .map_err(|err| NodeError::InvalidRequest(err.to_string()))?;
        validate_model_id(&request.model)
            .map_err(|err| NodeError::InvalidRequest(err.to_string()))?;
        if request.max_tokens == 0 {
            return Err(NodeError::InvalidRequest(
                "max_tokens must be at least 1".to_owned(),
            ));
        }

        let now = manifest_check_time()?;
        let signed = self.directory.manifests().await?;
        let manifests = verified_manifests_at(signed, now);
        let Some(model) = find_unique_model(&manifests, &request.model)? else {
            return Err(NodeError::ModelNotHosted(request.model.clone()));
        };
        let candidates: Vec<(NodeId, DeviceProfile)> = manifests
            .iter()
            .filter(|manifest| {
                manifest
                    .models
                    .iter()
                    .any(|candidate| candidate.id == model.id && candidate.digest == model.digest)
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

        // Calls choose first so an empty ranking produces the detailed
        // InsufficientMemory error from the scheduler.
        let _ = tensornet_sched::choose_whole_model(&model, request.context_tokens, &candidates)?;
        let ranking = tensornet_sched::rank_whole_model_candidates(
            &model,
            request.context_tokens,
            &candidates,
        );

        let request_id = RequestId::new_random();
        let mut last_error: Option<String> = None;
        let mut attempts = 0usize;
        for node in ranking.into_iter().take(self.max_attempts) {
            attempts += 1;
            let infer_request = InferRequest {
                request_id: request_id.clone(),
                model: model.id.clone(),
                messages: request.messages.clone(),
                max_tokens: request.max_tokens,
                context_tokens: request.context_tokens,
            };
            match self.transport.infer(node, infer_request).await {
                Ok(response) => {
                    let manifest = manifests
                        .iter()
                        .find(|manifest| manifest.node_id == node)
                        .ok_or(NodeError::ReceiptMismatch(
                            "selected node vanished from directory",
                        ))?;
                    let context = FinishContext {
                        client,
                        node,
                        model: &model,
                        request: &request,
                        manifest,
                    };
                    return self.finish_request(&context, request_id, response);
                }
                Err(err) => last_error = Some(err.to_string()),
            }
        }
        Err(NodeError::NoHealthyNode {
            attempts,
            last: last_error.unwrap_or_else(|| "no candidate nodes".to_owned()),
        })
    }

    fn finish_request(
        &self,
        context: &FinishContext<'_>,
        request_id: RequestId,
        response: InferResponse,
    ) -> Result<ChatOutcome, NodeError> {
        let FinishContext {
            client,
            node,
            model,
            request,
            manifest,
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

        let cost = u64::from(response.completion_tokens)
            .checked_mul(u64::from(model.layers))
            .ok_or(NodeError::CostOverflow)?;
        // A verified empty completion is valid and free: nothing to settle.
        if cost > 0 {
            let mut ledger = self.ledger.lock().map_err(|_| NodeError::LedgerPoisoned)?;
            ledger.settle_work(*client, *node, cost)?;
        }
        let audit_selected = self
            .audit
            .is_selected(&audit_seed_for(&request_id), &response.receipt)?;
        Ok(ChatOutcome {
            request_id,
            node: *node,
            output: response.output,
            prompt_tokens: response.prompt_tokens,
            completion_tokens: response.completion_tokens,
            cost,
            receipt: response.receipt,
            audit_selected,
        })
    }
}

fn manifest_check_time() -> Result<u64, NodeError> {
    unix_ms_now().map_err(|err| NodeError::Transport(NetError::InvalidManifest(err)))
}

/// Keeps only signed manifests whose structure, validity window, and
/// signature verify at `now_unix_ms`. Invalid entries from a directory are
/// ignored so they cannot poison placement or produce bogus digest conflicts.
fn verified_manifests_at(signed: Vec<SignedNodeManifest>, now_unix_ms: u64) -> Vec<NodeManifest> {
    signed
        .into_iter()
        .filter_map(|signed| signed.verify_at(now_unix_ms).ok().map(|()| signed.manifest))
        .collect()
}

fn find_unique_model(
    manifests: &[NodeManifest],
    model_id: &str,
) -> Result<Option<ModelProfile>, NodeError> {
    let mut selected: Option<ModelProfile> = None;
    for manifest in manifests {
        for model in &manifest.models {
            if model.id != model_id {
                continue;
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
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use tensornet_core::{DeviceKind, Digest, RequestId};
    use tensornet_engine::{MOCK_MAX_TOKENS, MockEngine};
    use tensornet_net::{InferRequest, LocalNetwork, NetError, NodeService};
    use tensornet_trust::verify_chain;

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

        // Pure filtering helper keeps only the valid entry.
        let kept = verified_manifests_at(
            vec![
                valid.clone(),
                tampered.clone(),
                expired.clone(),
                future.clone(),
            ],
            now,
        );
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
}
