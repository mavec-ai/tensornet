//! M6-A coordinator audit-gating, replay, slashing and canary tests (Task 3+4).

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use async_trait::async_trait;
use tensornet_core::{
    ActivationEncoding, ActivationTensor, DeviceKind, Digest, GenerateRequest, ModelProfile,
    ReceiptBody, ShardForwardOutput,
};
use tensornet_crypto::{Identity, SignedReceipt, digest, messages_digest, sign_receipt};
use tensornet_engine::shard::{
    DraftProposer, REFERENCE_MODEL_ID, REFERENCE_VOCAB, ReferenceShardEngine, ShardCloseRequest,
    ShardEngine as ShardEngineTrait, ShardEngineError, ShardForwardRequest, ShardOpenConfig,
    ShardRollbackRequest, reference_continue_tokens, reference_greedy_tokens, reference_model,
};
use tensornet_engine::{Engine, EngineError, Generation, MOCK_MAX_TOKENS, MockEngine, mock_model};
use tensornet_ledger::{JournalEntry, Ledger};
use tensornet_net::{
    InferRequest, InferResponse, LocalNetwork, MAX_CONTEXT_TOKENS, MAX_OUTPUT_BYTES, NetError,
    NodeService, NodeTransport,
};
use tensornet_trust::{
    AuditSeed, AuditSeedSource, BEACON_SCHEMA_V1, BeaconEntry, LocalBeacon, SignedBeaconEntry,
    TrustError, audit_seed_for,
};
use tokio::sync::{Barrier, Notify, mpsc};

use crate::local::build_local_swarm;

fn device(usable_mb: u64) -> DeviceProfile {
    DeviceProfile {
        kind: DeviceKind::Cpu,
        memory_mb: usable_mb + 1_000,
        reserve_mb: 1_000,
    }
}

fn mock_request(max_tokens: u32) -> ChatRequest {
    ChatRequest {
        model: "mock-tiny".to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 16,
        max_tokens,
    }
}

fn reference_request(max_tokens: u32) -> ChatRequest {
    ChatRequest {
        model: REFERENCE_MODEL_ID.to_owned(),
        messages: vec![ChatMessage::new("user", "hello tensornet")],
        context_tokens: 64,
        max_tokens,
    }
}

fn stake_ledger(worker: NodeId, starter: u64, stake: u64) -> Ledger {
    let mut ledger = Ledger::new();
    ledger
        .grant_starter(worker, starter)
        .expect("worker starter");
    ledger.lock_stake(worker, stake).expect("worker stake");
    ledger
}

fn coordinator_on(
    network: &Arc<LocalNetwork>,
    client_seed: u8,
    ledger: Ledger,
    audit_bps: u16,
    starter: u64,
) -> Coordinator {
    Coordinator::new(
        Arc::new(Identity::from_seed([client_seed; 32])),
        network.clone(),
        network.clone(),
        ledger,
        AuditSelector::new(audit_bps).expect("audit selector"),
        starter,
    )
    .expect("coordinator")
}

fn ledger_snapshot(coordinator: &Coordinator) -> (Vec<JournalEntry>, u64) {
    let ledger = coordinator.ledger.lock().expect("ledger lock");
    (ledger.journal().to_vec(), ledger.slashed_total())
}

fn assert_no_request_settlement(journal: &[JournalEntry]) {
    for entry in journal {
        assert!(
            !matches!(
                entry,
                JournalEntry::Spend { .. } | JournalEntry::Earn { .. }
            ),
            "request must not settle: {entry:?}"
        );
    }
}

fn assert_no_slash(journal: &[JournalEntry]) {
    for entry in journal {
        assert!(
            !matches!(entry, JournalEntry::Slash { .. }),
            "unexpected slash: {entry:?}"
        );
    }
}

fn slash_total(journal: &[JournalEntry]) -> u64 {
    journal
        .iter()
        .map(|entry| match entry {
            JournalEntry::Slash { amount, .. } => *amount,
            _ => 0,
        })
        .sum()
}

async fn register_engine_worker(
    network: &Arc<LocalNetwork>,
    seed: u8,
    engine: Arc<dyn Engine>,
    profile: DeviceProfile,
) -> (Arc<Worker>, NodeId) {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let node = identity.node_id();
    let worker = Arc::new(Worker::new(identity, engine, profile));
    let manifest = worker.signed_manifest().expect("manifest");
    let service: Arc<dyn NodeService> = worker.clone();
    network.register(manifest, service).await.expect("register");
    (worker, node)
}

async fn register_reference_worker(
    network: &Arc<LocalNetwork>,
    seed: u8,
    usable_mb: u64,
) -> (Arc<Worker>, NodeId, ReferenceShardEngine) {
    let engine = ReferenceShardEngine::new();
    let whole: Arc<dyn Engine> = Arc::new(engine.clone());
    let shard: Arc<dyn ShardEngineTrait> = Arc::new(engine.clone());
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let node = identity.node_id();
    let worker = Arc::new(
        Worker::with_shard_engine(identity, whole, shard, device(usable_mb)).expect("worker"),
    );
    let manifest = worker.signed_manifest().expect("manifest");
    let service: Arc<dyn NodeService> = worker.clone();
    network.register(manifest, service).await.expect("register");
    (worker, node, engine)
}

async fn register_tampered_reference(
    network: &Arc<LocalNetwork>,
    seed: u8,
    usable_mb: u64,
    tamper: ShardTamper,
) -> (NodeId, ReferenceShardEngine) {
    let inner = ReferenceShardEngine::new();
    let wrapper = TamperedShardEngine {
        inner: inner.clone(),
        tamper,
    };
    let whole: Arc<dyn Engine> = Arc::new(wrapper.clone());
    let shard: Arc<dyn ShardEngineTrait> = Arc::new(wrapper);
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let node = identity.node_id();
    let worker = Arc::new(
        Worker::with_shard_engine(identity, whole, shard, device(usable_mb)).expect("worker"),
    );
    let manifest = worker.signed_manifest().expect("manifest");
    let service: Arc<dyn NodeService> = worker.clone();
    network.register(manifest, service).await.expect("register");
    (node, inner)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShardTamper {
    HiddenAdd,
    LogitsZero,
}

#[derive(Clone)]
struct TamperedShardEngine {
    inner: ReferenceShardEngine,
    tamper: ShardTamper,
}

#[async_trait]
impl Engine for TamperedShardEngine {
    fn engine_digest(&self) -> Digest {
        Engine::engine_digest(&self.inner)
    }

    fn models(&self) -> Vec<ModelProfile> {
        Engine::models(&self.inner)
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        self.inner.generate(request).await
    }
}

#[async_trait]
impl ShardEngineTrait for TamperedShardEngine {
    fn engine_digest(&self) -> Digest {
        ShardEngineTrait::engine_digest(&self.inner)
    }

    fn models(&self) -> Vec<ModelProfile> {
        ShardEngineTrait::models(&self.inner)
    }

    async fn open_shard(&self, config: ShardOpenConfig) -> Result<(), ShardEngineError> {
        self.inner.open_shard(config).await
    }

    async fn forward_shard(
        &self,
        request: ShardForwardRequest,
    ) -> Result<ShardForwardOutput, ShardEngineError> {
        let mut output = self.inner.forward_shard(request).await?;
        match self.tamper {
            ShardTamper::HiddenAdd => {
                if let Some(hidden) = output.hidden.take() {
                    let mut values = hidden
                        .to_f32()
                        .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?;
                    if let Some(first) = values.first_mut() {
                        *first += 1.0;
                    }
                    output.hidden = Some(
                        ActivationTensor::from_f32(
                            hidden.rows(),
                            hidden.cols(),
                            ActivationEncoding::F32Le,
                            &values,
                        )
                        .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?,
                    );
                }
            }
            ShardTamper::LogitsZero => {
                if let Some(logits) = output.logits.take() {
                    let values = vec![0.0f32; (logits.rows() as usize) * (logits.cols() as usize)];
                    output.logits = Some(
                        ActivationTensor::from_f32(
                            logits.rows(),
                            logits.cols(),
                            ActivationEncoding::F32Le,
                            &values,
                        )
                        .map_err(|err| ShardEngineError::InvalidInput(err.to_string()))?,
                    );
                }
            }
        }
        Ok(output)
    }

    async fn rollback_shard(&self, request: ShardRollbackRequest) -> Result<(), ShardEngineError> {
        self.inner.rollback_shard(request).await
    }

    async fn close_shard(&self, request: ShardCloseRequest) -> Result<(), ShardEngineError> {
        self.inner.close_shard(request).await
    }
}

#[derive(Clone)]
struct TamperedMockEngine {
    inner: MockEngine,
}

#[async_trait]
impl Engine for TamperedMockEngine {
    fn engine_digest(&self) -> Digest {
        Engine::engine_digest(&self.inner)
    }

    fn models(&self) -> Vec<ModelProfile> {
        Engine::models(&self.inner)
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        let mut generation = self.inner.generate(request).await?;
        generation.text.push_str(" tampered");
        Ok(generation)
    }
}

struct StaticEngine {
    model: ModelProfile,
    engine_digest: Digest,
    generation: Generation,
}

#[async_trait]
impl Engine for StaticEngine {
    fn engine_digest(&self) -> Digest {
        self.engine_digest
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![self.model.clone()]
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        if request.model != self.model.id {
            return Err(EngineError::ModelNotOffered(request.model.clone()));
        }
        Ok(self.generation.clone())
    }
}

struct OverCapMockEngine;

#[async_trait]
impl Engine for OverCapMockEngine {
    fn engine_digest(&self) -> Digest {
        Engine::engine_digest(&MockEngine::new())
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![mock_model()]
    }

    async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
        Ok(Generation {
            text: "woven woven woven woven woven".to_owned(),
            prompt_tokens: 2,
            completion_tokens: 5,
        })
    }
}

struct ZeroTokenMockEngine;

#[async_trait]
impl Engine for ZeroTokenMockEngine {
    fn engine_digest(&self) -> Digest {
        Engine::engine_digest(&MockEngine::new())
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![mock_model()]
    }

    async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
        Ok(Generation {
            text: String::new(),
            prompt_tokens: 2,
            completion_tokens: 0,
        })
    }
}

struct HugeOutputEngine;

#[async_trait]
impl Engine for HugeOutputEngine {
    fn engine_digest(&self) -> Digest {
        Engine::engine_digest(&MockEngine::new())
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![mock_model()]
    }

    async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
        Ok(Generation {
            text: "x".repeat(MAX_OUTPUT_BYTES + 1),
            prompt_tokens: 2,
            completion_tokens: 1,
        })
    }
}

struct OnesDraft;

#[async_trait]
impl DraftProposer for OnesDraft {
    async fn propose(
        &self,
        _model: &ModelProfile,
        _messages: &[ChatMessage],
        _generated: &[u32],
        count: usize,
    ) -> Result<Vec<u32>, String> {
        Ok(vec![1; count])
    }
}

struct FlippedDraft;

#[async_trait]
impl DraftProposer for FlippedDraft {
    async fn propose(
        &self,
        _model: &ModelProfile,
        messages: &[ChatMessage],
        generated: &[u32],
        count: usize,
    ) -> Result<Vec<u32>, String> {
        let count = u32::try_from(count).map_err(|err| err.to_string())?;
        let oracle =
            reference_continue_tokens(messages, generated, count).map_err(|err| err.to_string())?;
        Ok(oracle
            .into_iter()
            .map(|token| (token + 1) % REFERENCE_VOCAB)
            .collect())
    }
}

struct SpySeedSource {
    seed: [u8; 32],
    calls: AtomicUsize,
}

impl SpySeedSource {
    fn new(seed: [u8; 32]) -> Self {
        Self {
            seed,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(AtomicOrdering::SeqCst)
    }
}

impl AuditSeedSource for SpySeedSource {
    fn seed_for(&self, _request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        Ok(AuditSeed {
            value: self.seed,
            beacon: None,
        })
    }
}

struct FailingSeedSource {
    calls: AtomicUsize,
}

impl AuditSeedSource for FailingSeedSource {
    fn seed_for(&self, _request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        Err(TrustError::InvalidBeacon("seed unavailable".to_owned()))
    }
}

struct StaticSeedSource {
    seed: AuditSeed,
    calls: AtomicUsize,
}

impl AuditSeedSource for StaticSeedSource {
    fn seed_for(&self, _request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        Ok(self.seed.clone())
    }
}

struct CountingVerifier {
    calls: AtomicUsize,
}

impl CountingVerifier {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(AtomicOrdering::SeqCst)
    }
}

#[async_trait]
impl ReplayVerifier for CountingVerifier {
    async fn verify(&self, _record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        Err(AuditError::ReplayMismatch(
            "verifier must not be called".to_owned(),
        ))
    }
}

struct SpyService {
    inner: Arc<Worker>,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl NodeService for SpyService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        self.inner.handle_infer(request).await
    }
}

struct DirectTransport {
    worker: Arc<Worker>,
    node: NodeId,
}

#[async_trait]
impl NodeTransport for DirectTransport {
    async fn infer(&self, node: NodeId, request: InferRequest) -> Result<InferResponse, NetError> {
        if node != self.node {
            return Err(NetError::Transport("wrong node".to_owned()));
        }
        self.worker.handle_infer(request).await
    }
}

struct BlockingVerifier {
    entered: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl ReplayVerifier for BlockingVerifier {
    async fn verify(&self, _record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        self.entered.notify_one();
        self.release.notified().await;
        Ok(ReplayReport {
            kind: ReplayKind::WholeMock,
            prompt_tokens: 0,
            completion_tokens: 0,
            stages: 1,
        })
    }
}

struct BarrierMismatchVerifier {
    barrier: Arc<Barrier>,
    node: NodeId,
}

#[async_trait]
impl ReplayVerifier for BarrierMismatchVerifier {
    async fn verify(&self, _record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        self.barrier.wait().await;
        Err(AuditError::Mismatch {
            stage: 0,
            node: self.node,
            reason: "test mismatch",
        })
    }
}

struct ReplayMismatchVerifier;

#[async_trait]
impl ReplayVerifier for ReplayMismatchVerifier {
    async fn verify(&self, _record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        Err(AuditError::ReplayMismatch("tampered trace".to_owned()))
    }
}

struct CapturingVerifier {
    record: Arc<Mutex<Option<AuditRecord>>>,
}

#[async_trait]
impl ReplayVerifier for CapturingVerifier {
    async fn verify(&self, record: &AuditRecord) -> Result<ReplayReport, AuditError> {
        *self.record.lock().expect("capture lock") = Some(record.clone());
        DeterministicReplay.verify(record).await
    }
}

struct ReceiptCapturingService {
    inner: Arc<Worker>,
    receipt: Arc<Mutex<Option<SignedReceipt>>>,
}

#[async_trait]
impl NodeService for ReceiptCapturingService {
    async fn infer(&self, request: InferRequest) -> Result<InferResponse, NetError> {
        let response = self.inner.handle_infer(request).await?;
        *self.receipt.lock().expect("receipt lock") = Some(response.receipt.clone());
        Ok(response)
    }
}

struct UnselectedSeedSource {
    selector: AuditSelector,
    receipt: Arc<Mutex<Option<SignedReceipt>>>,
    calls: AtomicUsize,
    chosen: Mutex<Option<[u8; 32]>>,
}

impl UnselectedSeedSource {
    fn new(selector: AuditSelector, receipt: Arc<Mutex<Option<SignedReceipt>>>) -> Self {
        Self {
            selector,
            receipt,
            calls: AtomicUsize::new(0),
            chosen: Mutex::new(None),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(AtomicOrdering::SeqCst)
    }

    fn chosen(&self) -> [u8; 32] {
        self.chosen
            .lock()
            .expect("chosen lock")
            .expect("chosen seed")
    }
}

impl AuditSeedSource for UnselectedSeedSource {
    fn seed_for(&self, _request_id: &RequestId) -> Result<AuditSeed, TrustError> {
        self.calls.fetch_add(1, AtomicOrdering::SeqCst);
        let receipt = self
            .receipt
            .lock()
            .expect("receipt lock")
            .clone()
            .expect("receipt captured");
        for attempt in 0u32..100_000 {
            let mut seed = [0u8; 32];
            seed[..4].copy_from_slice(&attempt.to_le_bytes());
            if self.selector.is_selected(&seed, &receipt).expect("select") {
                continue;
            }
            *self.chosen.lock().expect("chosen lock") = Some(seed);
            return Ok(AuditSeed {
                value: seed,
                beacon: None,
            });
        }
        Err(TrustError::InvalidBeacon(
            "unselected seed search exhausted".to_owned(),
        ))
    }
}

async fn register_capturing_mock(
    network: &Arc<LocalNetwork>,
    seed: u8,
    usable_mb: u64,
) -> (Arc<Worker>, NodeId, Arc<Mutex<Option<SignedReceipt>>>) {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let node = identity.node_id();
    let engine: Arc<dyn Engine> = Arc::new(MockEngine::new());
    let worker = Arc::new(Worker::new(identity, engine, device(usable_mb)));
    let manifest = worker.signed_manifest().expect("manifest");
    let receipt = Arc::new(Mutex::new(None));
    let service: Arc<dyn NodeService> = Arc::new(ReceiptCapturingService {
        inner: worker.clone(),
        receipt: Arc::clone(&receipt),
    });
    network.register(manifest, service).await.expect("register");
    (worker, node, receipt)
}

async fn fixed_mock_fixture(
    request_id: &RequestId,
    max_tokens: u32,
) -> (SignedReceipt, AuditRecord) {
    let identity = Identity::from_seed([71u8; 32]);
    let model = mock_model();
    let messages = vec![ChatMessage::new("user", "hello tensornet")];
    let engine = MockEngine::new();
    let generation = engine
        .generate(&GenerateRequest {
            request_id: request_id.clone(),
            model: model.id.clone(),
            messages: messages.clone(),
            max_tokens,
            context_tokens: 16,
        })
        .await
        .expect("mock generate");
    let receipt = sign_receipt(
        &identity,
        ReceiptBody {
            schema: RECEIPT_SCHEMA_V1,
            request_id: request_id.clone(),
            chunk: 0,
            layer_lo: 0,
            layer_hi: model.layers,
            model_digest: model.digest,
            engine_digest: Engine::engine_digest(&engine),
            input_digest: messages_digest(&messages).expect("messages digest"),
            output_digest: digest(generation.text.as_bytes()),
            accepted_tokens: generation.completion_tokens,
            nonce: [7u8; 16],
            issued_unix_ms: 1_000,
        },
    )
    .expect("sign receipt");
    let cost = u64::from(generation.completion_tokens) * u64::from(model.layers);
    let record = AuditRecord {
        schema: AUDIT_RECORD_SCHEMA_V1,
        request_id: request_id.clone(),
        model: model.clone(),
        messages,
        context_tokens: 16,
        max_tokens,
        output: generation.text.clone(),
        prompt_tokens: generation.prompt_tokens,
        completion_tokens: generation.completion_tokens,
        cost,
        stages: vec![AuditStage {
            node: identity.node_id(),
            layer_lo: 0,
            layer_hi: model.layers,
            cost,
            receipt: receipt.clone(),
        }],
        trace: AuditTrace::Whole,
        seed: AuditSeed::demo(request_id),
    };
    (receipt, record)
}

fn find_seed(
    selector: &AuditSelector,
    receipt: &SignedReceipt,
    demo_seed: &[u8; 32],
    want_selected: bool,
    want_demo_selected: bool,
) -> [u8; 32] {
    assert_eq!(
        selector
            .is_selected(demo_seed, receipt)
            .expect("demo select"),
        want_demo_selected
    );
    for attempt in 0u32..100_000 {
        let mut seed = [0u8; 32];
        seed[..4].copy_from_slice(&attempt.to_le_bytes());
        if selector.is_selected(&seed, receipt).expect("select") == want_selected {
            return seed;
        }
    }
    panic!("no seed found");
}

async fn register_spied_engine_worker(
    network: &Arc<LocalNetwork>,
    seed: u8,
    engine: Arc<dyn Engine>,
    profile: DeviceProfile,
) -> (NodeId, Arc<AtomicUsize>) {
    let identity = Arc::new(Identity::from_seed([seed; 32]));
    let node = identity.node_id();
    let worker = Arc::new(Worker::new(identity, engine, profile));
    let manifest = worker.signed_manifest().expect("manifest");
    let calls = Arc::new(AtomicUsize::new(0));
    let service: Arc<dyn NodeService> = Arc::new(SpyService {
        inner: worker,
        calls: Arc::clone(&calls),
    });
    network.register(manifest, service).await.expect("register");
    (node, calls)
}

#[tokio::test]
async fn whole_mock_audit_selected_replays_and_settles() {
    let swarm = build_local_swarm(100_000, 10_000)
        .await
        .expect("local swarm");
    let outcome = swarm
        .coordinator
        .chat(mock_request(4))
        .await
        .expect("audited chat");
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("audit record");
    record.validate().expect("record validates");
    let report = DeterministicReplay
        .verify(record)
        .await
        .expect("record replays");
    assert_eq!(report.kind, ReplayKind::WholeMock);
    assert_eq!(report.completion_tokens, 4);
    assert_eq!(outcome.cost, 48);
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.client_id)
            .expect("client")
            .spent,
        48
    );
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.worker_id)
            .expect("worker")
            .earned,
        48
    );
}

#[tokio::test]
async fn whole_mock_audit_not_selected_has_no_record() {
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let seed_spy = Arc::new(SpySeedSource::new([7u8; 32]));
    let verifier_spy = Arc::new(CountingVerifier::new());
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 0, 100_000)
        .with_audit_seed_source(seed_spy.clone())
        .with_replay_verifier(verifier_spy.clone());
    let outcome = coordinator.chat(mock_request(4)).await.expect("chat");
    assert!(!outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::NotSelected);
    assert!(outcome.audit_record.is_none());
    assert_eq!(seed_spy.calls(), 0);
    assert_eq!(verifier_spy.calls(), 0);
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 48);

    // Nonzero-rate unselected branch: seed source and validation run, but no
    // record closure or verifier call happens.
    let network = Arc::new(LocalNetwork::new());
    let selector = AuditSelector::new(1_000).expect("selector");
    let seed = [0u8; 32];
    let identity = Identity::from_seed([55u8; 32]);
    let model = mock_model();
    let request_id = RequestId::parse("req-unselected").expect("id");
    let mut nonce = 0u8;
    let receipt = loop {
        let signed = sign_receipt(
            &identity,
            ReceiptBody {
                schema: RECEIPT_SCHEMA_V1,
                request_id: request_id.clone(),
                chunk: 0,
                layer_lo: 0,
                layer_hi: model.layers,
                model_digest: model.digest,
                engine_digest: Engine::engine_digest(&MockEngine::new()),
                input_digest: [1u8; 32],
                output_digest: [2u8; 32],
                accepted_tokens: 1,
                nonce: [nonce; 16],
                issued_unix_ms: 10,
            },
        )
        .expect("sign");
        if !selector
            .is_selected(&seed, &signed)
            .expect("select receipt")
        {
            break signed;
        }
        nonce = nonce.wrapping_add(1);
    };
    assert!(
        !selector
            .selects(&seed, std::slice::from_ref(&receipt))
            .expect("selects")
    );
    let seed_spy = Arc::new(SpySeedSource::new(seed));
    let verifier_spy = Arc::new(CountingVerifier::new());
    let coordinator = coordinator_on(&network, 91, Ledger::new(), 1_000, 100_000)
        .with_audit_seed_source(seed_spy.clone())
        .with_replay_verifier(verifier_spy.clone());
    let (selected, status, record) = coordinator
        .audit_completion(
            &request_id,
            std::slice::from_ref(&receipt),
            &[10],
            false,
            |_seed| -> AuditRecord { panic!("record must not be built") },
        )
        .await
        .expect("unselected audit");
    assert!(!selected);
    assert_eq!(status, AuditReplayStatus::NotSelected);
    assert!(record.is_none());
    assert_eq!(seed_spy.calls(), 1);
    assert_eq!(verifier_spy.calls(), 0);
}

#[tokio::test]
async fn whole_mock_streaming_audit_selected_replays_and_settles() {
    let swarm = build_local_swarm(100_000, 10_000)
        .await
        .expect("local swarm");
    let (tx, mut rx) = mpsc::channel(16);
    let task_coordinator = Arc::clone(&swarm.coordinator);
    let task = tokio::spawn(async move { task_coordinator.chat_stream(mock_request(8), tx).await });
    let mut deltas = Vec::new();
    while let Some(delta) = rx.recv().await {
        deltas.push(delta);
    }
    let outcome = task.await.expect("join").expect("streaming chat");
    assert_eq!(deltas.concat(), outcome.output);
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("audit record");
    DeterministicReplay
        .verify(record)
        .await
        .expect("streamed record replays");
    assert_eq!(outcome.cost, 96);
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.client_id)
            .expect("client")
            .spent,
        96
    );
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.worker_id)
            .expect("worker")
            .earned,
        96
    );
}

#[tokio::test]
async fn whole_reference_whole_placement_replays() {
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id, _engine) = register_reference_worker(&network, 1, 8_192).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000);
    let outcome = coordinator
        .chat(reference_request(4))
        .await
        .expect("whole reference chat");
    assert_eq!(outcome.output, "honest peer honest woven");
    assert_eq!(outcome.stages.len(), 1);
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("audit record");
    assert!(matches!(record.trace, AuditTrace::Whole));
    let report = DeterministicReplay
        .verify(record)
        .await
        .expect("whole reference replays");
    assert_eq!(report.kind, ReplayKind::WholeReference);
    assert_eq!(report.prompt_tokens, 2);
    assert_eq!(report.completion_tokens, 4);
    assert_eq!(outcome.cost, 32);
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 32);
}

#[tokio::test]
async fn whole_mock_tampered_engine_audit_rejects_slashes_and_does_not_settle() {
    let network = Arc::new(LocalNetwork::new());
    let tampered_engine: Arc<dyn Engine> = Arc::new(TamperedMockEngine {
        inner: MockEngine::new(),
    });
    let (_worker, worker_id) =
        register_engine_worker(&network, 1, tampered_engine, device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(worker_id, 1_000, 100),
        10_000,
        100_000,
    );
    let error = coordinator
        .chat(mock_request(5))
        .await
        .expect_err("tampered mock must fail audit");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, worker_id);
            assert_eq!(*reason, "output does not match replay");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let client = coordinator.node_id();
    assert_eq!(coordinator.balance(client).expect("client").spent, 0);
    let worker = coordinator.balance(worker_id).expect("worker");
    assert_eq!(worker.earned, 0);
    assert_eq!(worker.stake_locked, 40);
    assert_eq!(worker.slashed, 60);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 60);
    assert_eq!(slash_total(&journal), 60);
    assert_no_request_settlement(&journal);

    // No stake: still rejected, no ledger error, no slash.
    let network = Arc::new(LocalNetwork::new());
    let tampered_engine: Arc<dyn Engine> = Arc::new(TamperedMockEngine {
        inner: MockEngine::new(),
    });
    let (_worker, worker_id) =
        register_engine_worker(&network, 2, tampered_engine, device(6_144)).await;
    let coordinator = coordinator_on(&network, 91, Ledger::new(), 10_000, 100_000);
    let error = coordinator
        .chat(mock_request(5))
        .await
        .expect_err("tampered mock must fail audit");
    assert!(matches!(
        error,
        NodeError::Audit(AuditError::Mismatch { .. })
    ));
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_slash(&journal);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn unsupported_selected_completion_is_unavailable_and_settles() {
    let network = Arc::new(LocalNetwork::new());
    let model = ModelProfile {
        id: "custom-tiny".to_owned(),
        digest: [5u8; 32],
        layers: 2,
        weights_mb: 1,
        kv_kb_per_token: 1,
    };
    let engine: Arc<dyn Engine> = Arc::new(StaticEngine {
        model: model.clone(),
        engine_digest: [4u8; 32],
        generation: Generation {
            text: "custom output".to_owned(),
            prompt_tokens: 1,
            completion_tokens: 2,
        },
    });
    let (_worker, worker_id) = register_engine_worker(&network, 1, engine, device(6_144)).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000);
    let outcome = coordinator
        .chat(ChatRequest {
            model: model.id.clone(),
            messages: vec![ChatMessage::new("user", "hello")],
            context_tokens: 16,
            max_tokens: 4,
        })
        .await
        .expect("unsupported selected completion settles");
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Unavailable);
    let record = outcome.audit_record.as_ref().expect("audit record");
    record.validate().expect("universal validation");
    assert!(matches!(
        DeterministicReplay.verify(record).await,
        Err(AuditError::Unsupported { .. })
    ));
    assert_eq!(outcome.cost, 4);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        4
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 4);

    // Unsupported model with fields above replay-profile bounds still settles
    // as Unavailable after universal validation accepts the envelope.
    let network = Arc::new(LocalNetwork::new());
    let model = ModelProfile {
        id: "custom-big".to_owned(),
        digest: [6u8; 32],
        layers: 5_000,
        weights_mb: 1,
        kv_kb_per_token: 1,
    };
    let engine: Arc<dyn Engine> = Arc::new(StaticEngine {
        model: model.clone(),
        engine_digest: [7u8; 32],
        generation: Generation {
            text: "ok".to_owned(),
            prompt_tokens: 0,
            completion_tokens: 1,
        },
    });
    let (_worker, worker_id) = register_engine_worker(&network, 2, engine, device(8_192)).await;
    let coordinator = coordinator_on(&network, 91, Ledger::new(), 10_000, 100_000_000);
    let outcome = coordinator
        .chat(ChatRequest {
            model: model.id.clone(),
            messages: vec![ChatMessage::new("user", "hello")],
            context_tokens: 16,
            max_tokens: 5_000,
        })
        .await
        .expect("large unsupported completion settles");
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Unavailable);
    let record = outcome.audit_record.as_ref().expect("audit record");
    record.validate().expect("universal validation");
    assert_eq!(record.model.layers, 5_000);
    assert_eq!(record.max_tokens, 5_000);
    assert_eq!(record.prompt_tokens, 0);
    assert!(matches!(
        DeterministicReplay.verify(record).await,
        Err(AuditError::Unsupported { .. })
    ));
    assert_eq!(outcome.cost, 5_000);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        5_000
    );
    assert_eq!(
        coordinator.balance(worker_id).expect("worker").earned,
        5_000
    );
}

#[tokio::test]
async fn over_cap_mock_receipt_is_attributed_mismatch() {
    let network = Arc::new(LocalNetwork::new());
    let engine: Arc<dyn Engine> = Arc::new(OverCapMockEngine);
    let (_worker, worker_id) = register_engine_worker(&network, 1, engine, device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(worker_id, 1_000, 100),
        10_000,
        100_000,
    );
    let error = coordinator
        .chat(mock_request(MOCK_MAX_TOKENS + 44))
        .await
        .expect_err("over-cap mock receipt must fail audit");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, worker_id);
            assert_eq!(*reason, "request exceeds deterministic mock engine bounds");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let worker = coordinator.balance(worker_id).expect("worker");
    assert_eq!(worker.earned, 0);
    assert_eq!(worker.stake_locked, 40);
    assert_eq!(worker.slashed, 60);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 60);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn selected_zero_token_mock_completion_is_rejected_without_slash_or_ledger_error() {
    let network = Arc::new(LocalNetwork::new());
    let engine: Arc<dyn Engine> = Arc::new(ZeroTokenMockEngine);
    let (_worker, worker_id) = register_engine_worker(&network, 1, engine, device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(worker_id, 1_000, 50),
        10_000,
        100_000,
    );
    let error = coordinator
        .chat(mock_request(8))
        .await
        .expect_err("zero-token mock receipt must fail replay");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, worker_id);
            assert_eq!(*reason, "completion token count does not match replay");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let worker = coordinator.balance(worker_id).expect("worker");
    assert_eq!(worker.earned, 0);
    assert_eq!(worker.stake_locked, 50);
    assert_eq!(worker.slashed, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_slash(&journal);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn reserved_id_altered_profiles_are_rejected_in_prepare_chat() {
    let mock = mock_model();
    let reference = reference_model();
    let mut cases = Vec::new();
    for alter in [
        (|m: &mut ModelProfile| m.weights_mb += 1) as fn(&mut ModelProfile),
        |m| m.kv_kb_per_token += 1,
        |m| m.digest[0] ^= 0xff,
        |m| m.layers = 4,
    ] {
        let mut model = mock.clone();
        alter(&mut model);
        cases.push(model);
    }
    for alter in [
        (|m: &mut ModelProfile| m.weights_mb += 1) as fn(&mut ModelProfile),
        |m| m.kv_kb_per_token += 1,
        |m| m.digest[0] ^= 0xff,
        |m| m.layers = 4,
    ] {
        let mut model = reference.clone();
        alter(&mut model);
        cases.push(model);
    }
    for (index, model) in cases.into_iter().enumerate() {
        let network = Arc::new(LocalNetwork::new());
        let engine: Arc<dyn Engine> = Arc::new(StaticEngine {
            model: model.clone(),
            engine_digest: [42u8; 32],
            generation: Generation {
                text: "unused".to_owned(),
                prompt_tokens: 1,
                completion_tokens: 1,
            },
        });
        let (_node, calls) = register_spied_engine_worker(
            &network,
            1 + u8::try_from(index).expect("small index"),
            engine,
            device(8_192),
        )
        .await;
        let coordinator = coordinator_on(&network, 90, Ledger::new(), 0, 100_000);
        let error = coordinator
            .prepare_chat(ChatRequest {
                model: model.id.clone(),
                messages: vec![ChatMessage::new("user", "hi")],
                context_tokens: 16,
                max_tokens: 4,
            })
            .await
            .expect_err("reserved altered profile must be rejected");
        let expected = format!(
            "model profile for reserved model id {} does not match the canonical profile",
            model.id
        );
        assert!(
            matches!(error, NodeError::InvalidRequest(ref message) if message == &expected),
            "got {error:?}"
        );
        assert_eq!(calls.load(AtomicOrdering::SeqCst), 0);
        assert_eq!(
            coordinator
                .balance(coordinator.node_id())
                .expect("client")
                .available(),
            100_000
        );
    }
}

#[tokio::test]
async fn all_model_context_validation_and_whole_output_size_guard() {
    let network = Arc::new(LocalNetwork::new());
    let (_node, calls) =
        register_spied_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 0, 100_000);
    for context in [0u32, MAX_CONTEXT_TOKENS + 1] {
        let mut request = mock_request(4);
        request.context_tokens = context;
        let error = coordinator
            .prepare_chat(request)
            .await
            .expect_err("context must be validated for mock models too");
        let expected = format!("context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {context}");
        assert!(
            matches!(error, NodeError::InvalidRequest(ref message) if message == &expected),
            "got {error:?}"
        );
    }
    assert_eq!(calls.load(AtomicOrdering::SeqCst), 0);

    let network = Arc::new(LocalNetwork::new());
    let (worker, node) =
        register_engine_worker(&network, 7, Arc::new(HugeOutputEngine), device(6_144)).await;
    let transport: Arc<dyn NodeTransport> = Arc::new(DirectTransport { worker, node });
    let directory: Arc<dyn Directory> = network;
    let coordinator = Coordinator::new(
        Arc::new(Identity::from_seed([97u8; 32])),
        directory,
        transport,
        Ledger::new(),
        AuditSelector::new(10_000).expect("audit"),
        100_000,
    )
    .expect("coordinator");
    let error = coordinator
        .chat(mock_request(4))
        .await
        .expect_err("oversized output must be rejected before audit");
    assert!(
        matches!(
            error,
            NodeError::ReceiptMismatch("output exceeds maximum size")
        ),
        "got {error:?}"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(node).expect("worker").earned, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_slash(&journal);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn custom_seed_source_and_local_beacon_proofs_are_used() {
    // Fixed seed selected-path record.
    let network = Arc::new(LocalNetwork::new());
    let (_worker, _node) =
        register_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let seed_spy = Arc::new(SpySeedSource::new([7u8; 32]));
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000)
        .with_audit_seed_source(seed_spy.clone());
    let outcome = coordinator.chat(mock_request(4)).await.expect("chat");
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    assert_eq!(seed_spy.calls(), 1);
    let record = outcome.audit_record.as_ref().expect("record");
    assert_eq!(record.seed.value, [7u8; 32]);
    assert!(record.seed.beacon.is_none());
    DeterministicReplay
        .verify(record)
        .await
        .expect("fixed seed record replays");

    // Local signed beacon proof is recorded and validates.
    let network = Arc::new(LocalNetwork::new());
    let (_worker, _node) =
        register_engine_worker(&network, 3, Arc::new(MockEngine::new()), device(6_144)).await;
    let beacon = Arc::new(LocalBeacon::new(Identity::from_seed([61u8; 32])));
    let source: Arc<dyn AuditSeedSource> = beacon.clone();
    let coordinator =
        coordinator_on(&network, 92, Ledger::new(), 10_000, 100_000).with_audit_seed_source(source);
    let outcome = coordinator.chat(mock_request(4)).await.expect("chat");
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("beacon record");
    let proof = record.seed.beacon.as_ref().expect("beacon proof");
    assert_eq!(proof.entry.seed, record.seed.value);
    assert_eq!(proof.signer, beacon.signer());
    proof.verify().expect("proof verifies");
    record.validate().expect("beacon record validates");
    DeterministicReplay
        .verify(record)
        .await
        .expect("beacon record replays");

    // Failing seed source is never called at bps 0, and fails as Trust at bps 10k.
    let network = Arc::new(LocalNetwork::new());
    register_engine_worker(&network, 4, Arc::new(MockEngine::new()), device(6_144)).await;
    let failing = Arc::new(FailingSeedSource {
        calls: AtomicUsize::new(0),
    });
    let coordinator = coordinator_on(&network, 93, Ledger::new(), 0, 100_000)
        .with_audit_seed_source(failing.clone());
    let outcome = coordinator.chat(mock_request(4)).await.expect("bps0 chat");
    assert!(!outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::NotSelected);
    assert_eq!(failing.calls.load(AtomicOrdering::SeqCst), 0);

    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 5, Arc::new(MockEngine::new()), device(6_144)).await;
    let failing = Arc::new(FailingSeedSource {
        calls: AtomicUsize::new(0),
    });
    let coordinator = coordinator_on(&network, 94, Ledger::new(), 10_000, 100_000)
        .with_audit_seed_source(failing.clone());
    let error = coordinator
        .chat(mock_request(4))
        .await
        .expect_err("failing seed source fails request");
    assert!(
        matches!(error, NodeError::Trust(TrustError::InvalidBeacon(ref message)) if message == "seed unavailable"),
        "got {error:?}"
    );
    assert_eq!(failing.calls.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 0);
    let (journal, _) = ledger_snapshot(&coordinator);
    assert_no_request_settlement(&journal);

    // Invalid returned seed proof fails Trust before selection/settlement.
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 6, Arc::new(MockEngine::new()), device(6_144)).await;
    let beacon = SignedBeaconEntry::sign(
        &Identity::from_seed([62u8; 32]),
        BeaconEntry {
            schema: BEACON_SCHEMA_V1,
            round: 0,
            seed: [9u8; 32],
            issued_unix_ms: 10,
        },
    )
    .expect("sign beacon");
    let invalid_seed = Arc::new(StaticSeedSource {
        seed: AuditSeed {
            value: [8u8; 32],
            beacon: Some(beacon),
        },
        calls: AtomicUsize::new(0),
    });
    let coordinator = coordinator_on(&network, 95, Ledger::new(), 10_000, 100_000)
        .with_audit_seed_source(invalid_seed.clone());
    let error = coordinator
        .chat(mock_request(4))
        .await
        .expect_err("invalid seed proof fails request");
    assert!(
        matches!(error, NodeError::Trust(TrustError::InvalidBeacon(ref message)) if message == "beacon seed does not match audit seed"),
        "got {error:?}"
    );
    assert_eq!(invalid_seed.calls.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 0);
}

#[tokio::test]
async fn ring_audit_selected_replays_and_settles() {
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, _) = register_reference_worker(&network, 1, 64).await;
    let (_, node_b, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000);
    let outcome = coordinator
        .chat(reference_request(4))
        .await
        .expect("ring chat");
    assert_eq!(outcome.output, "honest peer honest woven");
    assert_eq!(outcome.stages.len(), 2);
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("ring record");
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(
        !trace
            .ops
            .iter()
            .any(|op| matches!(op, RingTraceOp::Rollback { .. }))
    );
    let report = DeterministicReplay
        .verify(record)
        .await
        .expect("ring replay");
    assert_eq!(report.kind, ReplayKind::RingReference);
    assert_eq!(report.stages, 2);
    assert_eq!(report.completion_tokens, 4);
    assert_eq!(outcome.cost, 32);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("payer")
            .spent,
        32
    );
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 16);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 16);

    // max_tokens = 1 ring has an implicit prompt forward and empty trace ops.
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, _) = register_reference_worker(&network, 3, 64).await;
    let (_, node_b, _) = register_reference_worker(&network, 4, 64).await;
    let coordinator = coordinator_on(&network, 91, Ledger::new(), 10_000, 100_000);
    let outcome = coordinator
        .chat(reference_request(1))
        .await
        .expect("one-token ring");
    assert_eq!(outcome.output, "honest");
    assert_eq!(outcome.completion_tokens, 1);
    let record = outcome.audit_record.as_ref().expect("one-token record");
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(trace.ops.is_empty());
    assert_eq!(trace.tokens, vec![7]);
    let report = DeterministicReplay
        .verify(record)
        .await
        .expect("one-token replay");
    assert_eq!(report.completion_tokens, 1);
    assert_eq!(outcome.cost, 8);
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 4);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 4);
}

#[tokio::test]
async fn ring_speculation_rollback_audit_replays() {
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, _) = register_reference_worker(&network, 1, 64).await;
    let (_, node_b, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000)
        .with_speculation(2, Arc::new(FlippedDraft))
        .expect("speculation");
    let outcome = coordinator
        .chat(reference_request(4))
        .await
        .expect("speculative ring");
    assert_eq!(outcome.output, "honest peer honest woven");
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("record");
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(
        trace
            .ops
            .iter()
            .any(|op| matches!(op, RingTraceOp::Rollback { .. })),
        "wrong drafts must record rollback ops: {:?}",
        trace.ops
    );
    let report = DeterministicReplay
        .verify(record)
        .await
        .expect("speculative replay");
    assert_eq!(report.completion_tokens, 4);
    assert_eq!(outcome.cost, 32);
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 16);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 16);
}

#[tokio::test]
async fn ring_streaming_audit_selected_verifies_and_settles() {
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, _) = register_reference_worker(&network, 1, 64).await;
    let (_, node_b, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = Arc::new(coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000));
    let (tx, mut rx) = mpsc::channel(16);
    let task_coordinator = Arc::clone(&coordinator);
    let task =
        tokio::spawn(async move { task_coordinator.chat_stream(reference_request(4), tx).await });
    let mut deltas = Vec::new();
    while let Some(delta) = rx.recv().await {
        deltas.push(delta);
    }
    let outcome = task.await.expect("join").expect("streaming ring");
    assert_eq!(deltas.concat(), outcome.output);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("record");
    DeterministicReplay
        .verify(record)
        .await
        .expect("streaming ring replays");
    assert_eq!(outcome.cost, 32);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("payer")
            .spent,
        32
    );
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 16);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 16);
}

#[tokio::test]
async fn ring_stage0_hidden_tamper_attributed_mismatch_slashes_stage0() {
    let network = Arc::new(LocalNetwork::new());
    let (tampered_node, tampered_engine) =
        register_tampered_reference(&network, 1, 70, ShardTamper::HiddenAdd).await;
    let (_, normal_node, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(tampered_node, 1_000, 100),
        10_000,
        100_000,
    );
    let error = coordinator
        .chat(reference_request(4))
        .await
        .expect_err("hidden tamper must fail audit");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, tampered_node);
            assert_eq!(*reason, "output digest does not match replayed transcript");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let tampered = coordinator.balance(tampered_node).expect("tampered");
    assert_eq!(tampered.earned, 0);
    assert_eq!(tampered.stake_locked, 84);
    assert_eq!(tampered.slashed, 16);
    let normal = coordinator.balance(normal_node).expect("normal");
    assert_eq!(normal.earned, 0);
    assert_eq!(normal.stake_locked, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 16);
    assert_eq!(slash_total(&journal), 16);
    assert_no_request_settlement(&journal);
    assert_eq!(tampered_engine.session_count(), 0);
}

#[tokio::test]
async fn ring_final_logits_tamper_attributed_mismatch_with_rollback_divergence() {
    let network = Arc::new(LocalNetwork::new());
    let (_, normal_node, _) = register_reference_worker(&network, 1, 70).await;
    let (tampered_node, tampered_engine) =
        register_tampered_reference(&network, 2, 64, ShardTamper::LogitsZero).await;
    let captured = Arc::new(Mutex::new(None));
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(tampered_node, 1_000, 100),
        10_000,
        100_000,
    )
    .with_speculation(2, Arc::new(OnesDraft))
    .expect("speculation")
    .with_replay_verifier(Arc::new(CapturingVerifier {
        record: Arc::clone(&captured),
    }));
    let error = coordinator
        .chat(reference_request(4))
        .await
        .expect_err("logits tamper must fail audit");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 1);
            assert_eq!(*node, tampered_node);
            assert_eq!(*reason, "replayed logits do not match generated tokens");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let record = captured
        .lock()
        .expect("capture lock")
        .clone()
        .expect("captured audit record");
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(
        trace
            .ops
            .iter()
            .any(|op| matches!(op, RingTraceOp::Rollback { .. })),
        "speculative trace must carry rollback ops: {:?}",
        trace.ops
    );
    let expected_tokens =
        reference_greedy_tokens(&record.messages, record.max_tokens).expect("reference greedy");
    assert_ne!(
        trace.tokens, expected_tokens,
        "tampered final logits must produce a trace diverging from reference greedy decode"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let tampered = coordinator.balance(tampered_node).expect("tampered");
    assert_eq!(tampered.earned, 0);
    assert_eq!(tampered.stake_locked, 84);
    assert_eq!(tampered.slashed, 16);
    assert_eq!(coordinator.balance(normal_node).expect("normal").earned, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 16);
    assert_eq!(slash_total(&journal), 16);
    assert_no_request_settlement(&journal);
    assert_eq!(tampered_engine.session_count(), 0);
}

#[tokio::test]
async fn ring_tampered_trace_rollback_ops_rejected() {
    let network = Arc::new(LocalNetwork::new());
    let (_, _node_a, _) = register_reference_worker(&network, 1, 64).await;
    let (_, _node_b, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000)
        .with_speculation(2, Arc::new(FlippedDraft))
        .expect("speculation");
    let outcome = coordinator
        .chat(reference_request(4))
        .await
        .expect("speculative ring");
    let record = outcome.audit_record.as_ref().expect("record");
    let stage0_node = record.stages[0].node;
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(
        trace
            .ops
            .iter()
            .any(|op| matches!(op, RingTraceOp::Rollback { .. }))
    );

    // Missing rollback ops.
    let mut missing = record.clone();
    let AuditTrace::Ring(trace) = &mut missing.trace else {
        panic!("expected ring trace");
    };
    trace
        .ops
        .retain(|op| !matches!(op, RingTraceOp::Rollback { .. }));
    missing.validate().expect("missing rollback envelope valid");
    let error = DeterministicReplay
        .verify(&missing)
        .await
        .expect_err("missing rollback must be rejected");
    assert!(
        matches!(
            error,
            AuditError::Mismatch { stage: 0, node, reason: "output digest does not match replayed transcript" } if node == stage0_node
        ),
        "got {error:?}"
    );

    // Wrong rollback count.
    let mut wrong = record.clone();
    let AuditTrace::Ring(trace) = &mut wrong.trace else {
        panic!("expected ring trace");
    };
    let rollback = trace
        .ops
        .iter_mut()
        .find_map(|op| match op {
            RingTraceOp::Rollback { tokens } => Some(tokens),
            _ => None,
        })
        .expect("rollback op");
    *rollback = if *rollback > 1 { *rollback - 1 } else { 2 };
    wrong.validate().expect("wrong rollback envelope valid");
    let error = DeterministicReplay
        .verify(&wrong)
        .await
        .expect_err("wrong rollback count must be rejected");
    assert!(
        matches!(
            error,
            AuditError::Mismatch { stage: 0, node, reason: "output digest does not match replayed transcript" } if node == stage0_node
        ),
        "got {error:?}"
    );

    // Extra stray rollback op before the first forward.
    let mut extra = record.clone();
    let AuditTrace::Ring(trace) = &mut extra.trace else {
        panic!("expected ring trace");
    };
    trace.ops.insert(0, RingTraceOp::Rollback { tokens: 1 });
    extra.validate().expect("stray rollback envelope valid");
    let error = DeterministicReplay
        .verify(&extra)
        .await
        .expect_err("stray rollback must be rejected");
    assert!(
        matches!(
            error,
            AuditError::Mismatch { stage: 0, node, reason: "output digest does not match replayed transcript" } if node == stage0_node
        ),
        "got {error:?}"
    );
}

#[tokio::test]
async fn ring_streaming_audit_failure_after_deltas_no_settlement_sessions_closed() {
    let network = Arc::new(LocalNetwork::new());
    let (tampered_node, tampered_engine) =
        register_tampered_reference(&network, 1, 70, ShardTamper::HiddenAdd).await;
    let (_, _normal_node, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = Arc::new(coordinator_on(
        &network,
        90,
        stake_ledger(tampered_node, 1_000, 100),
        10_000,
        100_000,
    ));
    let (tx, mut rx) = mpsc::channel(16);
    let task_coordinator = Arc::clone(&coordinator);
    let task =
        tokio::spawn(async move { task_coordinator.chat_stream(reference_request(4), tx).await });
    let mut deltas = Vec::new();
    while let Some(delta) = rx.recv().await {
        deltas.push(delta);
    }
    assert!(
        !deltas.is_empty(),
        "tentative deltas were emitted before audit"
    );
    let error = task
        .await
        .expect("join")
        .expect_err("audit failure must end stream");
    match &error {
        NodeError::Audit(AuditError::Mismatch { stage, node, .. }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, tampered_node);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let tampered = coordinator.balance(tampered_node).expect("tampered");
    assert_eq!(tampered.earned, 0);
    assert_eq!(tampered.stake_locked, 84);
    assert_eq!(tampered.slashed, 16);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 16);
    assert_no_request_settlement(&journal);
    assert_eq!(tampered_engine.session_count(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_audit_failures_slash_remaining_stake_atomically() {
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let barrier = Arc::new(Barrier::new(2));
    let coordinator = Arc::new(
        coordinator_on(
            &network,
            90,
            stake_ledger(worker_id, 1_000, 100),
            10_000,
            100_000,
        )
        .with_replay_verifier(Arc::new(BarrierMismatchVerifier {
            barrier,
            node: worker_id,
        })),
    );
    let first = {
        let coordinator = Arc::clone(&coordinator);
        tokio::spawn(async move { coordinator.chat(mock_request(5)).await })
    };
    let second = {
        let coordinator = Arc::clone(&coordinator);
        tokio::spawn(async move { coordinator.chat(mock_request(5)).await })
    };
    for task in [first, second] {
        let error = task
            .await
            .expect("join")
            .expect_err("audit failure expected");
        match &error {
            NodeError::Audit(AuditError::Mismatch {
                stage,
                node,
                reason,
            }) => {
                assert_eq!(*stage, 0);
                assert_eq!(*node, worker_id);
                assert_eq!(*reason, "test mismatch");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    let worker = coordinator.balance(worker_id).expect("worker");
    assert_eq!(worker.earned, 0);
    assert_eq!(worker.stake_locked, 0);
    assert_eq!(worker.slashed, 100);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 100);
    assert_eq!(slash_total(&journal), 100);
    let slash_entries = journal
        .iter()
        .filter(|entry| matches!(entry, JournalEntry::Slash { .. }))
        .count();
    assert_eq!(slash_entries, 2);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn streaming_disconnect_during_whole_audit_never_settles() {
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let coordinator = Arc::new(
        coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000).with_replay_verifier(
            Arc::new(BlockingVerifier {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            }),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let task_coordinator = Arc::clone(&coordinator);
    let task = tokio::spawn(async move { task_coordinator.chat_stream(mock_request(4), tx).await });
    let first = rx.recv().await.expect("first delta");
    assert!(!first.is_empty());
    entered.notified().await;
    drop(rx);
    release.notify_waiters();
    let error = task
        .await
        .expect("join")
        .expect_err("disconnect during audit must fail");
    assert!(
        matches!(
            error,
            NodeError::Transport(NetError::Transport(ref message))
                if message == "stream consumer disconnected"
        ),
        "got {error:?}"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn streaming_disconnect_during_ring_audit_never_settles() {
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, engine_a) = register_reference_worker(&network, 1, 64).await;
    let (_, node_b, engine_b) = register_reference_worker(&network, 2, 64).await;
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let coordinator = Arc::new(
        coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000).with_replay_verifier(
            Arc::new(BlockingVerifier {
                entered: Arc::clone(&entered),
                release: Arc::clone(&release),
            }),
        ),
    );
    let (tx, mut rx) = mpsc::channel(16);
    let task_coordinator = Arc::clone(&coordinator);
    let task =
        tokio::spawn(async move { task_coordinator.chat_stream(reference_request(4), tx).await });
    let first = rx.recv().await.expect("first delta");
    assert!(!first.is_empty());
    entered.notified().await;
    drop(rx);
    release.notify_waiters();
    let error = task
        .await
        .expect("join")
        .expect_err("disconnect during ring audit must fail");
    assert!(
        matches!(
            error,
            NodeError::Transport(NetError::Transport(ref message))
                if message == "stream consumer disconnected"
        ),
        "got {error:?}"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 0);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_request_settlement(&journal);
    assert_eq!(engine_a.session_count(), 0);
    assert_eq!(engine_b.session_count(), 0);
}

#[tokio::test]
async fn mixed_reserved_profile_manifests_use_only_canonical_candidates() {
    let mock = mock_model();
    let altered = ModelProfile {
        weights_mb: mock.weights_mb + 1,
        ..mock.clone()
    };
    let id_one = Identity::from_seed([1u8; 32]).node_id();
    let id_two = Identity::from_seed([2u8; 32]).node_id();
    let (malicious_seed, honest_seed) = if id_one < id_two { (1, 2) } else { (2, 1) };
    let network = Arc::new(LocalNetwork::new());
    let engine: Arc<dyn Engine> = Arc::new(StaticEngine {
        model: altered,
        engine_digest: Engine::engine_digest(&MockEngine::new()),
        generation: Generation {
            text: "bad".to_owned(),
            prompt_tokens: 2,
            completion_tokens: 1,
        },
    });
    let (malicious_node, malicious_calls) =
        register_spied_engine_worker(&network, malicious_seed, engine, device(6_144)).await;
    let (_honest_worker, honest_node) = register_engine_worker(
        &network,
        honest_seed,
        Arc::new(MockEngine::new()),
        device(6_144),
    )
    .await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000);
    let models = coordinator.models().await.expect("models");
    assert_eq!(models, vec![mock.clone()]);
    let outcome = coordinator.chat(mock_request(4)).await.expect("chat");
    assert_eq!(outcome.node, honest_node);
    assert_ne!(outcome.node, malicious_node);
    assert_eq!(malicious_calls.load(AtomicOrdering::SeqCst), 0);
    assert!(outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::Verified);
    let record = outcome.audit_record.as_ref().expect("record");
    DeterministicReplay
        .verify(record)
        .await
        .expect("canonical record replays");
    assert_eq!(outcome.cost, 48);
    assert_eq!(coordinator.balance(honest_node).expect("honest").earned, 48);
    assert_eq!(coordinator.balance(malicious_node).expect("bad").earned, 0);
}

#[tokio::test]
async fn replay_mismatch_verifier_rejects_without_slash_or_settlement() {
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id) =
        register_engine_worker(&network, 1, Arc::new(MockEngine::new()), device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(worker_id, 1_000, 50),
        10_000,
        100_000,
    )
    .with_replay_verifier(Arc::new(ReplayMismatchVerifier));
    let error = coordinator
        .chat(mock_request(4))
        .await
        .expect_err("ReplayMismatch must reject");
    assert!(
        matches!(
            error,
            NodeError::Audit(AuditError::ReplayMismatch(ref message)) if message == "tampered trace"
        ),
        "got {error:?}"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let worker = coordinator.balance(worker_id).expect("worker");
    assert_eq!(worker.earned, 0);
    assert_eq!(worker.stake_locked, 50);
    assert_eq!(worker.slashed, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_slash(&journal);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn seed_value_drives_selection_and_unselected_normal_request_settles() {
    let selector = AuditSelector::new(5_000).expect("selector");

    // Deterministic fixture where the demo seed does not select the receipt,
    // then pick a fixed custom seed that does select it.
    let mut selected_fixture = None;
    for attempt in 0u32..1_000 {
        let request_id =
            RequestId::parse(format!("req-adaptive-selected-{attempt}")).expect("valid id");
        let (receipt, template) = fixed_mock_fixture(&request_id, 4).await;
        let demo = audit_seed_for(&request_id);
        if !selector.is_selected(&demo, &receipt).expect("demo select") {
            selected_fixture = Some((request_id, receipt, template, demo));
            break;
        }
    }
    let (request_id, receipt, template, demo) =
        selected_fixture.expect("deterministic demo-unselected fixture");
    let selected_seed = find_seed(&selector, &receipt, &demo, true, false);
    assert!(
        selector
            .is_selected(&selected_seed, &receipt)
            .expect("chosen")
    );
    assert!(!selector.is_selected(&demo, &receipt).expect("demo"));
    let network = Arc::new(LocalNetwork::new());
    let source = Arc::new(SpySeedSource::new(selected_seed));
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 5_000, 100_000)
        .with_audit_seed_source(source.clone());
    let (selected, status, record) = coordinator
        .audit_completion(
            &request_id,
            std::slice::from_ref(&receipt),
            &[template.cost],
            false,
            |seed| {
                let mut record = template.clone();
                record.seed = seed;
                record
            },
        )
        .await
        .expect("selected audit");
    assert!(selected);
    assert_eq!(status, AuditReplayStatus::Verified);
    let record = record.expect("record");
    assert_eq!(record.seed.value, selected_seed);
    DeterministicReplay
        .verify(&record)
        .await
        .expect("record replays");
    assert_eq!(source.calls(), 1);

    // Deterministic fixture where the demo seed selects the receipt, then pick
    // a fixed custom seed that does not select it.
    let mut unselected_fixture = None;
    for attempt in 0u32..1_000 {
        let request_id =
            RequestId::parse(format!("req-adaptive-unselected-{attempt}")).expect("valid id");
        let (receipt, template) = fixed_mock_fixture(&request_id, 4).await;
        let demo = audit_seed_for(&request_id);
        if selector.is_selected(&demo, &receipt).expect("demo select") {
            unselected_fixture = Some((request_id, receipt, template, demo));
            break;
        }
    }
    let (unselected_request_id, unselected_receipt, unselected_template, unselected_demo) =
        unselected_fixture.expect("deterministic demo-selected fixture");
    let unselected_seed = find_seed(
        &selector,
        &unselected_receipt,
        &unselected_demo,
        false,
        true,
    );
    assert!(
        !selector
            .is_selected(&unselected_seed, &unselected_receipt)
            .expect("chosen")
    );
    assert!(
        selector
            .is_selected(&unselected_demo, &unselected_receipt)
            .expect("demo")
    );
    let network = Arc::new(LocalNetwork::new());
    let source = Arc::new(SpySeedSource::new(unselected_seed));
    let verifier = Arc::new(CountingVerifier::new());
    let coordinator = coordinator_on(&network, 91, Ledger::new(), 5_000, 100_000)
        .with_audit_seed_source(source.clone())
        .with_replay_verifier(verifier.clone());
    let (selected, status, record) = coordinator
        .audit_completion(
            &unselected_request_id,
            std::slice::from_ref(&unselected_receipt),
            &[unselected_template.cost],
            false,
            |_seed| -> AuditRecord { panic!("record must not be built") },
        )
        .await
        .expect("unselected audit");
    assert!(!selected);
    assert_eq!(status, AuditReplayStatus::NotSelected);
    assert!(record.is_none());
    assert_eq!(source.calls(), 1);
    assert_eq!(verifier.calls(), 0);

    // Normal request at a nonzero rate whose custom seed is unselected settles
    // with no record and no verifier call.
    let network = Arc::new(LocalNetwork::new());
    let (_worker, worker_id, receipt) = register_capturing_mock(&network, 2, 6_144).await;
    let source = Arc::new(UnselectedSeedSource::new(selector, Arc::clone(&receipt)));
    let verifier = Arc::new(CountingVerifier::new());
    let coordinator = coordinator_on(&network, 92, Ledger::new(), 5_000, 100_000)
        .with_audit_seed_source(source.clone())
        .with_replay_verifier(verifier.clone());
    let outcome = coordinator
        .chat(mock_request(4))
        .await
        .expect("unselected normal settlement");
    assert!(!outcome.audit_selected);
    assert_eq!(outcome.audit_replay, AuditReplayStatus::NotSelected);
    assert!(outcome.audit_record.is_none());
    let captured_receipt = receipt
        .lock()
        .expect("receipt lock")
        .clone()
        .expect("captured receipt");
    let chosen = source.chosen();
    assert!(
        !selector
            .is_selected(&chosen, &captured_receipt)
            .expect("chosen")
    );
    assert_eq!(source.calls(), 1);
    assert_eq!(verifier.calls(), 0);
    assert_eq!(outcome.cost, 48);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        48
    );
    assert_eq!(coordinator.balance(worker_id).expect("worker").earned, 48);
}

#[tokio::test]
async fn audit_record_stores_effective_clamped_context() {
    for (raw, expected) in [(1u32, 6u32), (10_000, 4_096)] {
        let network = Arc::new(LocalNetwork::new());
        let (_worker, _node, _engine) = register_reference_worker(&network, 1, 8_192).await;
        let coordinator = coordinator_on(&network, 90, Ledger::new(), 10_000, 100_000);
        let mut request = reference_request(4);
        request.context_tokens = raw;
        let outcome = coordinator.chat(request).await.expect("whole reference");
        assert_eq!(outcome.stages.len(), 1);
        let record = outcome.audit_record.as_ref().expect("record");
        assert_eq!(record.context_tokens, expected, "whole effective context");
        DeterministicReplay
            .verify(record)
            .await
            .expect("whole record replays");
    }

    for (raw, expected) in [(1u32, 6u32), (10_000, 4_096)] {
        let network = Arc::new(LocalNetwork::new());
        let (_, _node_a, _) = register_reference_worker(&network, 1, 64).await;
        let (_, _node_b, _) = register_reference_worker(&network, 2, 64).await;
        let coordinator = coordinator_on(&network, 91, Ledger::new(), 10_000, 100_000);
        let mut request = reference_request(4);
        request.context_tokens = raw;
        let outcome = coordinator.chat(request).await.expect("ring reference");
        assert_eq!(outcome.stages.len(), 2);
        let record = outcome.audit_record.as_ref().expect("record");
        assert_eq!(record.context_tokens, expected, "ring effective context");
        DeterministicReplay
            .verify(record)
            .await
            .expect("ring record replays");
    }
}

#[tokio::test]
async fn canary_probe_forces_verified_replay_and_rejects_tampered_engine() {
    let swarm = build_local_swarm(100_000, 0).await.expect("local swarm");
    let report = swarm
        .coordinator
        .canary_probe("mock-tiny")
        .await
        .expect("mock canary");
    assert_eq!(report.model, "mock-tiny");
    assert!(!report.outcome.audit_selected);
    assert_eq!(report.outcome.audit_replay, AuditReplayStatus::Verified);
    let record = report.outcome.audit_record.as_ref().expect("record");
    assert_eq!(
        report.audit_id,
        record.audit_id().expect("audit id matches record")
    );
    record.validate().expect("canary record validates");
    DeterministicReplay
        .verify(record)
        .await
        .expect("canary record replays");
    assert_eq!(report.outcome.completion_tokens, CANARY_MAX_TOKENS);
    assert_eq!(
        report.outcome.output.split_whitespace().count(),
        CANARY_MAX_TOKENS as usize
    );
    assert_eq!(report.outcome.prompt_tokens, 11);
    assert_eq!(report.outcome.cost, u64::from(CANARY_MAX_TOKENS) * 12);
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.client_id)
            .expect("client")
            .spent,
        96
    );
    assert_eq!(
        swarm
            .coordinator
            .balance(swarm.worker_id)
            .expect("worker")
            .earned,
        96
    );

    // The same audit-disabled coordinator does not replay normal requests.
    let normal = swarm
        .coordinator
        .chat(mock_request(4))
        .await
        .expect("normal chat");
    assert!(!normal.audit_selected);
    assert_eq!(normal.audit_replay, AuditReplayStatus::NotSelected);
    assert!(normal.audit_record.is_none());

    // Tampered engine: forced canary replay rejects and slashes the stage.
    let network = Arc::new(LocalNetwork::new());
    let tampered_engine: Arc<dyn Engine> = Arc::new(TamperedMockEngine {
        inner: MockEngine::new(),
    });
    let (_worker, tampered_node) =
        register_engine_worker(&network, 1, tampered_engine, device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        90,
        stake_ledger(tampered_node, 1_000, 200),
        0,
        100_000,
    );
    let error = coordinator
        .canary_probe("mock-tiny")
        .await
        .expect_err("tampered canary must fail");
    match &error {
        NodeError::Audit(AuditError::Mismatch {
            stage,
            node,
            reason,
        }) => {
            assert_eq!(*stage, 0);
            assert_eq!(*node, tampered_node);
            assert_eq!(*reason, "output does not match replay");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let tampered = coordinator.balance(tampered_node).expect("tampered");
    assert_eq!(tampered.earned, 0);
    assert_eq!(tampered.stake_locked, 104);
    assert_eq!(tampered.slashed, 96);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 96);
    assert_no_request_settlement(&journal);

    // Unsupported engine: forced canary returns Audit(Unsupported), no slash or settlement.
    let network = Arc::new(LocalNetwork::new());
    let model = ModelProfile {
        id: "custom-canary".to_owned(),
        digest: [5u8; 32],
        layers: 2,
        weights_mb: 1,
        kv_kb_per_token: 1,
    };
    let engine: Arc<dyn Engine> = Arc::new(StaticEngine {
        model: model.clone(),
        engine_digest: [4u8; 32],
        generation: Generation {
            text: "x".to_owned(),
            prompt_tokens: 1,
            completion_tokens: 1,
        },
    });
    let (_worker, unsupported_node) =
        register_engine_worker(&network, 2, engine, device(6_144)).await;
    let coordinator = coordinator_on(
        &network,
        91,
        stake_ledger(unsupported_node, 1_000, 50),
        0,
        100_000,
    );
    let error = coordinator
        .canary_probe("custom-canary")
        .await
        .expect_err("unsupported canary must fail");
    assert!(
        matches!(error, NodeError::Audit(AuditError::Unsupported { ref model }) if model == "custom-canary"),
        "got {error:?}"
    );
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        0
    );
    let unsupported = coordinator.balance(unsupported_node).expect("worker");
    assert_eq!(unsupported.earned, 0);
    assert_eq!(unsupported.stake_locked, 50);
    assert_eq!(unsupported.slashed, 0);
    let (journal, slashed_total) = ledger_snapshot(&coordinator);
    assert_eq!(slashed_total, 0);
    assert_no_slash(&journal);
    assert_no_request_settlement(&journal);
}

#[tokio::test]
async fn canary_on_reference_ring_with_speculation_verifies() {
    let network = Arc::new(LocalNetwork::new());
    let (_, node_a, _) = register_reference_worker(&network, 1, 64).await;
    let (_, node_b, _) = register_reference_worker(&network, 2, 64).await;
    let coordinator = coordinator_on(&network, 90, Ledger::new(), 0, 100_000)
        .with_speculation(2, Arc::new(FlippedDraft))
        .expect("speculation");
    let report = coordinator
        .canary_probe(REFERENCE_MODEL_ID)
        .await
        .expect("ring canary");
    assert_eq!(report.model, REFERENCE_MODEL_ID);
    assert!(!report.outcome.audit_selected);
    assert_eq!(report.outcome.audit_replay, AuditReplayStatus::Verified);
    let record = report.outcome.audit_record.as_ref().expect("record");
    assert_eq!(
        report.audit_id,
        record.audit_id().expect("audit id matches record")
    );
    let AuditTrace::Ring(trace) = &record.trace else {
        panic!("expected ring trace");
    };
    assert!(
        trace
            .ops
            .iter()
            .any(|op| matches!(op, RingTraceOp::Rollback { .. })),
        "ring canary must capture speculation rollback: {:?}",
        trace.ops
    );
    let replay = DeterministicReplay
        .verify(record)
        .await
        .expect("ring canary replays");
    assert_eq!(replay.kind, ReplayKind::RingReference);
    assert_eq!(replay.stages, 2);
    assert_eq!(report.outcome.completion_tokens, CANARY_MAX_TOKENS);
    assert_eq!(report.outcome.prompt_tokens, 11);
    assert_eq!(report.outcome.cost, 64);
    assert_eq!(
        coordinator
            .balance(coordinator.node_id())
            .expect("client")
            .spent,
        64
    );
    assert_eq!(coordinator.balance(node_a).expect("a").earned, 32);
    assert_eq!(coordinator.balance(node_b).expect("b").earned, 32);
}

#[test]
fn replay_constants_match_speculation_limits() {
    assert_eq!(
        MAX_SPECULATION_TOKENS + 1,
        u32::try_from(MAX_AUDIT_RING_BATCH_TOKENS).expect("batch constant fits u32")
    );
    assert_eq!(MAX_SPECULATION_TOKENS, MAX_AUDIT_ROLLBACK_TOKENS);
}
