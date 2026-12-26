use super::*;
use tensornet_core::{
    ChatMessage, Digest, GenerateRequest, ModelProfile, RECEIPT_SCHEMA_V1, ReceiptBody, RequestId,
};
use tensornet_crypto::{Identity, digest, messages_digest, sign_receipt};
use tensornet_engine::shard::{
    REFERENCE_MAX_SEQUENCE, REFERENCE_MAX_TOKENS, ReferenceShardEngine, reference_detokenize,
    reference_greedy_tokens, reference_model, reference_tokenize,
};
use tensornet_engine::{Engine, Generation, MOCK_MAX_TOKENS, MockEngine, mock_model};
use tensornet_trust::{AuditSeed, BEACON_SCHEMA_V1, BeaconEntry, SignedBeaconEntry, TrustError};

fn request_id() -> RequestId {
    RequestId::parse("req-audit").expect("valid request id")
}

fn hello() -> Vec<ChatMessage> {
    vec![ChatMessage::new("user", "hello tensornet")]
}

fn auditor() -> Identity {
    Identity::from_seed([31u8; 32])
}

fn mock_engine_digest() -> Digest {
    Engine::engine_digest(&MockEngine::new())
}

fn reference_engine_digest() -> Digest {
    Engine::engine_digest(&ReferenceShardEngine::new())
}

#[allow(clippy::too_many_arguments)]
fn whole_record_with(
    identity: &Identity,
    model: ModelProfile,
    engine_digest: Digest,
    messages: Vec<ChatMessage>,
    context_tokens: u32,
    max_tokens: u32,
    output: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    body_override: impl FnOnce(&mut ReceiptBody),
) -> AuditRecord {
    let request_id = request_id();
    let mut body = ReceiptBody {
        schema: RECEIPT_SCHEMA_V1,
        request_id: request_id.clone(),
        chunk: 0,
        layer_lo: 0,
        layer_hi: model.layers,
        model_digest: model.digest,
        engine_digest,
        input_digest: messages_digest(&messages).expect("messages digest"),
        output_digest: digest(output.as_bytes()),
        accepted_tokens: completion_tokens,
        nonce: [7u8; 16],
        issued_unix_ms: 1_000,
    };
    body_override(&mut body);
    let receipt = sign_receipt(identity, body).expect("sign receipt");
    let cost = u64::from(completion_tokens)
        .checked_mul(u64::from(model.layers))
        .expect("cost");
    let seed = AuditSeed::demo(&request_id);
    AuditRecord {
        schema: AUDIT_RECORD_SCHEMA_V1,
        request_id,
        model: model.clone(),
        messages,
        context_tokens,
        max_tokens,
        output: output.to_owned(),
        prompt_tokens,
        completion_tokens,
        cost,
        stages: vec![AuditStage {
            node: identity.node_id(),
            layer_lo: 0,
            layer_hi: model.layers,
            cost,
            receipt,
        }],
        trace: AuditTrace::Whole,
        seed,
    }
}

async fn mock_fixture(max_tokens: u32) -> (Identity, AuditRecord, Generation) {
    let identity = auditor();
    let model = mock_model();
    let messages = hello();
    let engine = MockEngine::new();
    let request = GenerateRequest {
        request_id: request_id(),
        model: model.id.clone(),
        messages: messages.clone(),
        max_tokens,
        context_tokens: 16,
    };
    let generation = engine.generate(&request).await.expect("mock generate");
    let record = whole_record_with(
        &identity,
        model,
        Engine::engine_digest(&engine),
        messages,
        16,
        max_tokens,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |_| {},
    );
    (identity, record, generation)
}

async fn mock_record() -> AuditRecord {
    mock_fixture(5).await.1
}

fn reference_ring_record(
    max_tokens: u32,
    ops: Option<Vec<RingTraceOp>>,
    tokens: Option<Vec<u32>>,
) -> AuditRecord {
    let identity = auditor();
    let model = reference_model();
    let messages = hello();
    let request_id = request_id();
    let output_tokens = reference_greedy_tokens(&messages, max_tokens).expect("greedy");
    let output = reference_detokenize(&output_tokens).expect("detokenize");
    let prompt_tokens = reference_tokenize(&messages).expect("tokenize").len() as u32;
    let receipt = sign_receipt(
        &identity,
        ReceiptBody {
            schema: RECEIPT_SCHEMA_V1,
            request_id: request_id.clone(),
            chunk: 0,
            layer_lo: 0,
            layer_hi: model.layers,
            model_digest: model.digest,
            engine_digest: reference_engine_digest(),
            input_digest: messages_digest(&messages).expect("messages digest"),
            output_digest: digest(output.as_bytes()),
            accepted_tokens: max_tokens,
            nonce: [8u8; 16],
            issued_unix_ms: 1_001,
        },
    )
    .expect("sign receipt");
    let cost = u64::from(max_tokens) * u64::from(model.layers);
    let default_ops = (1..output_tokens.len())
        .map(|index| RingTraceOp::Tokens(vec![output_tokens[index - 1]]))
        .collect();
    let trace = RingTrace {
        ops: ops.unwrap_or(default_ops),
        tokens: tokens.unwrap_or_else(|| output_tokens.clone()),
    };
    let seed = AuditSeed::demo(&request_id);
    AuditRecord {
        schema: AUDIT_RECORD_SCHEMA_V1,
        request_id,
        model: model.clone(),
        messages,
        context_tokens: 64,
        max_tokens,
        output,
        prompt_tokens,
        completion_tokens: max_tokens,
        cost,
        stages: vec![AuditStage {
            node: identity.node_id(),
            layer_lo: 0,
            layer_hi: model.layers,
            cost,
            receipt,
        }],
        trace: AuditTrace::Ring(trace),
        seed,
    }
}

async fn replay_error(record: &AuditRecord) -> AuditError {
    DeterministicReplay
        .verify(record)
        .await
        .expect_err("expected replay error")
}

fn assert_mismatch(error: AuditError, stage: usize, node: tensornet_core::NodeId, reason: &str) {
    match error {
        AuditError::Mismatch {
            stage: actual_stage,
            node: actual_node,
            reason: actual_reason,
        } => {
            assert_eq!(actual_stage, stage, "stage mismatch");
            assert_eq!(actual_node, node, "node mismatch");
            assert_eq!(actual_reason, reason, "reason mismatch");
        }
        other => panic!("expected Mismatch({stage}, {node}, {reason:?}), got {other:?}"),
    }
}

#[tokio::test]
async fn mock_whole_record_validates_and_replays() {
    let (identity, record, generation) = mock_fixture(5).await;
    record.validate().expect("valid record");
    assert_eq!(record.node(), Some(identity.node_id()));

    let first_id = record.audit_id().expect("audit id");
    assert_eq!(record.audit_id().expect("audit id"), first_id);
    let mut changed = record.clone();
    changed.context_tokens += 1;
    assert_ne!(changed.audit_id().expect("audit id"), first_id);
    let mut changed = record.clone();
    changed.output.push('!');
    assert_ne!(changed.audit_id().expect("audit id"), first_id);

    let report = DeterministicReplay
        .verify(&record)
        .await
        .expect("mock replay");
    assert_eq!(
        report,
        ReplayReport {
            kind: ReplayKind::WholeMock,
            prompt_tokens: generation.prompt_tokens,
            completion_tokens: generation.completion_tokens,
            stages: 1,
        }
    );
}

#[tokio::test]
async fn validation_rejects_universal_hostile_records() {
    let record = mock_record().await;
    let check = |candidate: AuditRecord| {
        let result = candidate.validate();
        assert!(
            matches!(result, Err(AuditError::InvalidRecord(_))),
            "expected InvalidRecord, got {result:?}"
        );
    };

    let mut r = record.clone();
    r.schema = 2;
    check(r);

    let mut r = record.clone();
    r.model.id = "bad/id".to_owned();
    check(r);

    let mut r = record.clone();
    r.model.layers = 0;
    check(r);

    let mut r = record.clone();
    r.messages.clear();
    check(r);

    let mut r = record.clone();
    r.messages = vec![ChatMessage::new("user", "   ")];
    check(r);

    let mut r = record.clone();
    r.context_tokens = 0;
    check(r);

    let mut r = record.clone();
    r.max_tokens = 0;
    check(r);

    let mut r = record.clone();
    r.output = "x".repeat(MAX_AUDIT_OUTPUT_BYTES + 1);
    check(r);

    let mut r = record.clone();
    r.completion_tokens = r.max_tokens + 1;
    check(r);

    let mut r = record.clone();
    r.stages.clear();
    check(r);

    let mut r = record.clone();
    r.stages[0].layer_lo = 1;
    check(r);

    let node = record.stages[0].node;
    let receipt = record.stages[0].receipt.clone();
    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: Vec::new(),
        tokens: vec![0; 5],
    });
    r.stages = vec![
        AuditStage {
            node,
            layer_lo: 0,
            layer_hi: 0,
            cost: 0,
            receipt: receipt.clone(),
        },
        AuditStage {
            node,
            layer_lo: 0,
            layer_hi: r.model.layers,
            cost: r.cost,
            receipt: receipt.clone(),
        },
    ];
    check(r);

    let mut r = record.clone();
    r.stages[0].layer_hi = r.model.layers + 1;
    check(r);

    let mut r = record.clone();
    r.stages[0].cost += 1;
    check(r);

    let mut r = record.clone();
    r.cost += 1;
    check(r);

    let mut r = record.clone();
    let beacon = SignedBeaconEntry::sign(
        &auditor(),
        BeaconEntry {
            schema: BEACON_SCHEMA_V1,
            round: 0,
            seed: [9u8; 32],
            issued_unix_ms: 10,
        },
    )
    .expect("sign beacon");
    r.seed = AuditSeed {
        value: [8u8; 32],
        beacon: Some(beacon),
    };
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: Vec::new(),
        tokens: vec![0; 4],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Tokens(vec![0; 18])],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Tokens(Vec::new())],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Rollback { tokens: 0 }],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Rollback { tokens: 17 }],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Rollback { tokens: 1 }; 11],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Tokens(vec![0; 17]); 6],
        tokens: vec![0; 5],
    });
    check(r);

    // Huge unbounded fields must not overflow resolution and remain valid
    // universal envelopes (replay bounds are enforced later by profile).
    let mut r = record.clone();
    r.max_tokens = u32::MAX;
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Tokens(vec![0]); 100],
        tokens: vec![0; 5],
    });
    r.validate().expect("overflow-safe universal validation");

    let mut r = record.clone();
    r.max_tokens = u32::MAX;
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Rollback { tokens: 1 }; MAX_AUDIT_TRACE_OPS + 1],
        tokens: vec![0; 5],
    });
    check(r);

    let mut r = record.clone();
    r.max_tokens = u32::MAX;
    r.trace = AuditTrace::Ring(RingTrace {
        ops: vec![RingTraceOp::Tokens(vec![0; 17]); 4_097],
        tokens: vec![0; 5],
    });
    check(r);

    let mut many = record.clone();
    many.model.layers = 65;
    many.max_tokens = 1;
    many.completion_tokens = 1;
    many.output = "x".to_owned();
    many.cost = 65;
    many.stages = (0..65)
        .map(|index| AuditStage {
            node,
            layer_lo: index,
            layer_hi: index + 1,
            cost: 1,
            receipt: receipt.clone(),
        })
        .collect();
    many.trace = AuditTrace::Ring(RingTrace {
        ops: Vec::new(),
        tokens: vec![0],
    });
    check(many);
}

#[tokio::test]
async fn replay_profile_bounds_and_reserved_ids() {
    let identity = auditor();
    let node = identity.node_id();
    let mock = mock_model();
    let reference = reference_model();
    let mock_digest = mock_engine_digest();
    let reference_digest = reference_engine_digest();

    for alter in [
        (|m: &mut ModelProfile| m.weights_mb += 1) as fn(&mut ModelProfile),
        |m| m.kv_kb_per_token += 1,
        |m| m.digest[0] ^= 0xff,
        |m| m.layers = 4,
    ] {
        let mut altered = mock.clone();
        alter(&mut altered);
        let record = whole_record_with(
            &identity,
            altered,
            mock_digest,
            hello(),
            16,
            5,
            "out",
            2,
            1,
            |_| {},
        );
        record.validate().expect("universal validation");
        let error = replay_error(&record).await;
        assert_mismatch(
            error,
            0,
            node,
            "model profile does not match canonical mock profile",
        );
    }

    for alter in [
        (|m: &mut ModelProfile| m.weights_mb += 1) as fn(&mut ModelProfile),
        |m| m.kv_kb_per_token += 1,
        |m| m.digest[0] ^= 0xff,
        |m| m.layers = 4,
    ] {
        let mut altered = reference.clone();
        alter(&mut altered);
        let record = whole_record_with(
            &identity,
            altered,
            reference_digest,
            hello(),
            16,
            4,
            "out",
            2,
            1,
            |_| {},
        );
        record.validate().expect("universal validation");
        let error = replay_error(&record).await;
        assert_mismatch(
            error,
            0,
            node,
            "model profile does not match canonical reference profile",
        );
    }

    let record = whole_record_with(
        &identity,
        mock.clone(),
        mock_digest,
        hello(),
        16,
        MOCK_MAX_TOKENS + 1,
        "out",
        2,
        1,
        |_| {},
    );
    record.validate().expect("universal validation");
    let error = replay_error(&record).await;
    assert_mismatch(
        error,
        0,
        node,
        "request exceeds deterministic mock engine bounds",
    );

    let record = whole_record_with(
        &identity,
        reference.clone(),
        reference_digest,
        hello(),
        16,
        REFERENCE_MAX_TOKENS + 1,
        "out",
        2,
        1,
        |_| {},
    );
    record.validate().expect("universal validation");
    let error = replay_error(&record).await;
    assert_mismatch(
        error,
        0,
        node,
        "request exceeds reference replay sequence bounds",
    );

    let long_prompt = vec![ChatMessage::new("user", "x ".repeat(4096))];
    let record = whole_record_with(
        &identity,
        reference.clone(),
        reference_digest,
        long_prompt,
        16,
        2,
        "out",
        2,
        1,
        |_| {},
    );
    record.validate().expect("universal validation");
    assert_mismatch(
        replay_error(&record).await,
        0,
        node,
        "request exceeds reference replay sequence bounds",
    );

    let too_long_prompt = vec![ChatMessage::new("user", "x ".repeat(4097))];
    let record = whole_record_with(
        &identity,
        reference.clone(),
        reference_digest,
        too_long_prompt,
        16,
        2,
        "out",
        2,
        1,
        |_| {},
    );
    record.validate().expect("universal validation");
    assert_mismatch(
        replay_error(&record).await,
        0,
        node,
        "prompt is outside reference replay bounds",
    );

    let mut blank = mock_record().await;
    blank.messages = vec![ChatMessage::new("user", "   ")];
    let result = blank.validate();
    assert!(
        matches!(result, Err(AuditError::InvalidRecord(_))),
        "expected InvalidRecord, got {result:?}"
    );

    let mut mock_ring = mock_record().await;
    mock_ring.trace = AuditTrace::Ring(RingTrace {
        ops: Vec::new(),
        tokens: vec![0; 5],
    });
    mock_ring.validate().expect("universal validation");
    let result = replay_error(&mock_ring).await;
    assert!(
        matches!(result, AuditError::InvalidRecord(ref message) if message == "mock model requires a whole audit trace"),
        "got {result:?}"
    );

    let invalid_token_ring =
        reference_ring_record(2, Some(vec![RingTraceOp::Tokens(vec![16])]), None);
    invalid_token_ring.validate().expect("universal validation");
    let result = replay_error(&invalid_token_ring).await;
    assert!(
        matches!(result, AuditError::ReplayMismatch(ref message) if message == "ring trace contains an invalid reference token"),
        "got {result:?}"
    );
}

#[tokio::test]
async fn mock_replay_detects_signed_output_and_field_mismatches() {
    let (identity, record, generation) = mock_fixture(5).await;
    let node = identity.node_id();
    let mock = mock_model();
    let engine_digest = mock_engine_digest();

    let wrong = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        "wrong",
        generation.prompt_tokens,
        generation.completion_tokens,
        |_| {},
    );
    wrong.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&wrong).await,
        0,
        node,
        "output does not match replay",
    );

    let record_wrong_engine = whole_record_with(
        &identity,
        mock.clone(),
        [9u8; 32],
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |_| {},
    );
    record_wrong_engine.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_engine).await,
        0,
        node,
        "engine digest does not match",
    );

    let record_wrong_model = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.model_digest = [7u8; 32],
    );
    record_wrong_model.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_model).await,
        0,
        node,
        "model digest does not match",
    );

    let record_wrong_accepted = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.accepted_tokens = 4,
    );
    record_wrong_accepted.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_accepted).await,
        0,
        node,
        "accepted token count does not match",
    );

    let record_wrong_input = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.input_digest = [3u8; 32],
    );
    record_wrong_input.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_input).await,
        0,
        node,
        "input digest does not match messages",
    );

    let record_wrong_output = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.output_digest = [4u8; 32],
    );
    record_wrong_output.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_output).await,
        0,
        node,
        "output digest does not match output",
    );

    let record_wrong_prompt = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens + 1,
        generation.completion_tokens,
        |_| {},
    );
    record_wrong_prompt.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_prompt).await,
        0,
        node,
        "prompt token count does not match replay",
    );

    let record_wrong_completion = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens - 1,
        |_| {},
    );
    record_wrong_completion.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&record_wrong_completion).await,
        0,
        node,
        "completion token count does not match replay",
    );

    let mut changed = record.clone();
    changed.output.push('!');
    changed.validate().expect("valid envelope");
    assert_mismatch(
        replay_error(&changed).await,
        0,
        node,
        "output digest does not match output",
    );

    let mut tampered_body = record.clone();
    tampered_body.stages[0].receipt.body.accepted_tokens += 1;
    assert!(matches!(
        replay_error(&tampered_body).await,
        AuditError::Trust(_)
    ));

    let mut tampered_signature = record.clone();
    tampered_signature.stages[0].receipt.signature[0] ^= 0xff;
    assert!(matches!(
        replay_error(&tampered_signature).await,
        AuditError::Trust(_)
    ));

    let wrong_schema = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.schema = 2,
    );
    wrong_schema.validate().expect("valid envelope");
    assert!(matches!(
        replay_error(&wrong_schema).await,
        AuditError::Trust(_)
    ));

    let wrong_chunk = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        5,
        &generation.text,
        generation.prompt_tokens,
        generation.completion_tokens,
        |body| body.chunk = 1,
    );
    wrong_chunk.validate().expect("valid envelope");
    assert!(matches!(
        replay_error(&wrong_chunk).await,
        AuditError::Trust(_)
    ));

    let mut wrong_stage_node = record.clone();
    wrong_stage_node.stages[0].node = Identity::from_seed([32u8; 32]).node_id();
    wrong_stage_node.validate().expect("valid envelope");
    assert!(matches!(
        replay_error(&wrong_stage_node).await,
        AuditError::InvalidRecord(_)
    ));

    let zero_tokens = whole_record_with(
        &identity,
        mock.clone(),
        engine_digest,
        hello(),
        16,
        4,
        "",
        generation.prompt_tokens,
        0,
        |_| {},
    );
    zero_tokens.validate().expect("zero-token envelope valid");
    assert_mismatch(
        replay_error(&zero_tokens).await,
        0,
        node,
        "completion token count does not match replay",
    );
}

#[tokio::test]
async fn unsupported_model_is_reported_even_with_large_fields() {
    let identity = auditor();
    let model = ModelProfile {
        id: "custom-big".to_owned(),
        digest: [5u8; 32],
        layers: 5000,
        weights_mb: 1,
        kv_kb_per_token: 1,
    };
    let record = whole_record_with(
        &identity,
        model,
        [6u8; 32],
        hello(),
        16_777_217,
        5000,
        "ok",
        0,
        1,
        |_| {},
    );
    record
        .validate()
        .expect("universal validation accepts unsupported bounds");
    let error = replay_error(&record).await;
    assert!(
        matches!(&error, AuditError::Unsupported { model } if model == "custom-big"),
        "got {error:?}"
    );
    assert!(error.is_unsupported());
    assert!(error.culprit().is_none());
}

#[tokio::test]
async fn mock_model_with_ring_trace_is_invalid_record() {
    let (_identity, mut record, _generation) = mock_fixture(5).await;
    record.trace = AuditTrace::Ring(RingTrace {
        ops: Vec::new(),
        tokens: vec![0; 5],
    });
    record.validate().expect("universal validation");
    let error = replay_error(&record).await;
    assert!(
        matches!(error, AuditError::InvalidRecord(ref message) if message == "mock model requires a whole audit trace"),
        "got {error:?}"
    );
}

#[tokio::test]
async fn single_stage_ring_record_replays() {
    let record = reference_ring_record(2, None, None);
    record.validate().expect("valid ring envelope");
    let report = DeterministicReplay
        .verify(&record)
        .await
        .expect("one-stage ring replay");
    assert_eq!(
        report,
        ReplayReport {
            kind: ReplayKind::RingReference,
            prompt_tokens: 2,
            completion_tokens: 2,
            stages: 1,
        }
    );

    let one = reference_ring_record(1, None, None);
    one.validate().expect("valid one-token ring");
    let report = DeterministicReplay
        .verify(&one)
        .await
        .expect("one-token ring replay");
    assert_eq!(
        report,
        ReplayReport {
            kind: ReplayKind::RingReference,
            prompt_tokens: 2,
            completion_tokens: 1,
            stages: 1,
        }
    );

    let mut tampered = record.clone();
    tampered.output.push('!');
    assert_mismatch(
        replay_error(&tampered).await,
        0,
        auditor().node_id(),
        "output digest does not match output",
    );

    let mut wrong_accepted = record.clone();
    wrong_accepted.stages[0].receipt.body.accepted_tokens += 1;
    wrong_accepted.stages[0].receipt =
        sign_receipt(&auditor(), wrong_accepted.stages[0].receipt.body.clone())
            .expect("re-sign ring receipt");
    wrong_accepted
        .validate()
        .expect("universal validation still passes");
    assert_mismatch(
        replay_error(&wrong_accepted).await,
        0,
        auditor().node_id(),
        "accepted token count does not match",
    );

    let mut bad_signature = record.clone();
    bad_signature.stages[0].receipt.signature[0] ^= 0xff;
    assert!(matches!(
        replay_error(&bad_signature).await,
        AuditError::Trust(_)
    ));

    let mut stray_rollback = one.clone();
    let AuditTrace::Ring(trace) = &mut stray_rollback.trace else {
        panic!("one-token reference ring record");
    };
    trace.ops = vec![RingTraceOp::Rollback { tokens: 1 }];
    stray_rollback
        .validate()
        .expect("stray rollback envelope is valid");
    assert_mismatch(
        replay_error(&stray_rollback).await,
        0,
        auditor().node_id(),
        "replayed logits do not match generated tokens",
    );
}

#[test]
fn replay_error_classification() {
    let node = auditor().node_id();
    assert_eq!(
        AuditError::Mismatch {
            stage: 1,
            node,
            reason: "why",
        }
        .culprit(),
        Some((1, node))
    );
    for error in [
        AuditError::Unsupported {
            model: "m".to_owned(),
        },
        AuditError::InvalidRecord("bad".to_owned()),
        AuditError::Trust(TrustError::EmptyChain),
        AuditError::ReplayMismatch("x".to_owned()),
        AuditError::Encode("x".to_owned()),
    ] {
        assert!(error.culprit().is_none(), "got {error:?}");
    }
    assert!(
        AuditError::Unsupported {
            model: "m".to_owned()
        }
        .is_unsupported()
    );
    for error in [
        AuditError::InvalidRecord("bad".to_owned()),
        AuditError::Trust(TrustError::EmptyChain),
        AuditError::ReplayMismatch("x".to_owned()),
        AuditError::Encode("x".to_owned()),
    ] {
        assert!(!error.is_unsupported(), "got {error:?}");
    }
    assert_eq!(REFERENCE_MAX_SEQUENCE, 4096);
}
