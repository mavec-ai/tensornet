# M6-A: audit replay, compute verification and audit seed foundation

Status: delivered (M6-A, 2026-12-26)
Date: 2026-12-26
Milestone: M6-A (first increment of M6 hardening after M5-A)
Follows: M5-A layer-sharded reference ring (delivered through `aac0a97`)

## Intent and why

M5-A binds shard activation exchanges with `ShardTranscript` digests, settles multi-stage
receipt chains atomically, and selects chains for audit with a deterministic demo seed. It
does **not** verify that a signed receipt corresponds to actual computation:

- the final-stage worker signs a coordinator-supplied `output_text` without recomputing it;
- the coordinator never replays a completion or compares receipts/transcripts against a
  deterministic reference execution;
- audit selection is a `bool` only: no audit record exists, nothing is persisted or handed to
  an auditor, and the seed is derived from the request id (`audit_seed_for`);
- no local replay/canary facility exists, and no stake is slashed when a selected completion
  fails compute verification.

M6-A closes the compute-verification foundation without external services or new crates:

1. a pluggable audit seed source with a signed local demo beacon (public beacon remains an
   honest residual);
2. a `tensornet-audit` crate defining bounded, versioned audit records and a deterministic
   replay verifier for the engines that can be replayed exactly today (`MockEngine` whole model
   and the `shard-ref-tiny` reference model whole/ring, including speculative traces and
   rollbacks);
3. coordinator-side audit gating: for audit-selected completions (and forced canary probes),
   replay verification runs **before settlement**. An attributed replay mismatch
   (`AuditError::Mismatch`) rejects the completion, moves no credits, and slashes the
   offending worker's locked stake up to the attributed stage cost; non-attributed errors
   (`Unsupported` for non-forced selected completions settles as `Unavailable`, while
   `InvalidRecord`/`Trust`/`ReplayMismatch` reject without slashing) move no credits on error;
4. ring execution captures the exact forward/rollback trace needed to replay stage
   transcripts; the verifier checks chain/signers/ranges/model/engine/tokens, applies
   replay-profile bounds and the reference sequence cap before any replay work, replays
   every stage forward/rollback, compares transcript digests per stage, simulates the
   coordinator's token acceptance, and compares the final output with deterministic greedy
   replay;
5. a live canary probe API (`Coordinator::canary_probe`) that always forces replay verification
   regardless of the audit lottery;
6. gateway/CLI status surface (`audit_replay` + record audit id in CLI JSON) and full docs.

Whole-model / llama.cpp / mesh / wire / receipt schema behavior is unchanged. llama.cpp
`LlamaServerEngine` completions are **not** replayed in M6-A (quantized tolerance research is
deferred); when a selected completion is not covered by a verifier, it is reported as
`Unavailable` and settles as before, never as `Verified`. This is explicit, not silent.

## Research findings (executed 2026-12-26, repo at `aac0a97`)

- `tensornet-trust` exposes `AuditSelector::{is_selected, is_selected_chain}` over a raw
  `[u8; 32]` seed and `audit_seed_for(request_id)` (demo seed); `TrustError` has no seed/beacon
  error. `tensornet-node::{Coordinator, ring}` call `audit_seed_for` directly in
  `finish_request` (lib.rs) and `finish_ring` (ring.rs), select after settlement, and keep no
  audit record.
- `Coordinator::chat_prepared`/`chat_prepared_stream` finish through `finish_for` →
  `finish_request`; ring placement finishes through `execute_ring_inner` → `finish_ring`.
  Both settlement paths are synchronous ledger calls after receipt verification.
- `MockEngine` and `ReferenceShardEngine` implement `Engine` deterministically without OS
  state; `ReferenceShardEngine` implements `ShardEngine` with exact per-layer KV, rollback,
  and async trait methods that run under an in-memory lock (no timers). Their digests/models
  are available through the traits; no engine API change is needed to replay them.
- `tensornet-ledger` supports `lock_stake`, `unlock_stake`, and `slash` (burns locked stake,
  `SlashExceedsStake` on over-slash, journaled `Slash` entry); the coordinator currently never
  slashes. Worker stake is not auto-locked; slashing is best-effort bounded by existing locked
  stake.
- M5-A ring receipts bind stage `input_digest`/`output_digest` over transcripts (stage 0 input
  = messages digest; non-final output / non-zero input = transcript digest; final output =
  digest(output_text)); rollback does not modify transcripts. Reproducing transcripts
  therefore requires the exact forward batch/rollback trace, which the coordinator currently
  discards.
- `LocalNetwork` supports `shard`/`shard_from`; `Worker::with_shard_engine` requires equal
  `Engine`/`ShardEngine` digests and models. Tests build workers with deterministic seeded
  identities and can construct a custom `ShardEngine` that reports the same digest while
  tampering outputs; this is the clean way to exercise a malicious worker reaching the audit
  gate (wire/integrity checks catch earlier tampering).
- Stock llama-server 1.1.0 still has no layer-range/hidden-state API and workspace
  `forbid(unsafe_code)` remains; llama.cpp replay tolerance/verification remains deferred
  (M5-B/M6 research), not part of M6-A.
- No new external crates are needed. The only new package is workspace crate
  `tensornet-audit`; `tensornet-trust` gains workspace deps `serde` and `getrandom` (both
  already in `Cargo.lock`).

## Alternatives compared (decision)

| Option | Scope | Why not / verdict |
|---|---|---|
| **M6-A audit replay compute verification (chosen)** | Audit seed/beacon abstraction, audit record, deterministic replay for mock + reference ring, pre-settlement audit gate + scoped slashing, canary API, gateway/CLI status | Closes the largest M5-A trust gap with deterministic, bit-exact replay available today; no external dependencies; extensible via traits; honest llama/tolerance residual. |
| M5-B native llama.cpp shard adapter | Layer-range/hidden-state I/O, native FFI/build boundary | Blocked on stock API and workspace `forbid(unsafe_code)`; needs an upstream/custom native backend and explicit safety/build decision; better as a time-boxed spike, not the main line now. |
| M6-B persistence first | Ledger WAL, directory/mesh/revocation floors/tombstones, rate state | Important operational hardening but does not close compute honesty; depends on audit record/state shape settled here. |
| M6-C ops hardening first | OS sandbox/rlimits, gateway HTTP limits, partial billing | Platform-specific and orthogonal; does not make `verified: true` mean replay-checked compute. |
| Async post-hoc audit service only | Records verified after settlement | Cannot reject unverified work before payment; M6-A keeps the record + verifier reusable for a later service/auditor pool and does synchronous gating first. |

## Global non-goals and honest residuals for M6-A

- No privacy tiers/TEE/crypto-2PC, no multi-mesh, no native llama.cpp sharding, no mesh shard
  transport.
- No llama.cpp/quantized replay or calibrated tolerance claims. Selected llama.cpp completions
  report `audit_replay = unavailable`; they are not claimed as replay-verified.
- No public randomness beacon, VRF, beacon consensus, or persistent beacon rounds. `LocalBeacon`
  is a **single-operator signed local demo beacon** whose seeds come from OS randomness; it is
  not public, unbiased, or independently verifiable against an operator that knows or
  withholds seeds. Public beacon remains M6 future work.
- Audit records are in-memory `Clone`/`Serialize` data attached to `ChatOutcome` and passed to
  the verifier; there is no audit record wire RPC, persistence, auditor pool, bonds,
  two-auditor rule, or external adjudication. `audit_id` is a canonical digest for indexing.
- Slashing is coordinator-local (the coordinator knows the trace it sent) and applies only
  to an attributed `AuditError::Mismatch` (`culprit()`), bounded by
  `min(stage cost, locked stake)` under one ledger lock when stake exists; it always
  withholds settlement on error. `Unsupported`, `InvalidRecord`, `Trust`, and
  `ReplayMismatch` never slash; selected non-forced `Unsupported` settles as `Unavailable`.
  A standalone third party can verify an audit record's consistency against signed receipts
  and deterministic replay, but cannot attribute a mismatch to a worker versus the record
  producer without independent trace attestation/canary probes; external slashing authority
  is deferred.
- Replay verifier supports only reserved canonical profiles keyed by exact reserved model id
  (`mock-tiny` -> `mock_model()`, `shard-ref-tiny` -> `reference_model()`): altered
  profile metadata under a reserved id is rejected as an attributed `Mismatch`, and only
  truly unknown model ids return `Unsupported`. No non-reference tokenizer/ring contract
  (M5-B).
- Replay verifier work is bounded (universal record validation + replay-profile bounds +
  reference sequence cap before any forward), but a maximal legitimate reference/speculative
  record still requires replay work comparable to a generation. Untrusted-byte decoding must
  bound input size before deserialization and callers should budget verification off the hot
  path; no audit record wire RPC exists in M6-A.
- No changes to wire v2, shard wire v1, receipt schema, manifest schema, ALPNs, mesh,
  directory/revocation, or existing whole-model/llama behavior (except audit gating/status
  fields documented here).

## Contracts

### 1. Audit seed, signed local beacon and selection helper (`tensornet-trust`)

New public items in `tensornet_trust` (crate gains `serde` and `getrandom` workspace deps):

- Constants:
  - `pub const BEACON_SCHEMA_V1: u16 = 1;`
  - `pub const BEACON_DOMAIN: &[u8] = b"tensornet.beacon.v1";`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct BeaconEntry { pub schema: u16, pub round: u64, pub seed: [u8; 32], pub issued_unix_ms: u64 }`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct SignedBeaconEntry { pub entry: BeaconEntry, pub signer: NodeId, pub signature: Vec<u8> }`
  - `SignedBeaconEntry::sign(identity: &Identity, entry: BeaconEntry) -> Result<Self, TrustError>`:
    rejects `entry.schema != BEACON_SCHEMA_V1` with `TrustError::InvalidBeacon`;
    message = `BEACON_DOMAIN` raw || `postcard(entry)` (canonical `codec::encode`; encode
    failure → existing `TrustError::Encode`); signature = `identity.sign(message)` 64 bytes;
    `signer = identity.node_id()`.
  - `SignedBeaconEntry::verify(&self) -> Result<(), TrustError>`: schema check, canonical
    encode, Ed25519 `Identity::verify` of signer/signature/message, signature length 64
    enforced; every failure maps to `TrustError::InvalidBeacon(String)` (encode failure may
    map `Encode`). No time checks inside `verify` (callers decide freshness).
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct AuditSeed { pub value: [u8; 32], pub beacon: Option<SignedBeaconEntry> }`
  - `AuditSeed::demo(request_id: &RequestId) -> Self` = `{ value: audit_seed_for(request_id), beacon: None }` (existing `audit_seed_for` unchanged).
  - `AuditSeed::validate(&self) -> Result<(), TrustError>`: when `beacon` is `Some`, require
    `beacon.verify()?` and `beacon.entry.seed == self.value` else
    `TrustError::InvalidBeacon("beacon seed does not match audit seed".to_owned())`; `None`
    is valid (demo/embedder-supplied seed; honesty documented).
- `pub trait AuditSeedSource: Send + Sync { fn seed_for(&self, request_id: &RequestId) -> Result<AuditSeed, TrustError>; }`
- `pub struct DemoAuditSeedSource;` implementing the trait by returning `AuditSeed::demo(request_id)` (derives `Clone, Copy, Debug, Default, PartialEq, Eq`).
- `pub struct LocalBeacon { identity: Identity, round: Mutex<u64> }` (no `Clone`; `Debug` may be omitted/redacted):
  - `LocalBeacon::new(identity: Identity) -> Self` initializes next round `0`.
  - `signer(&self) -> NodeId`.
  - `publish_at(&self, issued_unix_ms: u64) -> Result<SignedBeaconEntry, TrustError>`:
    under the round mutex (poison → `InvalidBeacon`), take current round `r`, checked_add 1
    (overflow → `InvalidBeacon`, state unchanged), fill 32-byte seed with `getrandom::fill`
    (failure → `InvalidBeacon`), build entry `{ schema: 1, round: r, seed, issued_unix_ms }`,
    sign with `self.identity`; round advances only on success (compute next before sign, commit
    round only after sign succeeds; or compute/sign outside lock and lock-update? Simpler:
    hold lock, check overflow, generate seed, sign, then store next round and drop; signing
    does not call back into the beacon).
  - `publish(&self) -> Result<SignedBeaconEntry, TrustError>` calls `publish_at` with current
    unix ms (`SystemTime` before epoch → `InvalidBeacon`).
  - `impl AuditSeedSource for LocalBeacon`: `seed_for(_request_id)` = `publish()` then
    `AuditSeed { value: entry.entry.seed, beacon: Some(entry) }`.
- `TrustError` adds `#[error("invalid beacon: {0}")] InvalidBeacon(String)` (existing variants/messages unchanged).
- `AuditSelector::selects(&self, seed: &[u8; 32], receipts: &[SignedReceipt]) -> Result<bool, TrustError>`:
  empty receipts → `Err(TrustError::EmptyChain)` before rate shortcuts; exactly one receipt →
  `is_selected(seed, &receipts[0])`; two or more → `is_selected_chain(seed, receipts)`.
  Existing `is_selected`/`is_selected_chain` unchanged.
- Tests (trust): `selects_matches_single_chain_and_rejects_empty` (0/10_000/1_000 rates,
  single and two-receipt chains, empty error); `beacon_entry_signs_verifies_and_rejects_tamper`
  (deterministic sign, verify, tampered seed/round/schema/signer/signature, truncated
  signature, wrong-schema sign error); `local_beacon_publishes_rounds_and_valid_seeds`
  (publish_at times, rounds 0,1,2 increments, verify, `seed_for` returns matching
  value/beacon proof, signer; round overflow simulated by setting round `u64::MAX` in a
  `#[cfg(test)]` helper or constructing then forcing via test-only method? Provide
  `#[cfg(test)] fn force_round(&self, round: u64)`; overflow publish errors and leaves round
  unchanged); `audit_seed_validation_checks_beacon_binding` (demo validate, beacon valid,
  seed mismatch, tampered proof; `AuditSeed::demo` equals `audit_seed_for`).

### 2. Audit records and deterministic replay verifier (new crate `tensornet-audit`)

New workspace member `crates/tensornet-audit` (`#![forbid(unsafe_code)]`, Apache-2.0, inherits
workspace package/lints). Dependencies: `async-trait`, `serde`, `thiserror`,
`tensornet-core`, `tensornet-crypto`, `tensornet-engine`, `tensornet-trust`. Dev-dependency:
`tokio` (workspace) for async unit tests. No other external crates.

`src/lib.rs` re-exports `record` and `replay` modules.

#### Records (`record.rs`)

- Constants:
  - `AUDIT_RECORD_SCHEMA_V1: u16 = 1;`
  - `AUDIT_RECORD_DOMAIN: &[u8] = b"tensornet.audit-record.v1";`
  - `MAX_AUDIT_STAGES: usize = 64;`
  - `MAX_AUDIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;` (= wire `MAX_OUTPUT_BYTES`)
  - `MAX_AUDIT_TRACE_OPS: usize = 8192;` (= 2 * reference max tokens)
  - `MAX_AUDIT_RING_BATCH_TOKENS: usize = 17;` (= 1 + M5-A `MAX_SPECULATION_TOKENS` 16)
  - `MAX_AUDIT_ROLLBACK_TOKENS: u32 = 16;` (= M5-A `MAX_SPECULATION_TOKENS`)
  - `MAX_AUDIT_TRACE_FORWARD_ROWS: usize = 69_632;` (= 4096 * 17)
- Reserved model ids: `mock-tiny` (`mock_model()`) and `shard-ref-tiny` (`reference_model()`).
  Replay-profile bounds (mock `max_tokens <= MOCK_MAX_TOKENS` 256; reference
  `max_tokens <= REFERENCE_MAX_TOKENS` 4096 and `prompt_len + max_tokens <=
  REFERENCE_MAX_SEQUENCE` 4096) are **not** universal record validation caps; they are
  applied only after canonical-profile identification inside the verifier, so selected
  unsupported engines remain `Unavailable` even with large `max_tokens`/layer counts.
- `#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)] pub enum AuditReplayStatus { NotSelected, Verified, Unavailable }`
  with `as_str(self) -> &'static str` returning `"not_selected"`, `"verified"`,
  `"unavailable"`.
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct AuditStage { pub node: NodeId, pub layer_lo: u32, pub layer_hi: u32, pub cost: u64, pub receipt: SignedReceipt }`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub enum RingTraceOp { Tokens(Vec<u32>), Rollback { tokens: u32 } }`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct RingTrace { pub ops: Vec<RingTraceOp>, pub tokens: Vec<u32> }`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub enum AuditTrace { Whole, Ring(RingTrace) }`
- `#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)] pub struct AuditRecord { pub schema: u16, pub request_id: RequestId, pub model: ModelProfile, pub messages: Vec<ChatMessage>, pub context_tokens: u32, pub max_tokens: u32, pub output: String, pub prompt_tokens: u32, pub completion_tokens: u32, pub cost: u64, pub stages: Vec<AuditStage>, pub trace: AuditTrace, pub seed: AuditSeed }`
- `AuditRecord::node(&self) -> Option<NodeId>` = last stage node.
- `AuditRecord::validate(&self) -> Result<(), AuditError>` — **universal** structural checks
  only (must pass for any legitimate coordinator completion, including unsupported engines
  whose fields exceed replay-profile bounds):
  - schema == 1; valid request id; `validate_model_id(model.id)`; `model.layers >= 1`
    (no upper replay bound); `validate_messages(messages)`; `context_tokens >= 1` (no upper
    replay bound); `max_tokens >= 1` (no upper replay bound); `output.len() <=
    MAX_AUDIT_OUTPUT_BYTES`; `prompt_tokens` any `u32` (zero allowed so unsupported engines
    are not rejected here); `completion_tokens <= max_tokens` (zero-token completions are
    representable so a fraudulent zero-token receipt is a replay mismatch, not an invalid
    record).
  - stages non-empty `<= MAX_AUDIT_STAGES`; contiguous non-empty layer ranges from `0` to
    exactly `model.layers`; each stage cost equals `completion_tokens * (layer_hi - layer_lo)`
    (checked u64) and sums (checked) to `record.cost`.
  - `seed.validate()`; any `TrustError` from seed validation maps to
    `AuditError::InvalidRecord(format!("invalid seed: {err}"))` (`Trust` is reserved for
    receipt-chain/signature verification). Seed validation happens in `audit_completion`
    before selection (see §3) and again here for standalone records.
  - trace:
    - `Whole`: exactly one stage.
    - `Ring(trace)`: `trace.tokens.len() == completion_tokens as usize`;
      `trace.ops.len() <= MAX_AUDIT_TRACE_OPS` and `trace.ops.len() as u64 <=
      2 * u64::from(max_tokens)`; each `Tokens(ids)`: `1 <= ids.len() <=
      MAX_AUDIT_RING_BATCH_TOKENS`; each `Rollback { tokens }`: `1 <= tokens <=
      MAX_AUDIT_ROLLBACK_TOKENS`; checked total forwarded rows across all `Tokens` ops
      `<= MAX_AUDIT_TRACE_FORWARD_ROWS` and `<= u64::from(max_tokens) *
      MAX_AUDIT_RING_BATCH_TOKENS as u64` (use u64/checked arithmetic so huge `max_tokens`
      cannot overflow). Token ids are not constrained to the reference vocabulary here
      (unsupported-model records must reach `Unsupported`); reference replay validates them.
  - Any violation → `AuditError::InvalidRecord(String)`.
  - Replay-profile bounds and trace replay validity live in `DeterministicReplay::verify`
    after model-family identification (§2 verifier). `AuditRecord`'s derived `Deserialize`
    has no implicit decode cap; embedders decoding untrusted bytes must cap input size before
    deserialization (documented residual; no wire RPC in M6-A).
- `AuditRecord::audit_id(&self) -> Result<Digest, AuditError>` =
  `digest_domain(AUDIT_RECORD_DOMAIN, codec::encode(self)?)`; encode failure →
  `AuditError::Encode(String)`. Deterministic, changes with any field, independent of
  construction.

#### Errors and verifier (`replay.rs`)

- `#[derive(Debug, Error)] pub enum AuditError` (no `PartialEq`, matching other error enums):
  - `Unsupported { model: String }` — display `"unsupported audit replay for model {model}"`;
  - `InvalidRecord(String)` — `"invalid audit record: {0}"`;
  - `Trust(#[from] TrustError)` — `"trust error: {0}"`;
  - `Mismatch { stage: usize, node: NodeId, reason: &'static str }` — display
    `"audit replay mismatch at stage {stage} ({node}): {reason}"`;
  - `ReplayMismatch(String)` — `"audit replay mismatch: {0}"`;
  - `Encode(String)` — `"audit record encoding failed: {0}"`.
  - `AuditError::culprit(&self) -> Option<(usize, NodeId)>` returns `Some((stage,node))` only
    for `Mismatch`.
  - `AuditError::is_unsupported(&self) -> bool` true only for `Unsupported`.
- `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub enum ReplayKind { WholeMock, WholeReference, RingReference }`
- `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct ReplayReport { pub kind: ReplayKind, pub prompt_tokens: u32, pub completion_tokens: u32, pub stages: usize }`
- `#[async_trait] pub trait ReplayVerifier: Send + Sync { async fn verify(&self, record: &AuditRecord) -> Result<ReplayReport, AuditError>; }`
- `#[derive(Clone, Copy, Debug, Default)] pub struct DeterministicReplay;` implements
  `ReplayVerifier`.

Exact `DeterministicReplay::verify` algorithm:

1. `record.validate()?` (universal envelope checks only).
2. Build `receipts: Vec<SignedReceipt>` from `record.stages` (clone) and call
   `verify_chain(&record.request_id, &receipts, Some(record.model.layers))?` (signatures,
   schema, request id, chunk indices, contiguous ranges, digest link, exact `0..layers`
   coverage; errors map to `AuditError::Trust`). Require `stage.node == receipt.signer` for
   every stage else `InvalidRecord("stage node does not match receipt signer")`; require
   `receipt.body.layer_lo/hi == stage.layer_lo/hi` and `receipt.body.chunk == index` else
   `InvalidRecord` (structure mismatch).
3. Canonical model-family identification by **reserved model id** (not full-profile equality):
   - `record.model.id == mock_model().id`: require `record.model == mock_model()` else
     `Mismatch { stage: 0, node: record.stages[0].node, reason: "model profile does not
     match canonical mock profile" }`; expected engine digest =
     `MockEngine::new().engine_digest()`; kind `WholeMock`; the audit trace must be `Whole`
     else `InvalidRecord("mock model requires a whole audit trace")`.
   - `record.model.id == reference_model().id`: require `record.model == reference_model()`
     else `Mismatch { stage: 0, node: record.stages[0].node, reason: "model profile does not
     match canonical reference profile" }`; expected engine digest =
     `ReferenceShardEngine::new().engine_digest()`; kind `WholeReference` (trace `Whole`) or
     `RingReference` (trace `Ring`).
   - Any other id → `Err(Unsupported { model: record.model.id.clone() })`, before any
     replay-profile bound or trace replay work (so unsupported engines with large
     `max_tokens`, layers, or context still report `Unsupported`/`Unavailable`).
   - Replay-profile bounds for known profiles, applied **before any engine call**:
     - mock: `record.max_tokens <= MOCK_MAX_TOKENS` (256) else `Mismatch { stage: 0, node:
       record.stages[0].node, reason: "request exceeds deterministic mock engine bounds" }`.
     - reference: `let prompt = reference_tokenize(&record.messages)`; error →
       `Mismatch { stage: 0, node: record.stages[0].node, reason: "prompt is outside
       reference replay bounds" }`; `prompt_len = prompt.len()`; require
       `record.max_tokens <= REFERENCE_MAX_TOKENS` (4096) and `prompt_len as u64 +
       u64::from(record.max_tokens) <= u64::from(REFERENCE_MAX_SEQUENCE)` (4096) else
       `Mismatch { stage: 0, node: record.stages[0].node, reason: "request exceeds reference
       replay sequence bounds" }`.
     - For `Ring(trace)` additionally require every token id inside every
       `RingTraceOp::Tokens(ids)` to be `< REFERENCE_VOCAB` else
       `ReplayMismatch("ring trace contains an invalid reference token")` (before engine
       work); `trace.tokens` ids are checked through simulation/comparison below.
   - Replay work note: the reference sequence cap and trace bounds are enforced before the
     first forward/rollback; a maximal legitimate trace still costs work proportional to a
     reference generation. The verifier is for bounded coordinator-produced records and
     policy-selected records; callers decoding untrusted bytes cap input before
     deserialization and budget verification off the hot path.
4. `Whole` replay:
   - signed body checks (all attributed to stage 0 / `receipt.signer == stage.node`):
     - `model_digest == record.model.digest` else `Mismatch` `"model digest does not match"`;
     - `engine_digest == expected engine digest` else `Mismatch` `"engine digest does not
       match"`;
     - `accepted_tokens == record.completion_tokens` else `Mismatch` `"accepted token count
       does not match"`;
     - `layer_lo == 0 && layer_hi == record.model.layers` else `Mismatch` `"layer range does
       not match"`.
   - `input_digest == messages_digest(messages)` (crypto error → `ReplayMismatch`) else
     `Mismatch` `"input digest does not match messages"`; `output_digest ==
     digest(output.as_bytes())` else `Mismatch` `"output digest does not match output"`.
   - Replay `GenerateRequest { request_id, model: record.model.id.clone(), messages,
     max_tokens, context_tokens }` with `MockEngine::new().generate(&req).await` or
     `ReferenceShardEngine::new().generate(&req).await`; engine error →
     `ReplayMismatch("replay engine failed: {err}")` (bounds above make over-cap requests a
     `Mismatch`, not an engine error).
   - Compare generation in order: `prompt_tokens` → mismatch reason `"prompt token count does
     not match replay"`; `completion_tokens` → `"completion token count does not match
     replay"`; `text` → `"output does not match replay"`; all attributed `Mismatch { stage: 0,
     node: receipt.signer, reason }`.
   - Return `ReplayReport { kind: WholeMock|WholeReference, prompt_tokens, completion_tokens,
     stages: 1 }`.
5. `Ring(trace)` replay (model is canonical reference; `prompt`/`prompt_len` from step 3):
   - per-stage signed checks (`stage = index`, `node = stage.node`):
     - `model_digest == model.digest` else `Mismatch` `"model digest does not match"`;
     - `engine_digest == expected reference engine digest` else `Mismatch` `"engine digest
       does not match"`;
     - `accepted_tokens == record.completion_tokens` else `Mismatch` `"accepted token count
       does not match"`.
   - `expected_input = messages_digest(&record.messages)` (crypto error → `ReplayMismatch`).
   - Fresh `ReferenceShardEngine`; open one session per stage with
     `ShardOpenConfig { request_id, chunk: index as u32, model: record.model.clone(),
     layer_lo: stage.layer_lo, layer_hi: stage.layer_hi, context_tokens:
     record.context_tokens }`; `record.context_tokens` is the **effective** context the
     coordinator sent (for reference ring, the clamped planning context; see §3); open
     errors → `ReplayMismatch("replay engine open failed: {err}")`.
   - Replay state: `input_transcripts[i]` and `output_transcripts[i]` for every stage
     (fresh `ShardTranscript`; only nonzero-stage input and non-final-stage output are
     used). `last = stages.len() - 1`.
   - Helper `forward_batch(kind)` (`Prompt` first call only, or `Tokens(ids)`): for each
     stage `i` in order:
     - input = stage 0: `Prompt { messages: record.messages.clone() }` for the prompt batch or
       `Tokens { ids: ids.clone() }`; stage `i > 0`: `Hidden(incoming_hidden.clone())`. Keep
       `incoming_hidden` for transcript updates.
     - `engine.forward_shard(ShardForwardRequest { request_id: clone, chunk: i as u32, input
       })`; error → `ReplayMismatch("replay forward failed: {err}")`.
     - Validate wire (`ShardForwardOutput::validate_wire`), role (`i < last` ⇒ `hidden Some,
       logits None`; `i == last` ⇒ `logits Some, hidden None`), columns (`hidden.cols() ==
       REFERENCE_HIDDEN` 8; `logits.cols() == REFERENCE_VOCAB` 16), rows:
       - prompt batch stage 0: `prompt_tokens == Some(prompt_len as u32)` and tensor rows ==
         `prompt_len`; all other stages/batches: `prompt_tokens == None`;
       - `Tokens(ids)`: rows == `ids.len()`; every stage's rows must equal the previous
         stage's rows (and row count > 0).
       Any violation → `ReplayMismatch("replay engine returned invalid output: ...")`.
     - Transcript updates mirror M5-A worker: for `i > 0`, `input_transcripts[i]
       .update_tensor(&incoming_hidden)`; for `i < last`, `output_transcripts[i]
       .update_tensor(&hidden_out)` (encode errors → `ReplayMismatch`). Carry `hidden_out`
       to the next stage; the final stage converts logits with `to_f32` (error →
       `ReplayMismatch`) and returns flat `rows * 16` values.
   - Prompt forward: `rows = forward_batch(Prompt)`; `token0 =
     reference_argmax(last row)` (error → `ReplayMismatch`); initialize
     `acceptance_ok = true`, `expected_rollback: Option<u32> = None`, `sim_pending = token0`,
     `sim_total = 0u64`, `sim_tokens: Vec<u32>`; append token0 using the bounded append rule:
     ```
     sim_total = sim_total.saturating_add(1);
     if sim_total > u64::from(record.max_tokens) { acceptance_ok = false; }
     if sim_tokens.len() < record.max_tokens as usize + 1 { sim_tokens.push(token); }
     ```
     (`record.max_tokens <= 4096` is already enforced before this point, so the capacity is
     small and cannot overflow on supported targets.)
   - Op loop (`idx` over `trace.ops`):
     - `Tokens(ids)`:
       - if `expected_rollback.is_some()` → `acceptance_ok = false; expected_rollback =
         None;` (do not abort; do not convert expectation divergence into
         `ReplayMismatch`, because tampered final logits legitimately change rollback
         expectations and must remain attributed to the final stage).
       - if `ids[0] != sim_pending` → `acceptance_ok = false`.
       - `rows = forward_batch(Tokens(ids.clone()))`; must equal `ids.len()`.
       - simulate exactly the M5-A coordinator: `d = ids.len() - 1`; iterate `j in 0..d`,
         `target = argmax(row j)`; append target via the bounded append rule; if `target !=
         ids[1+j]` then `rollback = d - j as u32`, `next_pending = target`, break; if all
         accepted: `bonus = argmax(row d)`; append bonus; `rollback = 0`;
         `next_pending = bonus`. Set `expected_rollback = (rollback > 0).then_some(rollback)`;
         set `sim_pending = next_pending`.
     - `Rollback { tokens }`:
       - if `expected_rollback != Some(tokens)` → `acceptance_ok = false` (covers stray,
         missing, and wrong-count rollbacks); then apply engine `rollback_shard(
         ShardRollbackRequest { request_id, chunk: i, tokens })` for every stage in order
         (engine error → `ReplayMismatch("replay rollback failed: {err}")`); set
         `expected_rollback = None`.
     - After the loop: if `expected_rollback.is_some()` → `acceptance_ok = false`.
   - Transcript/receipt digest comparison is a **single ascending stage loop**: for
     `i in 0..stages.len()`, compare stage `i`'s input digest first and its output digest
     second, returning on the first mismatch (one pass per stage, not separate all-input then
     all-output passes; this keeps a tampered non-final stage's hidden output attributed to
     that stage rather than to the downstream stage):
     - expected input digest: stage 0 `expected_input` (messages digest), otherwise
       `input_transcripts[i].finalize()`; compare `receipt.body.input_digest`, mismatch →
       `Mismatch { stage: i, node: stage.node, reason: "input digest does not match replayed
       transcript" }` (stage 0 reason `"input digest does not match messages"`).
     - expected output digest: last stage `digest(record.output.as_bytes())`, otherwise
       `output_transcripts[i].finalize()`; compare `receipt.body.output_digest`, mismatch →
       `Mismatch { stage: i, node: stage.node, reason: "output digest does not match replayed
       transcript" }` (last stage reason `"output digest does not match output"`).
   - After transcripts match:
     - `record.prompt_tokens == prompt_len as u32` else `Mismatch { stage: 0, node:
       stages[0].node, reason: "prompt token count does not match replay" }`.
     - Require `acceptance_ok && sim_total == trace.tokens.len() as u64 && sim_tokens ==
       trace.tokens && sim_total == u64::from(record.completion_tokens)` else `Mismatch {
       stage: last, node: stages[last].node, reason: "replayed logits do not match generated
       tokens" }`.
     - `expected_tokens = reference_greedy_tokens(&record.messages, record.max_tokens)` error
       → `ReplayMismatch("reference replay failed: {err}")`; `expected_output =
       reference_detokenize(&expected_tokens)` error → `ReplayMismatch`.
     - `record.completion_tokens == expected_tokens.len() as u32` else `Mismatch { stage:
       last, node: stages[last].node, reason: "completion token count does not match replay"
       }`; `trace.tokens == expected_tokens` else `Mismatch { stage: last, node:
       stages[last].node, reason: "generated tokens do not match reference greedy decode" }`;
       `record.output == expected_output` else `Mismatch { stage: last, node:
       stages[last].node, reason: "output does not match reference replay" }`.
   - Return `ReplayReport { kind: RingReference, prompt_tokens: prompt_len as u32,
     completion_tokens: expected_tokens.len() as u32, stages: stages.len() }`.
   - Notes: reference ring/whole generation always emits exactly `max_tokens` tokens, so
     `completion_tokens` must equal `max_tokens` through the checks above. Engine sessions are
     in a fresh engine dropped at the end; no timers are used. `ReplayMismatch` carries no
     culprit (no slashing); `Mismatch` carries the stage/node used for local slashing. A
     `max_tokens == 1` ring has no ops (`trace.ops` empty), and a single-stage ring works
     (no input transcript for stage 0 and no output transcript for the final stage).

#### Audit crate tests

- Helpers build valid mock whole records with real `MockEngine::generate` / `sign_receipt` /
  `AuditSeed::demo`; valid ring records are produced by coordinator tests in node (audit has
  no node dependency) and tampered there, while audit unit tests cover envelope/replay-bound
  behavior with synthetic/tampered records.
- `mock_whole_record_validates_and_replays`: universal validate, replay report `WholeMock`
  with exact prompt/completion counts, `audit_id` deterministic and changes when a field
  changes.
- `validation_rejects_universal_hostile_records`: wrong schema; invalid messages/model id;
  zero layers/context/max tokens; oversized output; completion > max_tokens; empty/too many
  stages; non-contiguous/zero/over-cover ranges; wrong stage cost or total cost; bad seed
  proof returns `InvalidRecord` (not `Trust`); ring trace len mismatch, empty/oversized token
  batch, zero/over rollback, ops count over `2*max_tokens`/constant, forward rows over
  relative/constant cap. Each returns `InvalidRecord`; no overflow with `max_tokens =
  u32::MAX` and huge layers/context (unbounded supported out-of-range fields still validate).
- `replay_profile_bounds_and_reserved_ids`: canonical profile mismatches under reserved ids
  (altered `layers`, `digest`, `weights_mb`, `kv_kb_per_token`) → attributed `Mismatch`
  stage 0/signer (mock and reference variants), never `Unsupported`; mock `max_tokens` 257+
  → attributed `Mismatch` (`"request exceeds deterministic mock engine bounds"`); reference
  `max_tokens > 4096` and prompt 4096 words + max_tokens 4096 → attributed `Mismatch` before
  any replay work; prompt > 4096 words (valid content but over the tokenizer cap) → attributed
  `Mismatch` `"prompt is outside reference replay bounds"` (a zero-word prompt is already
  invalid messages → `InvalidRecord` at universal validation); mock + ring
  trace → `InvalidRecord`; ring trace with out-of-vocabulary op token → `ReplayMismatch`.
- `mock_replay_detects_signed_output_and_field_mismatches`: a valid-signature receipt over
  wrong text → `Mismatch { stage: 0, node, .. }`; re-signed body mutations that keep a valid
  chain/record envelope (`engine_digest`/`model_digest`/`accepted_tokens`/`input_digest`/
  `output_digest`/output/prompt/completion counts with matching cost/receipt fields) yield
  `Mismatch`; range/schema/chunk/signature/link errors yield `Trust` or `InvalidRecord` as
  applicable; tampered signature without re-sign and output-digest mismatch without re-sign →
  `Trust`; zero-token mock receipt signed with zero completion → universal validate ok,
  replay `Mismatch` (completion/prompt mismatch, no panic).
- `unsupported_model_is_reported_even_with_large_fields`: valid signed fake-model whole
  records (including `max_tokens = 5000`, `layers = 5000`, `context_tokens =
  16_777_217`, `prompt_tokens = 0`) → `Unsupported`, `is_unsupported`, `culprit() == None`.
- `mock_model_with_ring_trace_is_invalid_record`.
- `replay_error_classification`: `Mismatch::culprit` returns stage/node; other variants None.

### 3. Coordinator audit gating, trace capture, slashing and status (`tensornet-node`)

- `tensornet-node` depends on `tensornet-audit`; re-export `AuditRecord`,
  `AuditReplayStatus`, `AuditError`, `DeterministicReplay`, `ReplayVerifier`, `ReplayReport`
  (and other public audit types needed by embedders/tests) from node root.
- `ChatOutcome` adds:
  - `pub audit_replay: AuditReplayStatus;`
  - `pub audit_record: Option<AuditRecord>;`
  Semantics: `audit_selected` remains the lottery result; `audit_replay` is `NotSelected`
  when not selected and not forced, `Verified` when selected/forced completion passed replay,
  `Unavailable` when selected but the verifier returned `Unsupported` (not forced);
  `audit_record` is `Some` whenever replay was attempted (selected or forced, including
  `Unavailable`), `None` otherwise. Existing fields (`stages`, `node`, etc.) unchanged.
- `NodeError` adds `#[error("audit failed: {0}")] Audit(#[from] AuditError)`.
- `Coordinator` fields add:
  - `audit_seed: Arc<dyn AuditSeedSource>` default `Arc::new(DemoAuditSeedSource)`;
  - `replay: Arc<dyn ReplayVerifier>` default `Arc::new(DeterministicReplay)`.
  Builders (no error, builder style):
  - `pub fn with_audit_seed_source(mut self, source: Arc<dyn AuditSeedSource>) -> Self`
  - `pub fn with_replay_verifier(mut self, verifier: Arc<dyn ReplayVerifier>) -> Self`
  Existing `Coordinator::new` signature/behavior unchanged (starter grant, defaults).
- `prepare_chat` validates `request.context_tokens in 1..=MAX_CONTEXT_TOKENS` for **all**
  models (same message `"context_tokens must be 1..={MAX_CONTEXT_TOKENS}, got {}"`, before
  model lookup/placement; the reference branch keeps its existing check), so any
  coordinator-completed request has a valid context hint. Whole `finish_request` also rejects
  `response.output.len() > MAX_OUTPUT_BYTES` with
  `NodeError::ReceiptMismatch("output exceeds maximum size")` before audit (ring already has
  the same check). Together with core/wire message and output limits, every legitimate
  coordinator completion satisfies universal `AuditRecord::validate`; custom transports
  bypassing wire frames must preserve these invariants.
- `prepare_chat` adds one defensive canonical-profile check after resolving the unique model and
  before pre-authorization/placement: if `model.id == mock_model().id` and `model !=
  mock_model()`, or `model.id == reference_model().id` and `model != reference_model()`, return
  `Err(NodeError::InvalidRequest(format!("model profile for reserved model id {} does not
  match the canonical profile", model.id)))` without contacting any worker. This pins the
  reserved ids so altered digest/layers/weights/KV metadata cannot reach placement; the
  verifier enforces the same rule independently for standalone records.
- Internal `Coordinator::audit_completion(&self, request_id: &RequestId, receipts:
  &[SignedReceipt], costs: &[u64], force: bool, build_record: impl FnOnce(AuditSeed) ->
  AuditRecord) -> Result<(bool, AuditReplayStatus, Option<AuditRecord>), NodeError>`:
  1. If `!force && self.audit.rate_bps() == 0`, return `(false, NotSelected, None)`
     immediately: no seed-source call (no local-beacon round/RNG/clock dependency), no
     record, no verifier call, preserving M5-A behavior for audit-disabled requests.
  2. `let seed = self.audit_seed.seed_for(request_id)?;` then `seed.validate()?;` — seed
     source/validation errors map to `NodeError::Trust` and fail the request before
     selection/settlement (never select on an unverified seed).
  3. `let selected = self.audit.selects(&seed.value, receipts)?;` (empty/error maps Trust).
  4. If `!selected && !force`: return `(false, NotSelected, None)` — no record built, no
     replay call.
  5. Build `record = build_record(seed)`; `record.validate().map_err(NodeError::Audit)?;`
     (universal validation; supported-profile replay bounds are applied inside the verifier
     after canonical-profile identification).
  6. `match self.replay.verify(&record).await`:
     - `Ok(_)` → `Ok((selected, Verified, Some(record)))`;
     - `Err(err)` if `!force && err.is_unsupported()` → `Ok((selected, Unavailable,
       Some(record)))`;
     - `Err(err)` otherwise: only when `err.culprit()` returns `Some((index, node))`
       (i.e. `AuditError::Mismatch`), acquire `self.ledger.lock()` **once**, read
       `account(node).stake_locked`, compute `amount = stake.min(costs.get(index).copied()
       .unwrap_or(0))`, and if `amount > 0` call `ledger.slash(node, amount)` under that
       same guard (zero stake/bound → no slash; poison → `NodeError::LedgerPoisoned`; slash
       error propagates `NodeError::Ledger`); release the guard and return
       `Err(NodeError::Audit(err))`. Non-`Mismatch` errors never slash. No settlement runs
       on any audit error.
   - Note: for `force` + unsupported, the `Unsupported` error is returned (no slash).
- Settlement ordering changes: at both completion endpoints, receipt-chain checks and audit
  gating run **before** `Ledger::settle_work` / `settle_work_batch`. A selected completion
  that fails replay moves no credits; slashing (only attributed `Mismatch`, if stake exists)
  is the only ledger mutation. Unselected/verified/unavailable completions settle exactly as
  before. `audit_selected` remains computed from the same receipt selector (single vs chain
  domain unchanged).
- Whole path (`finish_request`/`finish_for`): make async; `FinishContext` carries
  `infer_context_tokens` from `prepared.infer_context_tokens` (the effective context sent to
  the worker). After existing checks (receipt signer, chain, model, engine manifest,
  input/output digest, accepted tokens, cost) build stage/cost and `build_record` closure
  with:
  - `AuditRecord { schema: 1, request_id, model: model.clone(), messages:
    request.messages.clone(), context_tokens: infer_context_tokens, max_tokens:
    request.max_tokens, output: response.output.clone(), prompt_tokens:
    response.prompt_tokens, completion_tokens: response.completion_tokens, cost, stages:
    vec![AuditStage { node, layer_lo: 0, layer_hi: model.layers, cost, receipt:
    response.receipt.clone() }], trace: AuditTrace::Whole, seed }`.
  - `costs = [cost]`; `force_audit` false for public chat/stream, true for canary.
  - After audit passes: existing zero-cost skip else `ledger.settle_work(client, node, cost)`;
    return `ChatOutcome` with `audit_replay`, `audit_record`.
- Ring path trace capture (`execute_ring_inner`): create `ops: Vec<RingTraceOp>`. For every
  successful `ring_forward_chain` with `ShardForwardInput::Tokens { ids }`, push
  `RingTraceOp::Tokens(ids.clone())` (the prompt forward is implicit; no op). For every
  successful rollback round (`rollback > 0` after all stage `Rollback` RPCs returned
  `RolledBack`), push `RingTraceOp::Rollback { tokens: rollback }`. Final trace =
  `RingTrace { ops, tokens: emitted.clone() }`; pass it to `finish_ring`. Note retries/hot
  spares create a fresh trace per attempt (only the successful attempt's record is built).
- Ring finish (`finish_ring`): make async; after existing chain/all-signer/layer/model/engine/
  accepted/input/output/max_tokens checks and stage/payment/cost computation, before
  `settle_work_batch`:
  - `costs` = stage costs; `receipts` slice already available.
  - `build_record` closure:
    `AuditRecord { schema: 1, request_id: prepared.request_id.clone(), model:
    prepared.model.clone(), messages: prepared.request.messages.clone(), context_tokens:
    prepared.infer_context_tokens, max_tokens: prepared.request.max_tokens, output:
    output_text.to_owned(), prompt_tokens, completion_tokens, cost: total_cost, stages:
    stages.iter().map(|s| AuditStage { node: s.node, layer_lo: s.layer_lo, layer_hi:
    s.layer_hi, cost: s.cost, receipt: s.receipt.clone() }).collect(), trace:
    AuditTrace::Ring(trace), seed }` (`prepared.infer_context_tokens` is the effective
    clamped planning context passed to shard sessions).
  - Audit gate; after pass, `ledger.settle_work_batch(prepared.client, &payments)`; return
    `ChatOutcome` with `audit_replay`, `audit_record`. Audit failure is `RingFailure::Fatal`
    (cleanup closes already-finalized sessions idempotently), no replan, no settlement.
- Streaming path: forwarder/emitted semantics unchanged. `finish_for`/ring finish run audit
  gate at terminal receipt verification; audit failure after deltas returns `NodeError::Audit`
  (gateway emits SSE error, no finish chunk/`[DONE]`, no settlement). No retry after any
  delta. Audit gating runs once per terminal completion (not per speculative round).
- Internal flow refactor: `chat_prepared_impl(prepared, force_audit)` shared by
  `chat_prepared` (false) and canary (true); streaming uses force false.
  `chat_ring_prepared(prepared, deltas, force_audit)` and
  `execute_ring_attempt`/`execute_ring_inner`/`finish_ring` take the flag. Existing
  `MAX_ATTEMPTS=3`, timeouts, hot-spare retry rules unchanged.
- Slash policy tests use a pre-funded worker account passed to `Coordinator::new`:
  `Ledger` can be pre-populated with `grant_starter(worker, …)` and `lock_stake(worker, …)`
  before constructing the coordinator (client starter granted by constructor; different
  identities). Only attributed `AuditError::Mismatch` slashes, bounded by
  `min(stage cost, stake_locked)`, with stake read/update under one ledger lock; no-stake or
  zero-bound paths skip the slash. Concurrent audit failures on one worker therefore each
  slash at most the remaining stake and never classify as `Ledger` errors.

### 4. Canary probe API (`tensornet-node`)

New module `tensornet_node::canary` (re-exported at node root):
- `pub const CANARY_PROMPT: &str = "tensornet canary audit probe honest peer woven shard verified layer receipt";`
- `pub const CANARY_MAX_TOKENS: u32 = 8;`
- `pub const CANARY_CONTEXT_TOKENS: u32 = 64;`
- `#[derive(Clone, Debug)] pub struct CanaryReport { pub model: String, pub audit_id: Digest, pub outcome: ChatOutcome }`
- `impl Coordinator { pub async fn canary_probe(&self, model: &str) -> Result<CanaryReport, NodeError> }`:
  1. builds `ChatRequest { model: model.to_owned(), messages: vec![ChatMessage::new("user", CANARY_PROMPT)], context_tokens: CANARY_CONTEXT_TOKENS, max_tokens: CANARY_MAX_TOKENS }`;
  2. `let prepared = self.prepare_chat(request).await?;`
  3. `let outcome = self.chat_prepared_impl(&prepared, true).await?;` (forced replay
     verification regardless of `audit_bps`; normal placement, ring/speculation, streaming
     not used, normal billing/settlement on success).
  4. Require `outcome.audit_replay == AuditReplayStatus::Verified` and
     `outcome.audit_record` Some else `NodeError::Audit(AuditError::ReplayMismatch("canary
     audit record missing or not replay-verified".to_owned()))`; compute `audit_id =
     record.audit_id()?`; return `CanaryReport { model: model.to_owned(), audit_id, outcome }`.
  - Forced replay + unsupported verifier returns `NodeError::Audit(AuditError::Unsupported)`
    (no settlement, no slash); forced replay + mismatch returns
    `NodeError::Audit(AuditError::Mismatch ...)` after scoped slash, no settlement.
    `audit_selected` in the outcome still reflects the configured audit lottery (it may be
    false when bps=0), while `audit_replay` is `Verified`; `audit_record` is `Some`.
  - Canary is a live compute probe of the configured transport/placement (whole mock/ref or
    reference ring, including configured speculation/rollback); no external beacon/auditor
    pool claim.

### 5. Gateway and CLI status (`tensornet-gateway`, `tensornet-cli`)

- Gateway `ApiError::from(NodeError)`: add `NodeError::Audit(error) => 502 Bad Gateway`,
  `type: "verification_failed"`, `message: error.to_string()` (inner `AuditError` display).
  Existing mappings unchanged.
- Gateway `x_tensornet` metadata (`x_tensornet_metadata`, used by non-stream body and SSE
  finish chunk) adds `"audit_replay": outcome.audit_replay.as_str()` always alongside
  `audit_selected`; `ring` metadata only when `stages.len() > 1` unchanged. No full audit
  record is exposed in HTTP metadata (prompts stay out of gateway metadata; embedders/tests
  can use `ChatOutcome.audit_record`). Docs must state `verified: true` means receipt-chain/
  binding verification only; compute-replay status is the separate `audit_replay` field
  (`verified` / `unavailable` / `not_selected`), and `unavailable` still settles for an
  unsupported engine.
- CLI:
  - `CliError::from_node`: `NodeError::Audit(_)` gets help `"The worker's answer failed audit
    replay verification and was not settled."`; message from error display unchanged style.
  - `run_demo` JSON adds `"audit_replay": outcome.audit_replay.as_str()` and
    `"audit_id": outcome.audit_record.as_ref().and_then(|r| r.audit_id().ok()).map(hex::encode)`
    (null when no record). Human `receipt_line` uses a pure helper
    `audit_status_label(AuditReplayStatus, selected: bool) -> &'static str`:
    selected + `Verified` → `"selected for audit · replay verified"`, selected +
    `Unavailable` → `"selected for audit · replay unavailable"`, selected + `NotSelected` →
    `"selected for audit"`, not selected + `Verified` → `"replay verified"`, otherwise
    `"not selected for audit"`; keeps layers/signer text.
  - `run_serve` uses the gateway metadata automatically; no new CLI flags/commands.
- Existing CLI tests updated only for new fields/assertions; no behavior change to existing
  tests. CLI demo uses 1,000 bps and random request ids, so tests must not assert an exact
  lottery outcome; they assert key presence/shape and consistency (`audit_selected` bool,
  `audit_replay` valid status, `audit_id` null iff record absent) and unit-test the pure
  status helper.

### 6. Verification, docs and delivery

- Test matrix (new tests in addition to existing; count recorded at delivery):
  - trust: seed/beacon/selects (4 new tests above).
  - audit: universal validation/bounds (including huge `max_tokens`/layers/context and bad
    seed → `InvalidRecord`), mock whole replay, signed-tamper/mismatch cases, zero-token mock
    replay mismatch, unsupported even with large fields, reserved-id canonical profile
    mismatches (layers/digest/weights/kv for mock + reference), mock over-cap `max_tokens`,
    reference over-cap/early sequence bound, mock ring invalid, ring op invalid token,
    classification.
  - node: auth/audit/slash/status/canary/ring (minimum set):
    1. `whole_mock_audit_selected_replays_and_settles` (outcome flags, record validates and
       independently verifies, ledger balances/journal unchanged vs baseline);
    2. `whole_mock_audit_not_selected_has_no_record` (bps 0, spy seed source and spy verifier
       prove neither is called and no record is built); plus direct nonzero-rate unselected
       `audit_completion` test with deterministic seed/receipts where `selects` is false:
       seed source called once/seed validated, `build_record` closure never called, verifier
       never called, returns `(false, NotSelected, None)` and a normal request still settles;
    3. `whole_mock_streaming_audit_selected_replays_and_settles`;
    4. `whole_reference_whole_placement_replays` (reference whole path, record Whole);
    5. `whole_mock_tampered_engine_audit_rejects_slashes_and_does_not_settle` (Error::Audit
       Mismatch stage 0, client spent/worker earned 0, slash bounded by stage
       cost/stake, Slash journal, no request Spend/Earn); plus no-stake variant no slash but
       rejection;
    6. `unsupported_selected_completion_is_unavailable_and_settles` (custom model profile,
       status Unavailable, record Some, settles, verifier Unsupported); plus out-of-bounds
       unsupported model (`max_tokens = 5000`, `layers = 5000`) still Unavailable/settles;
    7. `over_cap_mock_receipt_is_attributed_mismatch` (fake service signs valid receipt with
       `max_tokens = 300`; replay bounds reject as Mismatch stage 0, no settlement, stake
       slash bounded);
    8. `selected_zero_token_mock_completion_is_rejected_without_slash_or_ledger_error`
       (bps 10_000, ZeroTokenService: Audit Mismatch, client/worker balances unchanged, no
       `LedgerError::ZeroAmount`, zero stake bound → no slash);
    9. `reserved_id_altered_profiles_are_rejected_in_prepare_chat` (mock/reference altered
       layers/digest/weights/kv → `InvalidRequest`, no worker contact/preauth movement);
    10. `canary_probe_forces_verified_replay_and_rejects_tampered_engine` (audit bps 0,
        whole mock canary report/replay Verified/audit_id/record; normal request not replayed;
        tampered canary Audit error/no settlement; unsupported canary Audit Unsupported and
        no slash/no settlement);
    11. `canary_on_reference_ring_with_speculation_verifies` (two-worker ring canary with
        off-by-one/rollback draft, bps 0, outcome audit_replay Verified, record trace Ring
        with Rollback op, settles; forced bytecode threading through ring path);
    12. `custom_seed_source_and_local_beacon_proofs_are_used` (seed [7;32] selection matches;
        LocalBeacon proof validates and is recorded; failing seed source with bps 0 is never
        called, with bps 10_000 fails `NodeError::Trust` before selection/settlement; invalid
        returned seed proof fails Trust before selection);
    13. ring audit selected (no speculation) replays/verifies/settles and record Ring trace
        validates; speculation with rollback (WrongDraft / off-by-one prefix) replay verifies
        and captures Rollback ops; ring `max_tokens = 1` has empty ops and verifies;
    14. synthetic valid one-stage ring record (built in a test helper with
        `ReferenceShardEngine`, signed receipt, canonical reference model, trace
        `ops = [Tokens([pending])]`; planner/whole-fit makes a coordinator single-stage ring
        unreachable in normal placement) replays and verifies as `RingReference`;
    15. ring streaming audit selected verifies/settles;
    16. ring malicious stage0 hidden tamper (custom `ShardEngine` wrapper with reference
        digest) → Audit Mismatch stage 0/node, no settlement, slash stage0 stake bound;
    17. ring malicious final logits tamper → Audit Mismatch last stage/node (after transcript
        checks pass), including a trace whose rollback expectations differ, no settlement,
        slash final stage stake bound;
    18. ring tampered trace rollback ops (missing rollback, extra stray rollback, wrong
        count) → rejected (Mismatch/ReplayMismatch, no panic, no settlement; no slash when
        ReplayMismatch); final logits attribution preserved for valid trace shape;
    19. ring audit failure during streaming after deltas → Audit error, no settlement,
        sessions closed;
    20. `concurrent_audit_failures_slash_remaining_stake_atomically` (two concurrent
        tampered mock chats on one worker with stake 100 and cost 60: both return
        Audit(Mismatch), never Ledger; total slash 100 = min(2*cost, stake), exact journal
        sum, no request Spend/Earn);
    21. `MAX_SPECULATION_TOKENS + 1 == MAX_AUDIT_RING_BATCH_TOKENS` and
        `MAX_SPECULATION_TOKENS == MAX_AUDIT_ROLLBACK_TOKENS` (drift guard);
    22. all-model `prepare_chat` context validation (`context_tokens = 0` and
        `MAX_CONTEXT_TOKENS + 1` rejected with the exact message) and whole `finish_request`
        oversized output rejection before audit (`ReceiptMismatch`), keeping universal record
        validation airtight for custom transports.
  - gateway: metadata assertions (`audit_replay` not_selected/verified/unavailable), ring
    metadata adds key; audit error mapping HTTP 502 `verification_failed` with message;
    unsupported selected model returns 200 with `audit_replay: "unavailable"` and settles;
    tampered mock worker selected returns 502 `verification_failed` without settlement;
    streaming after-delta audit failure emits error event without finish/`[DONE]` and no
    settlement; update existing expectations only where new key required.
  - cli: update identity-key demo JSON test to assert `audit_replay` shape consistency and
    `audit_id` null-or-64-hex consistency without asserting lottery outcome; unit test pure
    audit status labels.
- Env-gated verification must still pass: `tensornet-llama` real tests (5/5) and
  `tensornet-iroh --test real_llama` (2/2) with the existing GGUF/llama-server env; real llama
  selections are `Unavailable` (not replayed) and settle as before; no new env tests required
  (optional local CLI demo/JSON evidence recorded).
- Gates per commit: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --
  -D warnings`, `cargo test --workspace --locked`,
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`; fresh subagent review before
  every commit; fix/re-review findings to none; push, wait CI green, record.
- Docs updated: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`
  (new rows for audit seed/beacon, audit records/bounds, canonical profile pinning,
  deterministic replay gate, trace capture, scoped attributed slashing, canary, status;
  explicit residuals: `verified` != compute replay, `Unavailable` settles, local beacon is
  single-operator self-attested with no freshness/round-monotonicity/anchor, slashing only
  local attributed `Mismatch`, external adjudication/persistence/public beacon/llama tolerance
  deferred), `docs/roadmap.md` M6-A delivered record + deferred items, spec/plan marked
  delivered with commit list, test counts, env/CI evidence.
- Compatibility notes: `ChatOutcome` gains two fields (same pattern as M5-A `stages`);
  `TrustError` gains `InvalidBeacon`; `tensornet-trust` deps add workspace serde/getrandom;
  new workspace crate `tensornet-audit`; `Cargo.lock` updated for workspace package graph;
  no wire/ALPN/receipt/manifest/CLI-flag/HTTP-route changes; `prepare_chat` gains reserved-id
  profile validation (previously accepted); gateway JSON gains `audit_replay` (documented
  additive field); `NodeError::Audit` is additive and mapped to 502 `verification_failed`.

## Builder-check record

Round 1 (fresh subagent, draft at `2026-12-26`): findings **1 High (#1 canonical-profile
bypass), 2 Medium (#2 unsupported validation bounds, #3 replay work/early sequence cap), 7
Low (#4 seed error classification, #5 seed source validation/skip at bps 0, #6 single-lock
slash, #7 supported over-cap classification, #8 replay precision gaps, #9 test gaps, #10
docs/claims)**, all folded into this revision:
- #1: reserved model ids pinned in `prepare_chat` (`InvalidRequest`) and verifier identifies
  family by reserved id then requires full canonical profile (`Mismatch` attributed stage 0
  first stage node), only unknown ids are `Unsupported`; tests for layers/digest/weights/kv.
- #2: `AuditRecord::validate` is universal only (no replay bounds on layers/max_tokens/
  context/prompt_tokens/output beyond protocol output cap/stage count/cost/coverage);
  `DeterministicReplay::verify` identifies family and applies replay bounds before work;
  unsupported models with large fields return `Unsupported`/`Unavailable` and settle; tests.
- #3: verifier tokenizes and enforces `prompt_len + max_tokens <= 4096` plus engine token caps
  before any engine call; invalid ring op token rejected early; replay-work/trust contract and
  bounded-decoding note added; adversarial prompt 4096 + max_tokens 4096 test.
- #4: seed validation errors map to `InvalidRecord("invalid seed: ...")` in record validation;
  tests aligned.
- #5: `audit_completion` skips seed source entirely when `!force && rate_bps == 0`, otherwise
  calls `seed.validate()` immediately and maps failures to `NodeError::Trust` before
  selection; tests with spies/failing source.
- #6: stake read + min + zero-skip + `Ledger::slash` under one ledger mutex; concurrent slash
  test added.
- #7: supported out-of-replay-bounds (mock `max_tokens > 256`, reference >4096/sequence)
  classified as attributed `Mismatch` before work; slashing only `Mismatch`; over-cap mock
  test added.
- #8: exact op state machine pinned (pending-rollback check on next Tokens, bounded
  sim_tokens/sim_total rule, hidden/logits column checks, rollback op handling, effective
  context stored, missing/extra/wrong rollback tests, max_tokens=1/single-stage tests).
- #9: added spy verifier/seed source, ring canary + speculation, unsupported out-of-bounds,
  over-cap mock, zero-token selected, concurrent slash, rollback tamper, gateway unavailable/
  tampered/SSE, CLI lottery-independent assertions/status helper tests.
- #10: docs/claims qualified (`verified` vs `audit_replay`, only attributed `Mismatch`
  slashes, `Unavailable` settles, local beacon self-attested/no freshness/anchor).

Round 2 (same reviewer, revised spec): **No High/Medium findings**. Five remaining Lows
folded into this revision:
1. transcript digest comparison pinned as one ascending stage loop (input then output per
   stage) so non-final hidden tampering is attributed to that stage;
2. prompt-tokenization test vector corrected to >4096-word valid prompt (zero-word/blank
   content is already invalid messages → `InvalidRecord`);
3. universal-validation guarantee tightened by validating `context_tokens
   1..=MAX_CONTEXT_TOKENS` for all models in `prepare_chat` and rejecting whole
   `output.len() > MAX_OUTPUT_BYTES` in `finish_request`; test 22 added;
4. nonzero-rate unselected `audit_completion` spy test added to test 2;
5. wording/nits fixed (`round-monotonicity`, synthetic one-stage ring helper, precise
   mutation expectations).

Builder-check complete: no High/Medium findings remain; plan may proceed.

## Delivered record (2026-12-26)

- Feature commits: `c806a95` (trust audit seed sources + signed local beacon + `selects`),
  `29b4ee0` (new `tensornet-audit` crate: bounded audit records + deterministic replay),
  `5bd969d` (node pre-settlement audit gate, ring trace capture, scoped slashing, reserved
  canonical profile filtering, streaming disconnect guard, outcome/error fields),
  `71dd455` (deterministic canary probe API), `bd4a9e2` (gateway `x_tensornet.audit_replay` +
  tests, CLI status/help/JSON audit id), plus docs/verification commits. All review findings
  (1 High + 2 Medium + 7 Low in Task 3, 2 Low in Task 5, 2 Low in Task 1, 3 Low in Task 2,
  builder-check 1 High + 2 Medium + 12 Low) were fixed and re-reviewed to **No findings**
  before every commit.
- Verification: workspace **575 passed + 7 ignored**; env-gated real tests **5/5** llama +
  **2/2** iroh `real_llama`; public two-process P2P smoke (real llama A + mock B over QUIC)
  returned `"The capital of France is Paris."` (8 completion tokens, prompt 35, cost 240,
  verified, `audit_replay: not_selected`, both nodes exit 0, no leftover llama-server); CLI
  demo mock evidence 60 runs (54 `not_selected`, 6 `verified` with 64-hex `audit_id`) and a
  selected real llama run (Paris, 8 tokens, cost 240, `audit_replay: unavailable`, `audit_id`
  present); fmt/clippy/test/doc gates clean.
- CI: pending Task 7 — docs commit/run placeholders are recorded in this file, roadmap and
  plan; the CI record commit fills the pushed commit/run id/duration/status after `origin/main`.
  See roadmap M6-A delivered record.
