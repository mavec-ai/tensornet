# M6-A Audit Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution with fresh subagent review before every commit) to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Ship M6-A: pluggable audit seed source + signed local demo beacon, bounded audit records, deterministic replay verification for mock whole and reference whole/ring (speculation/rollback trace), coordinator pre-settlement audit gating with attributed `Mismatch` slashing only, canonical reserved-model profile pinning, canary probe API, gateway/CLI `audit_replay` status, docs, env/CI evidence.

**Architecture:** `tensornet-trust` owns audit seed/beacon types, `AuditSeedSource`, `LocalBeacon`, and selector helper. New crate `tensornet-audit` owns universal `AuditRecord` validation, canonical family/replay-bound checks, and `DeterministicReplay` (`ReplayVerifier`) with exact mock/reference replay including ring transcript replay and speculation simulation. `tensornet-node` builds records, captures ring traces, gates settlement on audit, slashes only attributed `Mismatch` under one ledger lock, exposes `audit_replay`/`audit_record`, pins reserved canonical profiles in `prepare_chat`, and adds `Coordinator::canary_probe`. Gateway maps `NodeError::Audit` to 502 and reports `x_tensornet.audit_replay`; CLI reports status/audit id. Gateway/CLI/README/docs surface semantics honestly (`verified` = receipt binding; `audit_replay` separate).

**Tech Stack:** Rust workspace edition 2024/rust-version 1.91, `#![forbid(unsafe_code)]`, tokio, async-trait, serde/postcard, thiserror, BLAKE3/Ed25519, existing workspace crates only.

**Spec:** `docs/superpowers/specs/2026-12-26-m6a-audit-replay-design.md` (builder-check passed: No High/Medium after 2 rounds; 10+5 Lows folded). Read the spec with every task; the spec fixes exact contracts, error strings/reasons, bounds, replay pseudocode and tests.

## Global Constraints

- No new external crates; no `unsafe`; `tensornet-trust` adds only workspace `serde` + `getrandom`; new workspace member `tensornet-audit` (deps: async-trait, serde, thiserror, tensornet-core/crypto/engine/trust; dev tokio). Update `Cargo.lock` with cargo (`cargo check --workspace`/`cargo test`) before `--locked` gates.
- Preserve wire v2, shard wire v1, receipt/manifest schemas, ALPNs, mesh, mesh sharding, directory/revocation behavior, and existing whole-model/llama behavior except the documented additive fields/checks: `ChatOutcome::{audit_replay, audit_record}`, `NodeError::Audit` -> gateway 502 `verification_failed`, gateway `x_tensornet.audit_replay`, CLI demo JSON `audit_replay`/`audit_id`, `prepare_chat` context validation for all models + reserved-id canonical profile dismissal, whole output-length check, audit gating before settlement, audit-disabled (`rate_bps == 0`) skipping seed/verifier.
- Never touch `/Users/deni/Developer/dinoe`, xocr dirs/caches, or CoreSimulator devices; Apache-2.0; credits/stake wording only (no token/coin wording); no speedup/WAN/LLM-quality/privacy claims; local beacon/public beacon and llama tolerance residuals stay explicit.
- Every task: tests first (expected failure), implement, targeted tests, full gates (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), fresh subagent review of staged diff before commit, resolve findings/re-review until no findings, then commit. Track boxes in this file.
- Work inline in `/Users/deni/Developer/tensornet` on `main`; keep working tree staged/clean per commit; no unrelated changes.

## Review Focus

1. **Canonical profile/audit bypass** — reserved ids `mock-tiny`/`shard-ref-tiny` rejected in `prepare_chat` when non-canonical; verifier identifies by reserved id then requires exact canonical profile; altered layers/digest/weights/KV never `Unsupported`; unknown ids `Unsupported` even with huge fields.
2. **Validation split / bounds** — universal `AuditRecord::validate` passes legitimate unsupported completions (huge layers/max_tokens/context, prompt_tokens any, zero completion); replay-profile bounds (mock <=256, reference <=4096 + prompt+max <=4096) and ring op token vocab checked before any engine call/work; seed errors map `InvalidRecord` in record validation, `NodeError::Trust` in gating.
3. **Replay equivalence** — exact M5-A transcript update order (input then output per forward, rollback no transcript), speculation acceptance/rollback formula, bounded `sim_total`/`sim_tokens` rule, hidden cols 8 / logits cols 16, pending/rollback expectation state machine, transcript comparison in one ascending stage loop (input then output), `max_tokens=1`/empty ops/single-stage ring.
4. **Settlement/slashing races** — audit before settlement; skip seed/verifier at rate 0 unless forced; rate>0 seed validated before selection; no record/verifier when unselected and not forced; only `Mismatch` culprit slashes; bound/read/slash under one ledger lock; no settlement on any audit error; streaming audit failure after deltas; hot-spare cleanup unaffected.
5. **Status/claims** — `Unavailable` settles and is not compute verification; gateway `verified` remains receipt binding; CLI lottery-independent tests; docs residuals honest.

---

### Task 1: Audit seed sources, signed local beacon and selection helper (`tensornet-trust`)

**Files:**
- Create: `crates/tensornet-trust/src/beacon.rs`
- Modify: `crates/tensornet-trust/src/lib.rs`, `crates/tensornet-trust/Cargo.toml`, `Cargo.lock`

**Interfaces:**
- Consumes: `RequestId`, `NodeId`, `codec::{encode,decode}` (core), `Identity`, `CryptoError` (crypto), existing `AuditSelector`, `audit_seed_for`.
- Produces (re-exported at `tensornet_trust` root): `BEACON_SCHEMA_V1`, `BEACON_DOMAIN`, `BeaconEntry`, `SignedBeaconEntry::{sign, verify}`, `AuditSeed::{demo, validate}`, `AuditSeedSource`, `DemoAuditSeedSource`, `LocalBeacon::{new, signer, publish, publish_at}` + `AuditSeedSource for LocalBeacon`, `TrustError::InvalidBeacon(String)`, `AuditSelector::selects(&self, seed: &[u8;32], receipts: &[SignedReceipt]) -> Result<bool, TrustError>`.

- [x] **Step 1: Write failing tests** in `beacon.rs`/lib tests per spec §1:
  - `selects_matches_single_chain_and_rejects_empty` (rates 0/10_000/1_000; one and two receipts; empty -> `EmptyChain` before rate shortcuts; single matches `is_selected`, chain matches `is_selected_chain`).
  - `beacon_entry_signs_verifies_and_rejects_tamper` (deterministic sign/verify; manual message = `BEACON_DOMAIN || postcard(entry)`; reject wrong schema on sign and verify, tampered seed/round/schema/signer/signature, truncated signature; `InvalidBeacon` errors).
  - `local_beacon_publishes_rounds_and_valid_seeds` (`publish_at(100/200/300)` rounds 0,1,2 and issued times, verify, signer; `seed_for` returns matching value+proof; `#[cfg(test)]` helper forces round `u64::MAX` and asserts overflow errors without changing round; tampered returned proof fails validate).
  - `audit_seed_validation_checks_beacon_binding` (`AuditSeed::demo` equals `audit_seed_for`, validates; valid beacon validates; seed mismatch/tampered proof -> `InvalidBeacon`).
- [x] **Step 2: Run `cargo test -p tensornet-trust --locked`** expecting failure (missing items/Authority/env). Update `Cargo.toml` deps first if needed; run `cargo check -p tensornet-trust` without `--locked` once to update lock if needed.
- [x] **Step 3: Implement** per spec §1: `beacon_message` canonical domain+postcard; `sign` checks schema; `verify` schema+encode+Ed25519; `AuditSeed::validate`; `LocalBeacon` mutex/round/OS RNG/clock with round commit only on success; trait impl; `TrustError::InvalidBeacon`; `selects` helper; re-exports. Keep existing audit selector domains/math/API unchanged.
- [x] **Step 4: Run `cargo test -p tensornet-trust --locked`** all pass; existing tests unchanged.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §1; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(trust): add audit seed sources and signed local beacon`.

---

### Task 2: Audit records and deterministic replay verifier (new crate `tensornet-audit`)

**Files:**
- Modify: `Cargo.toml` (workspace members), `Cargo.lock`
- Create: `crates/tensornet-audit/Cargo.toml`, `src/lib.rs`, `src/record.rs`, `src/replay.rs`

**Interfaces:**
- Consumes: core types (`RequestId`, `NodeId`, `Digest`, `ModelProfile`, `ChatMessage`, `validate_messages`, `validate_model_id`, `codec`, `ShardForwardInput`, `ShardForwardOutput`, `MAX_SHARD_*`), crypto (`digest`, `digest_domain`, `messages_digest`, `verify_receipt`? chain via trust), trust (`verify_chain`, `AuditSeed`, `TrustError`), engine (`Engine`, `MockEngine`, `mock_model`, `MOCK_MAX_TOKENS`, `ShardEngine`, `ReferenceShardEngine`, `reference_model`, `reference_tokenize`, `reference_greedy_tokens`, `reference_detokenize`, `reference_argmax`, `REFERENCE_*`, `ShardOpenConfig`, `ShardForwardRequest`, `ShardRollbackRequest`, `ShardCloseRequest`, `ShardForwardOutput`), `ShardTranscript`.
- Produces (re-exported from crate root):
  - `record`: `AUDIT_RECORD_SCHEMA_V1`, `AUDIT_RECORD_DOMAIN`, `MAX_AUDIT_STAGES`, `MAX_AUDIT_OUTPUT_BYTES`, `MAX_AUDIT_TRACE_OPS`, `MAX_AUDIT_RING_BATCH_TOKENS`, `MAX_AUDIT_ROLLBACK_TOKENS`, `MAX_AUDIT_TRACE_FORWARD_ROWS`, `AuditReplayStatus::{NotSelected,Verified,Unavailable}` + `as_str`, `AuditStage`, `RingTraceOp`, `RingTrace`, `AuditTrace`, `AuditRecord::{validate, audit_id, node}`.
  - `replay`: `AuditError::{Unsupported, InvalidRecord, Trust, Mismatch, ReplayMismatch, Encode}` + `culprit`/`is_unsupported`, `ReplayKind`, `ReplayReport`, `ReplayVerifier` (async-trait), `DeterministicReplay` impl.
- Crate `#![forbid(unsafe_code)]`, Apache-2.0/workspace metadata.

- [x] **Step 1: Write failing tests** in `record.rs`/`replay.rs` for spec §2:
  - helper builds valid mock whole record with real `MockEngine::generate`, `sign_receipt`, `messages_digest`, `AuditSeed::demo`, canonical model/engine digest, cost/tokens.
  - `mock_whole_record_validates_and_replays` (validate, report WholeMock prompt/completion/stages=1, audit_id deterministic + field-sensitive).
  - `validation_rejects_universal_hostile_records` (all universal invalid cases including bad seed -> `InvalidRecord`; huge layers/max_tokens/context pass universal; ring trace len/op/batch/rollback/forward-row bounds with overflow-safe math; zero-token completion allowed universal).
  - `replay_profile_bounds_and_reserved_ids` (altered layers/digest/weights/kv under mock & reference reserved ids -> attributed `Mismatch` stage 0/node; mock max_tokens 257; reference max_tokens 4097 and prompt 4096+max 4096; prompt >4096 valid words -> attributed `Mismatch`; blank prompt -> `InvalidRecord`; mock+ring -> `InvalidRecord`; ring op token >=16 -> `ReplayMismatch`; no `Unsupported` for reserved ids).
  - `mock_replay_detects_signed_output_and_field_mismatches` (wrong output with valid signature -> Mismatch stage 0/node; re-signed engine/model digest, accepted tokens, input/output digest, output/prompt/completion counts with consistent cost/receipts -> Mismatch; tampered signature/output digest without re-sign -> Trust; zero-token valid signed receipt -> universal ok + replay Mismatch).
  - `unsupported_model_is_reported_even_with_large_fields` (fake model whole signed receipt with max_tokens 5000, layers 5000, context 16_777_217, prompt_tokens 0 -> Unsupported, culprit None).
  - `single_stage_ring_record_replays` (helper builds canonical reference one-stage record with `reference_greedy_tokens`/`reference_detokenize`, receipt signed over messages/output digests, trace `Ring { ops: [Tokens([expected[0]])], tokens: expected[..2] }`, accepted 2; verify -> RingReference; also tamper output/receipt -> Mismatch; max_tokens=1 variant empty ops verifies).
  - `replay_error_classification` (culprit only Mismatch; is_unsupported only Unsupported).
- [x] **Step 2: Run `cargo test -p tensornet-audit --locked`** expecting failure before implementation (after workspace member/Cargo.toml; update lock once without `--locked`).
- [x] **Step 3: Implement** per spec §2 exactly:
  - `record.rs`: types/serde derives, universal `validate` (no replay caps), seed error `InvalidRecord("invalid seed: ...")`, `audit_id`, `node`.
  - `replay.rs`: verifier steps 1–5 precisely, including canonical reserved-id family/profile checks, mock/reference replay bounds before any engine calls, early reference tokenization + sequence cap, ring op token vocab precheck, ring session replay with transcript updates/column checks/rows, bounded sim append rule, expected_rollback state machine, single ascending stage transcript comparison loop, acceptance/output/greedy checks, exact static reasons/strings and error mappings.
  - Dev tests use tokio only where awaiting verifier.
- [x] **Step 4: Run `cargo test -p tensornet-audit --locked`** all pass.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §2; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(audit): add audit records and deterministic replay verification`.

---

### Task 3: Coordinator audit gating, ring trace, slashing, reserved profiles, node tests (`tensornet-node`, gateway error arm)

**Files:**
- Modify: `crates/tensornet-node/Cargo.toml` (dep `tensornet-audit`), `crates/tensornet-node/src/lib.rs`, `crates/tensornet-node/src/ring.rs`, `crates/tensornet-gateway/src/lib.rs` (only `NodeError::Audit` match arm so workspace compiles/tests)
- Create: `crates/tensornet-node/src/audit_tests.rs` (gated module `#[cfg(test)] mod audit_tests;` in lib.rs)

**Interfaces:**
- Consumes: Task 1 trust seed/beacon/selects; Task 2 audit types/verifier; existing Coordinator/ring/ledger/wire.
- Produces: node re-exports of audit public types (`AuditRecord`, `AuditStage`, `AuditTrace`, `AuditReplayStatus`, `AuditError`, `AuditSeed`, `AuditSeedSource`, `DemoAuditSeedSource`, `LocalBeacon`, `DeterministicReplay`, `ReplayVerifier`, `ReplayReport`, `ReplayKind`, `RingTrace`, `RingTraceOp`, constants as needed); `ChatOutcome::{audit_replay, audit_record}`; `NodeError::Audit(AuditError)`; `Coordinator::{with_audit_seed_source, with_replay_verifier}`; internal `audit_completion`; `prepare_chat` all-model context validation + reserved canonical profile rejection; whole `finish_request` output length check + async audit gate; ring trace capture + `finish_ring` async audit gate; `chat_prepared_impl(prepared, force_audit)` internal with streaming false; ring force flag threading; gateway 502 mapping arm (metadata later Task 5).

- [x] **Step 1: Write failing node tests** in `audit_tests.rs` (spec §6 items 1–9, 12–22 excluding canary items 10–11):
  - Helpers: build networks/workers/coordinators with pre-funded ledger/stakes; `TamperedMockEngine` wrapper (same digest/models as `MockEngine`, altered output); `TamperedShardEngine` wrapper (same digest/models as `ReferenceShardEngine`; hidden-add mode and logits-zero mode); spy `AuditSeedSource`/`ReplayVerifier`; custom unsupported engine (`custom-big` layers 5000, max_tokens 5000 receipt completion 1 cost 5000); reserved altered profile manifests; fake over-cap mock receipt service; zero-token service; wrong-token draft; reference ring helpers.
  - Whole/status/seed tests: `whole_mock_audit_selected_replays_and_settles`; `whole_mock_audit_not_selected_has_no_record` (+ direct nonzero-rate unselected `audit_completion` spy: seed source once/validated, no closure, no verifier, `(false, NotSelected, None)`, normal request settles); `whole_mock_streaming_audit_selected_replays_and_settles`; `whole_reference_whole_placement_replays`; `whole_mock_tampered_engine_audit_rejects_slashes_and_does_not_settle` (+ no-stake variant); `unsupported_selected_completion_is_unavailable_and_settles` (+ out-of-bounds custom-big: Unavailable, record Some, settles cost 5000); `over_cap_mock_receipt_is_attributed_mismatch` (max_tokens 300 fake receipt -> Mismatch stage0, no settlement, slash bounded); `selected_zero_token_mock_completion_is_rejected_without_slash_or_ledger_error` (bps 10_000 ZeroTokenService -> Mismatch, balances unchanged, no ZeroAmount, no slash since cost 0); `reserved_id_altered_profiles_are_rejected_in_prepare_chat` (mock/ref layers/digest/weights/kv -> InvalidRequest exact message, no preauth/contact); `custom_seed_source_and_local_beacon_proofs_are_used` (seed [7;32] selection matches; LocalBeacon proof recorded+validates; failing source with bps 0 not called, with bps 10_000 Trust no settlement; invalid proof Trust before selection).
  - Ring tests: `ring_audit_selected_replays_and_settles` (no speculation + max_tokens 1 empty ops); `ring_speculation_rollback_audit_replays` (wrong drafts force rollback ops in record, verified/settles); `ring_streaming_audit_selected_verifies_and_settles`; `ring_stage0_hidden_tamper_attributed_mismatch_slashes_stage0`; `ring_final_logits_tamper_attributed_mismatch_with_rollback_divergence` (speculation k=2, trace rollback expectations differ, Mismatch last stage, slash last); `ring_tampered_trace_rollback_ops_rejected` (missing/extra/wrong rollback ops -> Mismatch/ReplayMismatch, no panic/settlement; no slash for ReplayMismatch); `ring_streaming_audit_failure_after_deltas_no_settlement_sessions_closed`; `concurrent_audit_failures_slash_remaining_stake_atomically` (two concurrent tampered mock chats stake 100 cost 60 -> both Audit Mismatch, total slash 100, exact journal sum, no Ledger error); constants drift guard `MAX_SPECULATION_TOKENS+1 == MAX_AUDIT_RING_BATCH_TOKENS` and rollback; all-model context validation (`0`/`MAX_CONTEXT_TOKENS+1` exact msg) and whole oversized output (`MAX_OUTPUT_BYTES+1` -> ReceiptMismatch before audit, no settlement).
  - Gateway unit compile/test arm can stay minimal in this task; full gateway tests in Task 5.
- [x] **Step 2: Run `cargo test -p tensornet-node --locked`** fail compilation/missing items.
- [x] **Step 3: Implement** per spec §3:
  - Node Cargo dep, lib re-exports, outcome fields, `NodeError::Audit`, coordinator fields/defaults/builders.
  - `prepare_chat`: all-model context_tokens validation + reserved canonical profile check.
  - `audit_completion`: bps0 skip; seed_for + seed.validate -> Trust; selects; skip unselected; build record; universal validate; verify match (Verified/Unavailable/force Unsupported); only Mismatch culprit slash under one ledger lock; return Audit error; no settlement on error.
  - Whole path: `ChatOutcome`/FinishContext effective context; async finish_for/finish_request with force flag; output length check; build record/clone fields; audit before settle; streaming await.
  - Ring path: capture `RingTraceOp::{Tokens,Rollback}` in `execute_ring_inner`; pass trace + force flag through `chat_ring_prepared`/`execute_ring_attempt`/`execute_ring_inner`/`finish_ring`; finish_ring async builds record with `prepared.infer_context_tokens`, trace; audit before `settle_work_batch`; outcome fields; Fatal on audit error.
  - Internal `chat_prepared_impl(prepared, force_audit)` for Task 4 canary; public chat/stream force false.
  - Gateway `ApiError::from`: map `NodeError::Audit(error)` -> 502 `verification_failed` inner error display (add unit mapping test there or in Task 5; compile arm now).
  - Update imports/tests only as needed (existing tests should pass; ring audit-selected existing tests now replay; no literal ChatOutcome constructors elsewhere).
- [x] **Step 4: Run `cargo test -p tensornet-node -p tensornet-gateway --locked`** pass; then workspace gates.
- [x] **Step 5: Gates + fresh subagent review** staged diff vs spec §3/§6; fix/re-review to no findings.
- [x] **Step 6: Commit** `feat(node): replay-audit completions before settlement with scoped slashing`.

---

### Task 4: Canary probe API (`tensornet-node`)

**Files:**
- Create: `crates/tensornet-node/src/canary.rs`
- Modify: `crates/tensornet-node/src/lib.rs` (`pub mod canary;` re-exports), `audit_tests.rs` (canary tests)

**Interfaces:**
- Produces: `CANARY_PROMPT`, `CANARY_MAX_TOKENS` (8), `CANARY_CONTEXT_TOKENS` (64), `CanaryReport { model: String, audit_id: Digest, outcome: ChatOutcome }`, `Coordinator::canary_probe(&self, model: &str) -> Result<CanaryReport, NodeError>`.
- Consumes `prepare_chat`, `chat_prepared_impl(prepared, true)`, `AuditReplayStatus::Verified`, `AuditRecord::audit_id`.

- [x] **Step 1: Write failing tests** (spec §6 items 10–11):
  - `canary_probe_forces_verified_replay_and_rejects_tampered_engine`: local mock swarm bps 0 -> canary Ok, outcome audit_replay Verified, audit_selected false, record Some + verifies, report.audit_id == record.audit_id, ledger settles 96 (8 tokens * 12 layers); normal chat bps 0 not replayed/no record; tampered mock canary -> Audit(Mismatch) no settlement/no slash (unless stake? test no stake; optionally stake variant), unsupported custom engine canary -> Audit(Unsupported), no settlement/no slash, stake unchanged.
  - `canary_on_reference_ring_with_speculation_verifies`: two reference workers usable 64 each, coordinator audit 0 with speculation k=2 + wrong draft (forces rollback) -> canary Ok, outcome record trace Ring with Rollback op, audit_replay Verified, report.audit_id matches, settles 8 tokens cost 64 total; forced flag threads through ring path.
- [x] **Step 2: Run `cargo test -p tensornet-node --locked`** fail missing module/items.
- [x] **Step 3: Implement** per spec §4: constants, `CanaryReport`, `canary_probe` request/build/prepare/forced execution/status+record checks/audit_id; re-exports; docs on type/method. Ensure no streaming used and errors map correctly.
- [x] **Step 4: Run `cargo test -p tensornet-node --locked`** pass.
- [x] **Step 4b: Gates + fresh subagent review** staged diff vs spec §4/§6; fix/re-review; **Commit** `feat(node): add deterministic canary probe API`.

---

### Task 5: Gateway metadata + audit tests, CLI status (`tensornet-gateway`, `tensornet-cli`)

**Files:**
- Modify: `crates/tensornet-gateway/src/lib.rs` (metadata + tests), `crates/tensornet-cli/src/main.rs` (error help, JSON fields, status label helper + tests), `crates/tensornet-cli/tests/identity_key.rs`

**Interfaces:**
- Produces: `x_tensornet.audit_replay` string always (`not_selected`/`verified`/`unavailable`); CLI demo JSON `audit_replay`, `audit_id` (null or 64-hex); pure helper `audit_status_label(AuditReplayStatus, bool) -> &'static str`; CLI help for `NodeError::Audit`.
- Consumes: `ChatOutcome.audit_replay`, `audit_record`, `NodeError::Audit` mapping (already added Task 3).

- [x] **Step 1: Write failing gateway/CLI tests** per spec §5/§6:
  - Gateway: update/add metadata assertions: non-stream bps 0 `audit_replay == "not_selected"`; bps 10_000 mock `verified`; reference ring `not_selected`; streaming selected mock finish chunk `verified`; unsupported selected custom engine returns 200 with `audit_replay == "unavailable"` and ledger settles; tampered mock engine selected returns 502 `verification_failed` with audit message and no settlement; streaming tampered mock after delta emits SSE error event without finish/`[DONE]`, no settlement; existing `NodeError` mapping test add Audit arm expectation 502/`verification_failed` (or keep Task 3 arm test here).
  - CLI: unit tests for `audit_status_label` all statuses/selected combinations; identity-key integration test updates asserting `audit_replay` present valid status, `audit_selected` bool, `audit_id` null iff no record else 64 lowercase hex; no exact lottery assertions.
- [x] **Step 2: Run tests** expecting failures for missing fields/helper/mapping.
- [x] **Step 3: Implement** per spec §5: gateway metadata add `audit_replay`; router tests custom engines construct workers/network as existing patterns; CLI `from_node` Audit help arm, demo JSON fields, helper used by receipt_line; update identity test imports/assertions.
- [x] **Step 4: Run `cargo test -p tensornet-gateway -p tensornet-cli --locked`** pass.
- [x] **Step 4b: Gates + fresh subagent review** staged diff vs spec §5/§6; fix/re-review; **Commit** `feat(gateway,cli): expose audit replay status`.

---

### Task 6: Documentation, env tests, CLI demo/evidence, delivered records

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`, spec, this plan.

- [x] **Step 1: Docs** per spec §6: document audit seed/beacon (local demo only; self-attested, no freshness/round monotonicity/anchor; public beacon deferred), audit record fields/bounds/universal validation vs replay bounds, canonical reserved profile pinning, deterministic replay gate/trace/slashing rules (only attributed Mismatch, min(stage cost, stake), single lock, no settlement, `Unsupported`/`Unavailable` settles, non-Mismatch errors no slash), canary API, gateway `verified` vs `audit_replay` semantics, CLI fields, compatibility additions, threat-model rows + residuals (llama tolerance, external adjudication, persistence, public beacon, no audit wire RPC, bounded decoding), roadmap M6-A delivered items + deferred record. Update architecture crate/dependency table (`tensornet-audit`, trust beacon). Mark spec/plan delivered with commits/evidence after verification.
- [x] **Step 2: Full gates + env tests**:
  - `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace --locked`; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.
  - Env: `TENSORNET_TEST_GGUF="$HOME/.cache/tensornet/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" TENSORNET_TEST_LLAMA_SERVER=/opt/homebrew/bin/llama-server CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 cargo test -p tensornet-llama --locked -- --ignored` (5/5) and same env `cargo test -p tensornet-iroh --test real_llama --locked -- --ignored` (2/2).
  - Local CLI demo evidence: `tensornet demo --json --max-tokens 4` (or cargo run) twice showing `audit_replay`/`audit_id` shape; if audit selected verify replay; run a real llama demo? env real tests suffice; optional `cargo run -p tensornet-cli -- demo --json --model "$TENSORNET_TEST_GGUF" ...` to show unavailable/selected behavior; record exact observed output. Check no leftover llama-server processes.
- [x] **Step 3: Fresh subagent review** of docs/evidence diff (claims honest, no overclaim, accurate counts) and fix.
- [x] **Step 4: Commit** `docs: document M6-A audit replay and record verification`.

---

### Task 7: Push, CI green, CI record

- [x] **Step 1:** Push `main` to `origin` (`git push origin main`). Monitor `gh run list --branch main --limit 3 --json databaseId,headSha,status,conclusion,displayTitle`; watch latest run with `gh run watch <id> --exit-status --interval 10`; if failure fix/tests/re-review/new commit and repeat.
- [x] **Step 2:** Update spec/plan/roadmap with final test counts, env evidence, CLI demo evidence, feature commit list, CI run id/duration/status and push follow-up commit `docs: record M6-A CI verification`; ensure its CI run is green (or record if docs-only same result after verifying).
- [x] **Step 3:** Final `git status` clean, HEAD/remote pushed, summarize delivered + residuals honestly.

---

## Self-review notes

- No new external crates; new workspace crate dependency graph acyclic; trust deps additions existing lock packages; lock committed.
- Nodes' existing `AuditSelector::new(0)` paths unaffected; nonzero audit old tests (mock/ring/gateway/CLI) use canonical engines and replay-verify; real llama tests use audit 0; real llama selections at nonzero are `Unavailable` and settle.
- Zero-token selected mock now rejected (Mismatch, cost 0 no slash, no ZeroAmount) — documented; zero-token tests at bps 0 unchanged.
- Single-stage ring cannot be produced by coordinator placement; verifier tested via synthetic record in audit crate.
- All spec error strings/reasons pinned; implementation/tests must match displayed text where tests assert; check clippy too_many_arguments on async finish paths (`#[allow]` as existing pattern) and doc link warnings (`RUSTDOCFLAGS="-D warnings"`).

## Delivered record

- Feature commits: `c806a95`, `29b4ee0`, `5bd969d`, `71dd455`, `bd4a9e2`; every task reviewed
  by a fresh subagent before commit and re-reviewed to No findings after fixes.
- Gates: fmt, clippy `-D warnings`, `cargo test --workspace --locked` **575 passed + 7 ignored**,
  rustdoc `-D warnings` clean. Env real tests: llama 5/5, iroh `real_llama` 2/2. CLI/P2P
  evidence: public two-process real-llama A + mock B smoke returned `"The capital of France is
  Paris."` (8 tokens, prompt 35, cost 240, `audit_replay: not_selected`, exits 0, no leftover
  llama-server); demo mock 60 runs 54 not_selected + 6 verified; selected real llama demo
  unavailable with audit_id present. Docs commit `90ec234` pushed to `origin/main`; CI run
  `51948935664` success in 1m56s; follow-up CI record commit pushed and monitored green.
