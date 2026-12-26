# M5-A Layer-Sharded Reference Ring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline execution with subagent review before every commit) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship M5-A: activation/F16/transcript contracts, a deterministic reference shard engine with per-layer KV and rollback, fit-first ring placement, speculative K+1 + rollback coordinator, atomic per-stage settlement and chain audit, worker shard sessions with signed multi-stage receipts, public iroh mux shard RPC with admission controls, and gateway ring metadata.

**Architecture:** Pure data and validation live in `tensornet-core` (activation tensor, F16, shared shard I/O types) and `tensornet-crypto` (transcript hasher); `tensornet-engine` provides the generic `ShardEngine`/`DraftProposer` traits and the exact reference engine; `tensornet-sched`, `tensornet-ledger`, and `tensornet-trust` gain ring placement, atomic batch settlement, and chain audit selection; `tensornet-net` defines the versioned shard wire protocol/loopback transport; `tensornet-node` implements stateful worker sessions + signed stage receipts and the fit-first coordinator ring loop; `tensornet-iroh` adds public `ALPN_SHARD_MUX` mux transport sharing inference admission; `tensornet-gateway` adds `ring` metadata. Whole-model/legacy paths stay unchanged.

**Tech Stack:** Rust workspace (edition/rust-version per workspace, `#![forbid(unsafe_code)]`), tokio, async-trait, serde + postcard, thiserror, BLAKE3, Ed25519, iroh/QUIC, axum, existing workspace crates only.

**Spec:** `docs/superpowers/specs/2026-12-26-m5-layer-sharded-ring-design.md` (revision after builder-check: No High/Medium findings). Read the spec with every task; this plan fixes file/task boundaries and exact names, the spec fixes protocols/math/edge cases.

## Global Constraints

- No new external crates; no `unsafe` (workspace `forbid(unsafe_code)`); no changes to existing manifests/wire v2/receipt schema/legacy ALPN behavior or existing whole-model/llama/CLI behavior/tests.
- M5-A ring coordinator is reference-model-only (`REFERENCE_MODEL_ID` + `reference_model()` digest); llama.cpp remains whole-model; native llama.cpp shard adapter, mesh sharding, generic tokenizer contract, cross-token overlap, KV migration, replay verification are explicit M5-B/M6 non-goals (honest docs).
- No fake/cheated results, no speedup/WAN claims; reference engine is explicitly a deterministic toy. Evidence is loopback/local tests only.
- Never touch `/Users/deni/Developer/dinoe`, xocr dirs/caches, or CoreSimulator devices; Apache-2.0; credits/stake wording only (no token/coin wording).
- Every commit requires: TDD tests passing, full gates clean (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --locked`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`), and a fresh subagent review of the staged diff before committing; resolve all High/Medium/Low findings or justify; re-review until reviewer reports no findings.
- Work inline in `/Users/deni/Developer/tensornet` on `main` (working tree clean at start, HEAD `0fa07c3`); preserve existing user work if any. Track steps by checking boxes in this file.
- Env-gated verification (final tasks): `TENSORNET_TEST_GGUF="$HOME/.cache/tensornet/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" TENSORNET_TEST_LLAMA_SERVER=/opt/homebrew/bin/llama-server CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=4 cargo test -p tensornet-llama --locked -- --ignored` and same env `cargo test -p tensornet-iroh --test real_llama --locked -- --ignored`; plus public two-process and private-mesh four-node CLI smokes as in M4-E-2.

## Review Focus

1. **Hostile activation/shard input** — oversized/zero-length frames, invalid shape/byte len, NaN/Inf bits, F16 overflow/midpoint rounding, trailing bytes must be rejected before large allocation and never enter engine/state; tests in Tasks 1, 2, 6.
2. **Concurrent/cancelled shard sessions** — duplicate Open, owner hijack, Forward/Close/Finalize races, dropped coordinator future, consumer closed before/mid-stream must not leak engine sessions or allow use-after-close; tests in Tasks 7, 9.
3. **Speculative boundaries/KV rollback** — max_tokens=1, remaining=1, k>remaining-1, mismatch at j=0/K-1, partial acceptance and all-accept bonus must emit the exact whole-model greedy output and roll back exact KV counts; tests in Tasks 2, 9.
4. **Retry/cleanup/tamper ambiguity** — partial-finalize hot spare, Close failure/timeout, failed node unpaid, no retry after streaming delta, wire-invalid vs wire-valid tampered receipts must not duplicate sessions or settle on fatal errors; tests in Tasks 8, 9, 10.
5. **Public transport abuse/mux isolation** — overloaded/rate-limited/timeout shard RPC, malformed/oversized stream resets only that stream (churn limit 8), mesh rejects `ALPN_SHARD_MUX`, pooled connection reused for sibling streams; tests in Task 10.

---

### Task 1: Core activation tensor, F16 codec, shared shard I/O types, transcript hasher

**Files:**
- Create: `crates/tensornet-core/src/activation.rs`, `crates/tensornet-core/src/shard.rs`, `crates/tensornet-crypto/src/transcript.rs`
- Modify: `crates/tensornet-core/src/lib.rs`, `crates/tensornet-core/src/error.rs`, `crates/tensornet-crypto/src/lib.rs`

**Interfaces:**
- Consumes: existing `CoreError`, `codec::{encode,decode}`, `ChatMessage`, `validate_messages`, `Digest`, `digest_domain`.
- Produces: `tensornet_core::{ActivationEncoding, ActivationTensor, MAX_ACTIVATION_ROWS, MAX_ACTIVATION_COLS, MAX_ACTIVATION_ELEMENTS, MAX_ACTIVATION_BYTES, F16_MAX_FINITE, MAX_SHARD_FORWARD_TOKENS, MAX_SHARD_ROLLBACK_TOKENS, ShardForwardInput, ShardForwardOutput}`; `CoreError::InvalidActivation(String)`; `tensornet_crypto::ShardTranscript` with `new/update_tensor/finalize`; `f32_to_f16_bits`, `f16_bits_to_f32` exported from `activation`.

- [ ] **Step 1: Write failing core/crypto tests** in the new modules (spec §1 exact invariants)
  - `activation::tests`: `shape_length_and_element_caps_enforced` (0 rows/cols, 4097, rows*cols > 1_048_576, wrong data len, f32/f16 elem sizes); `f16_pinned_bits_and_midpoints` (all spec vectors: 0/-0/1/-2/2^-14/2^-24/65504, rejected 65505 and 65504+eps, 2^-25→0, 3*2^-25→2, `0x3f801000→0x3c00`, `0x3f803000→0x3c02`, normal/subnormal error bounds, signed zero); `non_finite_rejected_everywhere` (`from_f32` NaN/±Inf; `from_bytes` F32 NaN/Inf bytes and F16 exponent-31 patterns; custom Deserialize rejects an invalid wire payload); `to_f32_round_trip_f32_exact_and_f16_widening`; `negative_zero_and_max_tensor_ok`.
  - `shard::tests`: `forward_input_validation` (Prompt invalid messages; Tokens 0/129 ids reject, 128 accept; Hidden invalid table rejected); `forward_output_validation` (both/neither hidden-logits reject, `prompt_tokens=Some(0)` reject, Some(1) accept).
  - `transcript::tests`: `empty_digest_golden_literal`, `deterministic_and_framed_as_domain_len_postcard` (recompute manually using `b"tensornet.shard.transcript.v1"`, `u64_be(len)`, `codec::encode`), `order_and_encoding_sensitive`, `finalize_does_not_consume`.
- [ ] **Step 2: Run tests and confirm compile failure** (`cargo test -p tensornet-core -p tensornet-crypto --locked` fails on missing types).
- [ ] **Step 3: Implement** per spec §1: private fields + validating custom Deserialize; safe F16 RNE conversion + decode; `CoreError::InvalidActivation`; proto validation helpers; `ShardTranscript` cloneable hasher; constants; lib re-exports. No new deps. Pin empty transcript/golden values by computing once from a tiny independent script/local calculation, then hardcode literals in tests (never compute expected from the implementation under test).
- [ ] **Step 4: Run `cargo test -p tensornet-core -p tensornet-crypto --locked`** — all pass, existing tests unchanged count + new tests.
- [ ] **Step 5: Gates + fresh subagent review of staged diff against spec §1**; fix and re-review to no findings.
- [ ] **Step 6: Commit** `feat(core): add activation tensors, F16 codec and shard transcript binding`

---

### Task 2: Reference shard engine, tokenizer, exact math, draft proposer, whole Engine

**Files:**
- Create: `crates/tensornet-engine/src/shard/mod.rs`, `crates/tensornet-engine/src/shard/reference.rs`
- Modify: `crates/tensornet-engine/src/lib.rs` (`pub mod shard;`, `EngineError::ContextTooLong { max, got }`)

**Interfaces:**
- Consumes: Task 1 core types/constants; `Engine`, `EngineError`, `DeltaSender`, `GenerateRequest`, `Generation`, `ModelProfile`.
- Produces: spec §2 exact items: `ShardEngine`, `ShardEngineError`, `ShardOpenConfig`, `ShardForwardRequest`, `ShardRollbackRequest`, `ShardCloseRequest`, `DraftProposer` (async), `ReferenceDraftProposer`, `ReferenceShardEngine::{new, session_count}` + `Engine` impl, reference constants + helper fns (`reference_model`, `reference_tokenize`, `reference_prompt_tokens`, `reference_token_valid`, `reference_word`, `reference_detokenize`, `reference_argmax`, `reference_greedy_tokens`, `reference_continue_tokens`).

- [ ] **Step 1: Write failing tests** in `shard/reference.rs` / `shard/mod.rs` per spec §2:
  - `manager_model_engine_digests_golden` (assert literal hex digest values computed once via an independent small script from the pinned domain/data formulas), `tokenizer_detokenizer_argmax` (whitespace across messages, token id formula, tie smallest index, invalid token, 16 vocab, golden tokens for "hello tensornet"), `golden_greedy_output` (literal tokens + detokenized text for "hello tensornet", max_tokens 4; computed once independently with the spec algorithm).
  - `whole_vs_all_splits_bit_exact` (splits 4+4, 3+5, 1+7, 2+3+3, 1×8 via sessions; compare final logits/hidden and greedy output bit-for-bit against whole generate for prompt/max_tokens 6); `kv_rollback_restores_exact_outputs` (forward tokens, rollback N, re-forward different tokens gives same logits as fresh session); `prompt_tokens_and_role_validation`; `sequence_cap_single_layer` (single-layer shard `[0,1)`, token batches: 4095+1 accepted, then +1 rejected `SequenceTooLong{max:4096}`; tokenizer 4097 prompt rejected; whole `InvalidMaxTokens`/`ContextTooLong` small-boundary cases via arithmetic); `session_lifecycle_cap_and_ttl` (dup open, close idempotent, cap 256 via open many tiny sessions / cfg test hook, force_expire test hook then session_count drops + reopen); `clone_shares_sessions`; `engine_generate_stream_matches_generate_and_errors_on_closed`; `draft_oracle_equals_greedy_continuation_and_rejects_invalid_or_cap_or_wrong_model`.
- [ ] **Step 2: Run `cargo test -p tensornet-engine --locked`** expecting failure on missing module/types.
- [ ] **Step 3: Implement** spec §2 exact math (no transcendentals, fixed f32 fold order, `ref_param` framing, temp KV commit, stage batch layer-then-row order, logits via head layer 8), session map `Arc<Mutex<BTreeMap<(RequestId,u32), Session>>>` with cap/TTL/atomic rollback, whole `Engine` scratch run and per-token streaming, async `DraftProposer`/oracle. Add `#[cfg(test)]` expiry hook.
- [ ] **Step 4: Run `cargo test -p tensornet-engine --locked`** — pass.
- [ ] **Step 5: Gates + fresh subagent review** of diff vs spec §2 (verify golden literals plausible/independent, math/order/caps). Fix/re-review to no findings.
- [ ] **Step 6: Commit** `feat(engine): add reference layer-shard engine with KV rollback and draft oracle`

---

### Task 3: Fit-first ring placement (`tensornet-sched`)

**Files:**
- Modify: `crates/tensornet-sched/src/lib.rs`

**Interfaces:**
- Consumes: `ModelProfile`, `DeviceProfile`, `NodeId`, existing whole-model functions unchanged.
- Produces: `RingStage`, `RingPlan`, `Placement::{Whole(NodeId), Ring(RingPlan)}`; `SchedError::{InsufficientShardedMemory { model, covered_layers, total_layers }, InvalidModel { model }, InvalidShard { model, shard_layers, total_layers }, MemoryOverflow { model }}`; `shard_required_memory_mb(model, context_tokens, shard_layers) -> Result<u64, SchedError>`; `plan_ring(model, context_tokens, candidates, excluded) -> Result<RingPlan, SchedError>`; `choose_placement_excluding(...)`; `choose_placement(...)`.

- [ ] **Step 1: Write failing tests** in sched module: `fit_first_prefers_whole_even_when_ring_possible`, `ring_allocates_heterogeneous_contiguous_cover_and_tie_breaks` (capacities force 3+3+2, NodeId tie, every stage fits), `exclusion_hot_spare_replans_whole_then_ring`, `insufficient_sharded_memory_fields`, `invalid_zero_layer_and_zero_overflow_and_overflow_fields`, `direct_plan_ring_one_stage_cover_allowed`, `duplicate_candidates_dedup_max_usable`, `existing_whole_tests_unchanged` (just run existing).
- [ ] **Step 2: Run `cargo test -p tensornet-sched --locked`** expecting compile fail.
- [ ] **Step 3: Implement** spec §3 u128 ceil formula, binary-search max_fit, sort `(usable desc, NodeId asc)`, greedy allocation, exclusion/dedup, error variants; existing functions untouched.
- [ ] **Step 4: Run `cargo test -p tensornet-sched --locked`** pass.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §3; fix/re-review.
- [ ] **Step 6: Commit** `feat(sched): add fit-first heterogeneous ring placement`

---

### Task 4: Atomic batch settlement (`tensornet-ledger`)

**Files:**
- Modify: `crates/tensornet-ledger/src/lib.rs`

**Interfaces:**
- Consumes: existing `Ledger`, `Account`, `JournalEntry`, `LedgerError`.
- Produces: `Ledger::settle_work_batch(&mut self, payer: NodeId, payments: &[(NodeId, u64)]) -> Result<(), LedgerError>`.

- [ ] **Step 1: Write failing tests**: `settle_work_batch_aggregates_duplicates_and_journals_exact` (one Spend(total) + Earns first-seen), `empty_batch_is_noop`, `zero_and_self_rejected_before_mutation`, `insufficient_credits_atomic`, `overflow_aggregate_total_and_earn_atomic` (worker near u64::MAX), `journal_and_accounts_unchanged_on_any_error`.
- [ ] **Step 2: Run `cargo test -p tensornet-ledger --locked`** fail missing method.
- [ ] **Step 3: Implement** spec §6 Ledger::settle_work_batch validation order/precompute/apply/journal exact.
- [ ] **Step 4: Run `cargo test -p tensornet-ledger --locked`** pass.
- [ ] **Step 5: Gates + fresh subagent review** vs spec; fix/re-review.
- [ ] **Step 6: Commit** `feat(ledger): add atomic multi-worker batch settlement`

---

### Task 5: Chain audit selection (`tensornet-trust`)

**Files:**
- Modify: `crates/tensornet-trust/src/lib.rs`

**Interfaces:**
- Produces: `AUDIT_CHAIN_DOMAIN`, `AuditSelector::is_selected_chain(&self, seed: &[u8;32], receipts: &[SignedReceipt]) -> Result<bool, TrustError>`; `is_selected` unchanged.

- [ ] **Step 1: Write failing tests**: `audit_chain_empty_is_error`, `audit_chain_zero_and_full_rates`, `audit_chain_manual_hash_matches` (recompute raw domain+seed+codec slice), `audit_chain_tamper_and_order_sensitive` (exists rate in 1..=9999 where tamper flips; order encoding differs), `single_receipt_domain_unchanged`.
- [ ] **Step 2: Run `cargo test -p tensornet-trust --locked`** fail missing method.
- [ ] **Step 3: Implement** spec §6 audit chain exact hash/threshold/shortcuts/empty error.
- [ ] **Step 4: Run tests pass.**
- [ ] **Step 5: Gates + fresh subagent review**; fix/re-review.
- [ ] **Step 6: Commit** `feat(trust): add multi-receipt chain audit selection`

---

### Task 6: Shard wire protocol, frame codec, traits and LocalNetwork (`tensornet-net`)

**Files:**
- Create: `crates/tensornet-net/src/shard.rs`
- Modify: `crates/tensornet-net/src/lib.rs`

**Interfaces:**
- Consumes: Task 1 core types/constants; existing `WireError`, `RemoteError`, `RemoteErrorCode`, `RequestId`, `SignedReceipt`, `RECEIPT_SCHEMA_V1`, `LocalNetwork`.
- Produces: `pub mod shard` with constants/messages (`ShardOpen`, `ShardForward`, `ShardRollback`, `ShardFinalize`, `ShardClose`, `ShardRequest`, `ShardResponse`, `ShardReply`) + `validate()` + `request_id()` + frame read/write helpers; `NodeService::{shard, shard_from}` defaults; `NodeTransport::shard` default; `LocalNetwork::shard` inherent + trait impl.

- [ ] **Step 1: Write failing tests** in `shard.rs` and `lib.rs` tests: `shard_frame_roundtrips_all_variants_and_max_sizes` (max F32 tensor, max output text, every request/response/reply), `hostile_lengths_versions_eof_trailing_rejected_before_allocation` (0 len, >5MiB, partial header, truncated body, bad version, trailing bytes, clean EOF None), `shard_message_validation_rejects_invalid_fields` (all bounds in spec §4 including receipt schema/range/tokens/error validate), `local_network_shard_roundtrip_and_error_mapping` (valid flow, default unsupported HandlerFailed "shard RPC is not supported", Handler→HandlerFailed vs Transport→Internal sanitized with request_id, revoked/unknown node, invalid response → NetError::Wire).
- [ ] **Step 2: Run `cargo test -p tensornet-net --locked`** fail missing module.
- [ ] **Step 3: Implement** spec §4 messages/validation/frame codec (initial byte read to distinguish clean EOF vs partial), `NodeService`/`NodeTransport` default methods, LocalNetwork::shard frame roundtrip + revocation + error mapping, re-export core constants/types.
- [ ] **Step 4: Run `cargo test -p tensornet-net --locked`** pass; existing tests untouched/compile.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §4; fix/re-review.
- [ ] **Step 6: Commit** `feat(net): add shard wire protocol, frame codec and loopback transport`

---

### Task 7: Worker shard sessions, ownership, quotas, signed stage receipts (`tensornet-node`)

**Files:**
- Create: `crates/tensornet-node/src/shard.rs`
- Modify: `crates/tensornet-node/src/lib.rs` (`Worker` fields/constructor, `NodeError::{Draft(String), ShardConfig(String)}`, `NodeService` impl delegates shard methods, module/re-exports)

**Interfaces:**
- Consumes: Task 2 `ShardEngine`/`ShardEngineError`/types; Task 6 shard protocol/traits; existing `Worker`, `messages_digest`, `sign_receipt`, `getrandom`, `unix_ms_now`, `MAX_OUTPUT_BYTES`, `MAX_REQUEST_TOKENS`.
- Produces: `Worker::with_shard_engine(...) -> Result<Self, NodeError>`; `MAX_SHARD_SESSIONS=128`, `MAX_SHARD_SESSIONS_PER_PEER=16`, `SHARD_SESSION_TTL=120s`; `Worker::handle_shard(caller: Option<NodeId>, request) -> Result<ShardResponse, NetError>`; test-only expiry hook.

- [ ] **Step 1: Write failing tests** in `shard.rs` (spec §5 list): `open_forward_rollback_finalize_signs_stage_receipt_and_closes_engine` (receipt fields/digests/transcripts match neighbor stages; session_count 0), `input_role_validation_leaves_session_active`, `owner_hijack_rejected_for_all_ops`, `duplicate_open_and_per_peer_global_quota`, `ttl_prune_closes_engine_session_and_reopens`, `finalize_terminal_contract` (final requires text, non-final rejects Some, repeat Finalize unknown, Close after Closed, failed finalize fail-closed), `close_idempotent_and_unconditional_engine_cleanup`, `engine_errors_fail_closed`, `concurrent_open_forward_close_serialized_no_after_close`, `orphan_engine_session_recovered_on_open`, `constructor_mismatch_digest_or_models_rejected`.
- [ ] **Step 2: Run `cargo test -p tensornet-node --locked shard::`** fail missing.
- [ ] **Step 3: Implement** spec §5 exact state machine: outer last_used + phase async mutex, map std mutex never held across awaits, prune try_lock double-check + same-Arc removal before close, Open reservation/caps/orphan close+retry once, owner checks before mutation, role validation, fail-closed engine/transcript/output errors, transcript updates only after success, finalize always terminal signs ReceiptBody and closes engine, Close absent unconditional engine close, constructor validation, `shard_from` passes Some(caller), `shard` passes None.
- [ ] **Step 4: Run node tests** pass (existing tests compile: Worker::new adds fields default None; new NodeError arms not exhaustively matched in node except gateway/CLI later).
- [ ] **Step 5: Gates + fresh subagent review** vs spec §5; fix/re-review.
- [ ] **Step 6: Commit** `feat(node): add worker shard sessions and signed stage receipts`

---

### Task 8: Coordinator ring core — fit-first placement, non-stream execution, chain verification, settlement, chain audit

**Files:**
- Create: `crates/tensornet-node/src/ring.rs`
- Modify: `crates/tensornet-node/src/lib.rs` (`ChatOutcome.stages` + `StageOutcome`, `PreparedPlacement`, `PreparedChat` infer context, `prepare_chat` reference branch/preflight/planning, `Coordinator::chat_prepared`/`chat_prepared_stream` dispatch, `infer_request` uses `infer_context_tokens`, whole `finish_request` fills one stage, module/const re-exports)

**Interfaces:**
- Consumes: Tasks 2–7; existing `Coordinator`, `PreparedChat`, `Directory`, `NodeTransport`, `Ledger::settle_work_batch`, `AuditSelector::is_selected_chain`, `reference_*` helpers.
- Produces: `StageOutcome { node, layer_lo, layer_hi, cost, receipt }`; `ChatOutcome.stages`; `PreparedPlacement::{Whole{ranking}, Ring{candidates, context_tokens}}`; `NodeError` existing verification/placement semantics; `RING_CALL_TIMEOUT=150s`, `RING_CLEANUP_TIMEOUT=2s` constants; ring execution helpers in `ring.rs` (reusable by Task 9).

- [ ] **Step 1: Write failing tests** (node tests; reuse LocalNetwork + ReferenceShardEngine workers with devices whose usable memory forces ring, e.g. 64 MiB usable):
  - `whole_outcome_fills_single_stage_unchanged` (existing whole mock behavior + stages[0] fields).
  - `non_reference_no_whole_fit_preserves_insufficient_memory`; `reference_preflight_context_and_sequence_bounds` (context 0/>MAX_CONTEXT, prompt+max 4096/4097, planning clamp); `ring_insufficient_memory_error_fields`.
  - `ring_two_workers_non_stream_matches_whole_and_settles_and_audits` (output == whole generate; stage ranges/order/cost sum; verify_chain; ledger payer spent & worker earned == tokens*layers; audit matches is_selected_chain rates 0/10000/mid; outcome final node/receipt).
  - `ring_three_workers_heterogeneous_split`; `tampered_wire_valid_receipts_fatal_no_settlement` (signer, non-plan valid range, digest, accepted_tokens, chain link); `tampered_wire_invalid_receipt_is_stage_error` (accepted_tokens 0/wrong schema → LocalNetwork Wire); `malformed_producer_attribution_excludes_producer` (custom service wrong shape/role/rows; no innocent downstream excluded); `transcript_link_break_is_trust_linkbroken` (custom service modifies hidden; no settlement).
- [ ] **Step 2: Run targeted tests** fail compile/missing.
- [ ] **Step 3: Implement** spec §6 placement/preflight/outcome + non-stream ring attempt (Open, prompt chain, loop k=0 input=[pending], finalize, strict verification, settle batch, audit chain, outcome, cleanup helper with timeout, drop guard armed). Add minimal ring loop structure supporting Task 9 extensions; chat_prepared_stream ring path may initially run ring with no deltas then finalize—must compile; Task 9 adds deltas/spec.
- [ ] **Step 4: Run node tests** pass; existing whole tests pass.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §6 (core portion); fix/re-review.
- [ ] **Step 6: Commit** `feat(node): execute fit-first reference ring with multi-stage receipts and settlement`

---

### Task 9: Coordinator speculation K+1, rollback, streaming, cancellation and hot-spare retry

**Files:**
- Modify: `crates/tensornet-node/src/ring.rs`, `crates/tensornet-node/src/lib.rs` (`Coordinator` fields `speculation_k`/`draft`, `with_speculation`, `MAX_SPECULATION_TOKENS=16`, stream dispatch)

**Interfaces:**
- Produces: `Coordinator::with_speculation(self, k: u32, draft: Arc<dyn DraftProposer>) -> Result<Self, NodeError>`; ring loop with `k_round=min(k, remaining-1)`, async draft validation → `NodeError::Draft`, rollback after mismatch, token0/first-delta emission, streaming deltas suffix sends, cancellation select on `deltas.closed()` for every shard/draft await, explicit cleanup on disconnect, RAII `Drop` Close via `Handle::try_current`, hot-spare loop max_attempts=3 excluding failed + close-failed nodes, partial-finalize retry, `NoHealthyNode` semantics.

- [ ] **Step 1: Write failing tests** (spec §6 test list) with counting wrapper services/transport:
  - `with_speculation_validates_k_and_oracle_all_accepts_k_plus_one` (forward/rollback counts, output == whole, 0 mismatches, max_tokens boundary 1 and 2/k16).
  - `always_wrong_draft_rolls_back_exact_and_matches_whole`; `mixed_draft_partial_acceptance_rollback_count`; `invalid_draft_length_token_and_error_are_fatal_draft`.
  - `streaming_emits_token0_including_max_tokens_one_and_settles_at_end` (first delta is first word, concat == output; counting wrapper confirms settlement after finalize); `consumer_closed_before_delta_cancels_pending_and_no_settlement`; `consumer_drop_mid_stream_no_settlement`; `future_abort_drop_spawns_close_cleanup` (pending service sees Close; engine session_count 0).
  - `non_stream_hot_spare_retries_after_open_prompt_midround_and_partial_finalize` (failed node unpaid; old sessions closed; spare ring output == whole; earlier finalized stage closes/reopens); `streaming_pre_token0_failure_retries_with_spare`; `streaming_midround_failure_no_retry_no_settlement`; `close_failure_excludes_node_and_close_timeout_bounded` (wrapper hangs Close; cleanup returns ~2s and node excluded); `all_nodes_fail_reports_attempts_and_no_settlement`; `concurrent_ring_requests_shared_workers_settle_correctly`.
- [ ] **Step 2: Run targeted tests** fail.
- [ ] **Step 3: Implement** spec §6 remaining: token0 delta helper before loop; speculative loop indexing/KV invariant; rollback calls in stage order; streaming delta suffix; custom error classification table; cleanup & drop guard; hot-spare loop with close exclusion; partial-finalize safety; `with_speculation`.
- [ ] **Step 4: Run node tests** pass including Task 8 tests.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §6; fix/re-review.
- [ ] **Step 6: Commit** `feat(node): add speculative K+1, streaming and hot-spare ring execution`

---

### Task 10: Public iroh shard mux transport + admission controls + integration tests (`tensornet-iroh`)

**Files:**
- Create: `crates/tensornet-iroh/tests/shard.rs`
- Modify: `crates/tensornet-iroh/src/lib.rs` (`ALPN_SHARD_MUX` + docs), `endpoint.rs` (`PUBLIC_ALPNS`), `server.rs` (`MuxProtocol::Shard`, `ShardHandler`, router accept, `handle_mux_shard`, guarded reply write), `client.rs` (`IrohClient::shard`, `NodeTransport::shard`), `tests/mesh.rs` (isolation rejected ALPN list includes `ALPN_SHARD_MUX`), any existing ALPN-count/public-list tests.

**Interfaces:**
- Consumes: Tasks 2,6,7,8,9; existing abuse `begin_inference`/`InferenceAccounting`/`SendResetGuard`/`write_mux_*` patterns; `ConnectionPool::acquire`/`open_mux_stream`/`ClientStreamGuard`.
- Produces: `ALPN_SHARD_MUX = b"tensornet.shard.v1.mux"` public-only; `NodeService::shard_from` caller = QUIC remote node id; shared inference admission/rate/abort/timeout/metrics; `IrohClient::shard` public-only pooled, mesh unavailable, no legacy fallback; `NodeTransport::shard for IrohClient`.

- [ ] **Step 1: Write failing tests** (`tests/shard.rs` offline loopback with generous inference rate/abort budget; spec §7 list):
  - `ring_two_and_three_nodes_non_stream_and_stream_over_quic` (ReferenceShardEngine workers forced ring, coordinator with oracle draft, output == whole, chain verifies, per-stage ledger, server `inference_started_total`/`responses_total`/`streams_accepted_total`, pool opened/reused stats, client pooled shard connection reused).
  - `shard_session_flow_on_one_pooled_connection_and_verify_receipt`.
  - `malformed_oversized_shard_stream_resets_only_stream_and_sibling_succeeds` (churn under 8; connection survives).
  - `unsupported_service_returns_handler_failed_remote` (default NodeService shard).
  - `admission_overload_returns_overloaded_and_keeps_session` (max_in_flight_requests=1 + gated service), `per_peer_quota_enforced_over_quic`; `hot_spare_failure_wrapper_over_quic`; `shard_timeout_resets_stream_and_connection_still_works` (tiny infer_timeout + gated service, message contains "shard request timed out after").
  - `mesh_client_shard_unavailable_and_mesh_server_rejects_alpn`; public ALPN count/isolation updated.
- [ ] **Step 2: Run `cargo test -p tensornet-iroh --test shard --locked`** fail compile/missing.
- [ ] **Step 3: Implement** spec §7: ALPN const/public list/router; `MuxProtocol::Shard`; server read under io_timeout via churn helper, service denial, `begin_inference`, cancellable `service.shard_from(remote_node, request)` under request_timeout with InferenceAccounting/SendResetGuard, reply validation/sanitization, guarded write helper with terminal outcomes, shared metrics; client public-only mesh check/revocation/request validate/peer addr/pool.acquire(ALPN_SHARD_MUX) no legacy fallback/open_mux_stream/infer_timeout/ClientStreamGuard/read reply/error mapping/timeout message; NodeTransport impl; mesh isolation test list. Docs comments updated.
- [ ] **Step 4: Run shard + existing iroh tests** (`cargo test -p tensornet-iroh --locked`) pass; existing multiplex/pool/mesh unchanged behavior.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §7; fix/re-review.
- [ ] **Step 6: Commit** `feat(iroh): add public multiplexed shard RPC with shared admission controls`

---

### Task 11: Gateway ring metadata and error mapping (`tensornet-gateway`)

**Files:**
- Modify: `crates/tensornet-gateway/src/lib.rs`

**Interfaces:**
- Consumes: `ChatOutcome.stages`/`StageOutcome`, new `NodeError::{Draft, ShardConfig}`, existing router/SSE helpers.
- Produces: `x_tensornet_metadata(outcome) -> Value` (existing fields plus `"ring"` array only when `stages.len() > 1`: `{node, layer_lo, layer_hi, cost, receipt_signer, accepted_tokens}`); gateway 500 internal_error mapping for Draft/ShardConfig.

- [ ] **Step 1: Write failing tests** in gateway tests: `ring_non_stream_metadata_lists_stages_and_total_cost` (2-node ReferenceShardEngine LocalNetwork ring coordinator through router; ring array exact order/fields, node last stage, total cost, verified true, ledger paid, existing completion fields); `ring_stream_finish_chunk_includes_ring_metadata_and_deltas` (SSE concat output, finish x_tensornet ring); `single_node_json_has_no_ring_key` (existing tests plus explicit assert); `new_node_errors_map_internal_error` (Draft/ShardConfig if constructible).
- [ ] **Step 2: Run gateway tests** fail missing ring/arms.
- [ ] **Step 3: Implement** helper JSON, wire into non-stream + `finish_chunk_json`, add two NodeError arms (500 internal_error), tests; existing tests unchanged.
- [ ] **Step 4: Run `cargo test -p tensornet-gateway --locked`** pass.
- [ ] **Step 5: Gates + fresh subagent review** vs spec §7; fix/re-review.
- [ ] **Step 6: Commit** `feat(gateway): report ring stages in verified response metadata`

---

### Task 12: Documentation, delivered records, env real tests and CLI smokes

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`, spec (`Status: delivered` + Delivered record + golden literals if helpful), this plan (Delivered record with per-task commit hashes, test counts, env/CLI evidence, local ring loopback evidence without speedup claims).

**Interfaces:** none code-facing; docs must match implemented behavior.

- [ ] **Step 1: Run full gates**: fmt, clippy `-D warnings`, `cargo test --workspace --locked` (record exact passed/ignored counts; existing 427+7 baseline plus new tests), rustdoc `-D warnings`.
- [ ] **Step 2: Run env-gated real tests**: llama 5/5 and iroh `real_llama` 2/2 commands from Global Constraints; record output.
- [ ] **Step 3: Run existing CLI smokes**: public two-process (`serve` + chat non-stream/SSE verified, `n=2` 400 message regression) and private-mesh four-node A/B/C/D smoke from M4-E-2; confirm clean exit/no leftover llama-server; record concise evidence. Plus local reference ring loopback evidence from `tensornet-iroh` shard tests / node ring tests (no WAN/speedup claims).
- [ ] **Step 4: Update docs**: README/roadmap M5-A delivered + M5-B residual (native llama.cpp adapter blocked by stock 1.1.0 API + forbid unsafe; mesh sharding, generic tokenizer contract, replay/audit, stateful migration, cross-token overlap); architecture (shard engine/sessions/ring coordinator/placement/hot spare); protocol (shard wire v1 frames/messages/session lifecycle/quotas/timeouts, public ALPN count 8 = 4 mux + 4 legacy, shared inference admission/metrics, gateway ring JSON, batch settlement, chain audit domain/demo seed note); threat-model (new public shard ALPN, owner binding, per-peer session quota, shared admission/rate/abort/timeout, bounded call-driven TTL residual, coordinator-supplied final output_text/audit replay residual, frame cap 5 MiB/pre-admission bounded exposure, mesh unchanged); spec/plan Delivered records with commit list, exact test counts, env/CLI/local ring evidence, honest residuals. Remove/update stale "seven public ALPNs/three mux/3 public mux connections" text and grep for consistency.
- [ ] **Step 5: Docs diff fresh subagent review** against actual code/tests; fix/re-review to no findings.
- [ ] **Step 6: Commit** `docs: document M5-A layer-sharded reference ring and record verification`

---

### Task 13: Push, CI green, final CI record

**Files:** modify spec/plan/roadmap or dedicated docs record with CI run IDs (follow M4-E-2 pattern `docs: record M5-A CI verification`).

- [ ] **Step 1:** Verify `git status` clean and local full gates still pass.
- [ ] **Step 2:** `git push origin main`; `gh run list --branch main --limit 3 --json databaseId,headSha,status,conclusion,displayTitle`; `gh run watch <id> --exit-status --interval 10`. If CI fails, diagnose/fix with tests+review+new commit and re-run until green.
- [ ] **Step 3:** Record CI run id/head sha/duration/conclusion in spec/plan Delivered records; fresh subagent review of that tiny docs commit; commit `docs: record M5-A CI verification`; push; monitor new run to green.
- [ ] **Step 4:** Confirm `git status --short` empty and final report honest (delivered M5-A scope, M5-B residuals, gates/env/smokes/local ring evidence, CI green).

---

## Self-review notes

- Spec coverage: activation/F16/transcript (T1), engine/math/draft (T2), placement (T3), ledger batch (T4), trust chain audit (T5), shard wire/LocalNetwork (T6), worker sessions/receipts (T7), coordinator placement/outcome/non-stream verification/settlement (T8), speculation/rollback/streaming/cancellation/hot-spare/cleanup (T9), iroh ALPN/server admission/client pool/QUIC tests (T10), gateway ring metadata (T11), docs/env/CLI evidence (T12), CI (T13). Non-goals documented T12.
- Type consistency: constants/types defined in T1 re-used by T2/T6; T2 trait shared by T7; T6 protocol shared by T7/T8/T10; T8 `PreparedPlacement`/`StageOutcome` used by T9/T11; `with_speculation`/`Draft` in T9/T11; cleanup timeout constants T8/T9.
- Review Focus tests mapped: hostile input T1/T2/T6; concurrency/cancel T7/T9; speculative boundaries/KV T2/T9; retry/cleanup/tamper T8/T9/T10; transport abuse/mux isolation T10.
- Plan right-sized to tasks that can be reviewed/committed independently; inline execution with fresh subagent review before each commit per user workflow.


## Delivered record (2026-12-26)

- Status: **all 13 tasks complete**. Tasks 1–11 implemented, tested, reviewed and committed;
  Task 12 docs/evidence committed (`9d92b00`); Task 13 pushed to `origin/main` and CI run
  `51894449425` completed **success** in 2m12s (follow-up commit records this run). All work was
  executed inline with TDD (RED→GREEN observed per task), full gates clean before each commit,
  and a fresh subagent review before each commit (all findings fixed and re-confirmed; see spec
  Delivered record for review/fix detail). The individual step checkboxes below are not ticked;
  this Delivered record and git history supersede them.
- Commit map: Task 1 `d14dedc`; Task 2 `274807d`; Task 3 `4bbbc97`; Task 4 `dc25d2d`; Task 5
  `f1640bf`; Task 6 `c1ba4fe`; Task 7 `01d7f7b`; Task 8 `4d74a2b`; Task 9 `27bed24`; Task 10
  `287e0c4`; Task 11 `fd7377d`; Task 12 `9d92b00`; Task 13 CI record commit `docs: record M5-A CI verification`.
- Rulings/deviations (ledgered):
  - Task 7 included the two gateway `NodeError` match arms (`ShardConfig`/`Draft` → 500) so the
    workspace compiled/tests stayed green before Task 11; ring metadata and gateway tests stayed in
    Task 11 (which later added ledger/error tests by review).
  - Task 8 landed contacted-only cleanup/hot-spare loop/basic streaming; Task 9 added speculative
    K+1, rollback, cancellation timeout on drafts, and RAII drop cleanup after review; Task 8
    review also tightened cleanup to contacted stages only and expanded tamper/branch tests.
  - Node `Cargo.toml` gained dev-only `tokio` `test-util` feature for the paused-clock pending-draft
    150 s timeout test; no new external crate and `Cargo.lock` unchanged.
  - Engine dev/implementation decisions: reference weights cached in a `OnceLock` for practical
    test/runtime speed while preserving exact per-op f32 fold order; session config fields not
    stored when unused (validated at open); reference model/engine digest and greedy goldens pinned
    as literals verified against an independent from-spec oracle.
  - Worker session lifecycle hardened after review: caller owner checked for Opening/Active/Closed
    entries before mutation; Closed map entries/tombstones retained until `engine.close_shard`
    completes; RAII `SessionMapGuard` covers Open/Close cancellation; forced-expiry cfg(test) hook
    replaces wall-clock subtraction.
  - Task 12 verification evidence and honest residuals recorded in README/architecture/protocol/
    threat-model/roadmap + spec Delivered record; Task 13 pushed `9d92b00` and recorded CI run
    `51894449425` success (2m12s) in spec/roadmap/plan.
