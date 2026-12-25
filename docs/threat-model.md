# Threat model (M3)

## Assets

1. Client credits (ledger balances and stake).
2. Integrity of generated output and its billing.
3. Prompt/output content (explicitly **not** protected in the public tier).
4. Node identities and receipts (accountability evidence).
5. Host resources and local files around the inference worker.

## Mitigations implemented and tested in M3

| # | Threat | Mitigation | Where | Regression test |
|---|---|---|---|---|
| 1 | Worker returns different text than it signed | `output_digest` bound to response bytes; checked before settle | `tensornet-node` | `tampered_output_is_caught_and_not_settled` |
| 2 | Worker edits any receipt field or signature | Ed25519 signature over canonical postcard body; chain verifier rejects | `tensornet-crypto`, `tensornet-trust` | `tampered_body_is_rejected`, `tampered_signature_and_wrong_signer_are_rejected`, `tampered_chain_is_rejected` |
| 3 | Receipt reused for another request or different messages | `request_id` and `messages_digest` bound in receipt; coordinator checks response id and messages digest | `tensornet-crypto`, `tensornet-node` | `messages_digest_binds_role_content_and_order`, `verifying` in `finish_request` |
| 4 | Receipt signed by a different node than the selected worker | `receipt.signer == selected node` check | `tensornet-node` | `receipt_signed_by_wrong_node_is_rejected` |
| 5 | Model/engine substitution | model digest (BLAKE3 of the GGUF bytes) and engine digest (BLAKE3 of llama-server binary + ctx + threads) bound in receipt and compared to manifest | `tensornet-llama`, `tensornet-node` | `finish_request`, `parses_valid_metadata_and_computes_kv_size`, real greedy test |
| 6 | Overbilling: worker claims more output tokens than `max_tokens` | pre-authorize `max_tokens * layers`; reject `completion_tokens > max_tokens`; cost = accepted tokens * layers | `tensornet-node`, `tensornet-ledger` | `overbilling_attempt_is_rejected_and_not_settled`, `insufficient_credits_is_rejected_before_generation` |
| 7 | Partial settlement on overflow | `settle_work` pre-computes both mutations before applying any | `tensornet-ledger` | `failed_settlement_is_atomic` |
| 8 | Self-dealing credits | `settle_work` rejects `payer == worker`; credits cannot be transferred arbitrarily | `tensornet-ledger` | `self_settlement_and_zero_amounts_are_rejected` |
| 9 | Slashing creates spendable credits | slashed amount is burned (`slashed` field) and excluded from `available` | `tensornet-ledger` | `locked_stake_is_not_spendable_and_can_be_slashed` |
| 10 | Broken receipt chain (chunk gap, layer gap, digest link) | `verify_chain` rules | `tensornet-trust` | `structural_violations_are_rejected`, `tampered_chain_is_rejected` |
| 11 | Conflicting model digests across nodes | coordinator rejects ambiguity | `tensornet-node` | `conflicting_model_digests_are_rejected` |
| 12 | Bootstrapping from a failing node | try next fitting candidate (max 3); failed attempts move no credits | `tensornet-node` | `failing_node_falls_back_to_next_candidate`, `oversized_max_tokens_yields_no_healthy_node` |
| 13 | Audit selection bias by the worker | selection hashes the full signed receipt under a seed; `0`/`10_000` bps boundaries tested | `tensornet-trust` | `audit_selector_bounds`, `audit_selector_is_deterministic_and_roughly_ten_percent` |
| 14 | Memory-unsafe parsing of peer data | `#![forbid(unsafe_code)]` workspace-wide; postcard decode with trailing-byte rejection; no pickle/executable payloads | all crates | build + `codec_rejects_trailing_and_truncated_bytes` |
| 15 | Malicious/malformed GGUF metadata (huge counts/lengths, truncation, bad magic/version/UTF-8, invalid dims) | bounded parser: 512 GiB file cap, 1M tensors/metadata entries, 4 KiB keys, 64 KiB strings, 1e8 array elements, 1..=4096 layers, validated head/KV dimensions; every read and skip bounds-checked | `tensornet-llama::gguf` | `parses_valid_metadata_and_computes_kv_size`, `supports_per_layer_kv_head_arrays`, `rejects_malformed_and_hostile_files` |
| 16 | Model file swapped or modified after pinning | manifest pins BLAKE3 digest + size + derived metadata; `verify_file` re-scans; digest goes into every receipt | `tensornet-llama::manifest` | `verify_detects_changed_bytes_and_size`, `manifest_roundtrip_and_validation`, real rescan/verify test |
| 17 | Hostile names/ids (path traversal, shell metacharacters, non-UTF-8 slicing) | model id restricted to `[A-Za-z0-9._-]{1,64}`, file name must be a single base name without separators/control chars, architecture ASCII-restricted; UTF-8-safe `derive_model_id`; watchdog name validation + single-quoted shell argument; llama-server spawned with argv (no shell) | `tensornet-llama` | `derives_clean_ids_from_file_names`, `manifest_roundtrip_and_validation`, `watchdog_rejects_unsafe_expected_names` |
| 18 | Engine exposed on the network | `llama-server --host <unix-socket>` inside a directory created `0700`; `--no-webui`; `--parallel 1`; no TCP port bound (verified with `lsof` in local smoke test) | `tensornet-llama::engine` | runtime dir mode/Unix socket verified in smoke test; unit tests cover config/launch helpers |
| 19 | Environment/secret leakage to engine | `env_clear()`; only `HOME`/`TMPDIR` set to the private runtime dir; cwd is the runtime dir; stdin null; stdout/stderr to private log | `tensornet-llama::engine` | code review + smoke test |
| 20 | Orphaned llama-server after parent SIGKILL/crash | `/bin/sh` watchdog holds a pipe to the parent; on EOF it verifies `ps -p <pid> -o comm=` matches the expected binary name, `kill -9`s the child, and removes the runtime dir; normal `Drop` stops the watchdog while the pipe is open | `tensornet-llama::engine` | `watchdog_kills_target_when_pipe_closes`, `watchdog_does_not_kill_a_recycled_pid`; manual SIGKILL smoke test confirmed no leftover process or dir |
| 21 | Hung or failed engine blocks requests forever | startup health polling with 120 s timeout; 120 s request timeout; 800 ms health probe; one crash restart on transport timeout/error/5xx; startup failures reported with exit status + log tail | `tensornet-llama::engine` | `real_llama_restarts_after_backend_death`, `real_llama_reports_startup_failure_with_log_tail`, mock-socket tests |
| 22 | Malformed/hostile HTTP responses from child | bounded response (16 MiB) and headers (64 KiB), strict status/header parsing, Content-Length and chunked decoding with truncation checks, JSON shape + `u32` usage checks | `tensornet-llama::http`, `engine` | `parses_content_length_response`, `parses_chunked_response`, `rejects_malformed_responses`, `unix_socket_client_roundtrip`, `rejects_error_and_incomplete_completions` |
| 23 | Misconfiguration / socket path overflow (macOS `SUN_LEN` 104) | default runtime root falls back to `/tmp` when `TMPDIR` is too long; explicit overlong `runtime_root` rejected before I/O; config ranges validated | `tensornet-llama::engine` | `overlong_runtime_root_is_rejected`, `default_runtime_root_keeps_socket_paths_short`, `config_validation_and_builders` |
| 24 | Non-deterministic or irreproducible greedy output | `temperature: 0`, `top_k: 1`, `seed: 0`, `cache_prompt: false`; chat template via `/v1/chat/completions`; compared against `llama-completion` | `tensornet-llama::engine` | `real_llama_greedy_is_deterministic_and_matches_reference`, `real_llama_benchmark_reports_tokens_per_second` (outputs identical across runs) |
| 25 | Model offered without valid engine/model setup | startup scans/pins model and binary before serving; missing binary, malformed model, or failed launch reported with actionable errors; `NoModelsOffered` handled by node and gateway | `tensornet-llama`, `tensornet-node`, `tensornet-gateway` | `missing_binary_is_reported_before_spawning`, `overlong_runtime_root_is_rejected`, CLI error tests |

## Explicitly out of scope in M3 (and target milestone)

| Risk | Why not covered in M3 | Target |
|---|---|---|
| OS syscall sandbox / malicious llama.cpp or model exploit (memory corruption, filesystem reads) | `llama-server` runs as the same user; only process isolation, env scrub, private runtime dir, and Unix socket are in place; no seccomp/Landlock/sandbox-exec, namespaces, or cgroup/rlimit memory+CPU caps | M6 sandbox + resource limits |
| Same-user local attacker connecting to the engine socket or reading worker memory | Socket directory is `0700` (blocks other OS users); same-user processes are inside the trust boundary in M3 | M6 (dedicated service user/sandbox, TEE tiers) |
| TOCTOU between model scan/verify and llama-server load | Local file could change between our hash and the child's read; M3 does not copy/lock model files | M4 verified download layer + M6 sandbox/provenance |
| Deep model validation / malware / tensor-shape verification | Scanner only parses bounded GGUF metadata and hashes bytes; llama-server is the final loader; no signatures/provenance | M4/M6 signed model manifests, allowlists, scanning |
| Network attacker (MITM, spoofed node, replay at transport) | Loopback in-process only; no QUIC/TLS between nodes yet | M4 iroh/QUIC + peer identity binding |
| Sybil/free-tier farming | Ephemeral in-process identities; no global starter pool | M4/M6 device-bound identity, global pool, PoW/attestation |
| Collusion / bribery of auditors; prompt/output privacy | No auditor service or beacon; public tier; llama-server sees plaintext messages | M6 beacon, auditor bonds, two-auditor rule, TEE/crypto tiers |
| Actual compute verification (replay, canaries, quantized tolerance) | No activation digests or replay service; worker's llama-server `usage` token counts are trusted when signing | M5/M6 |
| Token accounting from llama.cpp | `accepted_tokens` = child's reported `completion_tokens`; coordinator only enforces `<= max_tokens` | M5/M6 audits |
| True token-by-token streaming verification | Gateway SSE splits the final verified text into words after completion | M4 streaming engine API |
| Worker DoS via public gateway | Local gateway only; `max_tokens` capped at 256 and request timeouts exist, but no rate limits/concurrency quotas | M4 transport limits + M6 abuse controls |
| Persistence/crash consistency, key storage/theft | In-memory ledger; ephemeral keys generated per process | M4 OS keystore + M6 persistent ledger |

## Claims we do not make in M3

- "Decentralized", "private", "trustless", "sandboxed", or "Byzantine-secure". M3 is a
  **single-node local verification and settlement prototype with a real llama.cpp engine**.
- OS-level isolation of the engine. M3 has process isolation and operational hardening only.
- Production-ready performance or hardening against malicious native code / malicious model
  files. Reported tok/s numbers are local smoke measurements, not a benchmark commitment.
- Audit selection is unpredictable in M3: the demo seed is derived from the request id. The
  `AuditSelector` function is production-shaped; the seed source is not.
