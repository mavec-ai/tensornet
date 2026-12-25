# Threat model (M2)

## Assets

1. Client credits (ledger balances and stake).
2. Integrity of generated output and its billing.
3. Prompt/output content (explicitly **not** protected in the public tier).
4. Node identities and receipts (accountability evidence).

## Mitigations implemented and tested in M2

| # | Threat | Mitigation | Where | Regression test |
|---|---|---|---|---|
| 1 | Worker returns different text than it signed | `output_digest` bound to response bytes; checked before settle | `tensornet-node` | `tampered_output_is_caught_and_not_settled` |
| 2 | Worker edits any receipt field or signature | Ed25519 signature over canonical postcard body; chain verifier rejects | `tensornet-crypto`, `tensornet-trust` | `tampered_body_is_rejected`, `tampered_signature_and_wrong_signer_are_rejected`, `tampered_chain_is_rejected` |
| 3 | Receipt reused for another request | `request_id` bound in receipt; coordinator checks response id | `tensornet-node` | `verifying` in `finish_request`, `structural_violations_are_rejected` |
| 4 | Receipt signed by a different node than the selected worker | `receipt.signer == selected node` check | `tensornet-node` | `receipt_signed_by_wrong_node_is_rejected` |
| 5 | Model/engine substitution | model digest and engine digest bound in receipt and compared to manifest | `tensornet-node` | `finish_request` + `receipt_signed_by_wrong_node_is_rejected` |
| 6 | Overbilling: worker claims more output tokens than `max_tokens` | pre-authorize `max_tokens * layers`; reject `completion_tokens > max_tokens`; cost = accepted tokens * layers | `tensornet-node`, `tensornet-ledger` | `overbilling_attempt_is_rejected_and_not_settled`, `insufficient_credits_is_rejected_before_generation` |
| 7 | Partial settlement on overflow | `settle_work` pre-computes both mutations before applying any | `tensornet-ledger` | `failed_settlement_is_atomic` |
| 8 | Self-dealing credits | `settle_work` rejects `payer == worker`; credits cannot be transferred arbitrarily | `tensornet-ledger` | `self_settlement_and_zero_amounts_are_rejected` |
| 9 | Slashing creates spendable credits | slashed amount is burned (`slashed` field) and excluded from `available` | `tensornet-ledger` | `locked_stake_is_not_spendable_and_can_be_slashed` |
| 10 | Broken receipt chain (chunk gap, layer gap, digest link) | `verify_chain` rules | `tensornet-trust` | `structural_violations_are_rejected`, `tampered_chain_is_rejected` |
| 11 | Conflicting model digests across nodes | coordinator rejects ambiguity | `tensornet-node` | `conflicting_model_digests_are_rejected` |
| 12 | Bootstrapping from a failing node | try next fitting candidate (max 3); failed attempts move no credits | `tensornet-node` | `failing_node_falls_back_to_next_candidate`, `oversized_max_tokens_yields_no_healthy_node` |
| 13 | Audit selection bias by the worker | selection hashes the full signed receipt under a seed; `0`/`10_000` bps boundaries tested | `tensornet-trust` | `audit_selector_bounds`, `audit_selector_is_deterministic_and_roughly_ten_percent` |
| 14 | Memory-unsafe parsing of peer data | `#![forbid(unsafe_code)]` workspace-wide; postcard decode with trailing-byte rejection; no pickle/executable payloads | all crates | build + `codec_rejects_trailing_and_truncated_bytes` |

## Explicitly out of scope in M2 (and target milestone)

| Risk | Why not covered in M2 | Target |
|---|---|---|
| Network attacker (MITM, spoofed node, replay at transport) | Loopback in-process only; no QUIC/TLS yet | M4 iroh/QUIC + peer identity binding |
| Sybil/free-tier farming | Ephemeral in-process identities; no global starter pool | M4/M6 device-bound identity, global pool, PoW/attestation |
| Collusion / bribery of auditors | No auditor service; no external randomness beacon | M6 beacon, auditor bonds, two-auditor rule |
| Prompt/activation privacy | Public tier only; mock engine; no TEE/crypto tiers | M6 tiers (TEE, Confidential+, Crypto-2PC) |
| Actual compute verification (replay, canaries, quantized tolerance) | Mock engine has no activations | M3–M5 |
| Worker DoS / resource exhaustion | In-process mock; no sockets | M3 sandbox + M4 transport limits |
| Persistence/crash consistency | In-memory ledger | M6 persistent ledger + WAL |
| Key storage / theft | Ephemeral keys generated per process | M4 OS keystore + revocation |
| Malicious GGUF/model artifacts | No real weights yet | M3 content-addressed manifests + scanners |

## Claims we do not make in M2

- "Decentralized", "private", "trustless", or "Byzantine-secure". M2 is a **local verification
  and settlement prototype** with a mock engine and loopback transport.
- Production-ready performance numbers. No real model has been served yet.
- Audit selection is unpredictable in M2: the demo seed is derived from the request id.
  The `AuditSelector` function is production-shaped; the seed source is not.
