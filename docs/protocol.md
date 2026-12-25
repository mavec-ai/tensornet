# Protocol (M2)

## Canonical encoding

All signed or transmitted structs use `serde` + `postcard` (`tensornet_core::codec`):

- struct fields are encoded in declaration order (no map ordering ambiguity);
- every signed structure carries an explicit schema version;
- `decode` rejects trailing bytes (`CoreError::TrailingBytes`) and truncated input;
- `RequestId` is validated at construction: 1..=128 ASCII bytes.

## Objects

### `ReceiptBody` (schema `1`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `RECEIPT_SCHEMA_V1 = 1` |
| `request_id` | `RequestId` | binds the receipt to one coordinator request |
| `chunk` | `u32` | 0-based position in the receipt chain |
| `layer_lo`, `layer_hi` | `u32` | half-open layer range covered by this stage |
| `model_digest` | `[u8; 32]` | BLAKE3 digest of the model manifest |
| `engine_digest` | `[u8; 32]` | BLAKE3 digest of the engine build/loader config |
| `input_digest` | `[u8; 32]` | BLAKE3 digest of the input (prompt text in M2) |
| `output_digest` | `[u8; 32]` | BLAKE3 digest of the output (generated text in M2) |
| `accepted_tokens` | `u32` | output tokens the worker claims were produced |
| `nonce` | `[u8; 16]` | fresh OS randomness per receipt |
| `issued_unix_ms` | `u64` | worker clock at signing |

### `SignedReceipt`

`ReceiptBody` + `signer: NodeId` + `signature: Vec<u8>` (64-byte Ed25519 signature; length is
validated on every verification).

Signature message: `b"tensornet.receipt.v1" || postcard(ReceiptBody)`. Ed25519 signatures are
deterministic, so re-signing the same body yields identical bytes.

## Receipt chain verification (`tensornet_trust::verify_chain`)

1. chain is non-empty;
2. every receipt: schema == 1, same `request_id`, `chunk == index`, `layer_lo < layer_hi`,
   valid signature over the canonical message;
3. consecutive receipts: `prev.layer_hi == next.layer_lo` and
   `prev.output_digest == next.input_digest` (chain of custody);
4. when `expected_layers = Some(n)`: first `layer_lo == 0`, last `layer_hi == n`.

M2 uses a one-receipt chain for the whole model (`chunk = 0`, `0..layers`). Multi-stage chains
are already verified and tested; sharded execution produces them in M5.

## Coordinator checks before settlement (`tensornet-node`)

After receiving `InferResponse` from the selected `node`:

1. `response.request_id` equals the request id created for this call;
2. `response.receipt.signer == node`;
3. `verify_chain(request_id, [receipt], Some(model.layers))`;
4. `body.model_digest == model.digest`;
5. `body.engine_digest == manifest.engine_digest`;
6. `body.input_digest == BLAKE3(prompt bytes)`;
7. `body.output_digest == BLAKE3(output bytes)`;
8. `body.accepted_tokens == response.completion_tokens <= request.max_tokens`;
9. cost = `completion_tokens * model.layers`; when cost > 0,
   `Ledger::settle_work(client, node, cost)` runs atomically (pre-computed overflow checks; on
   any error nothing mutates). A verified zero-token completion is valid and free;
10. audit selection runs on the signed receipt.

Any mismatch returns `NodeError::ReceiptMismatch` and no credits move.

## Cost model (M2)

`cost = completion_tokens * model.layers` credits, charged after verification. The coordinator
pre-authorizes `max_tokens * model.layers` against `available = earned + starter - spent -
stake_locked - slashed`. The mock model has 12 layers, so 24 output tokens cost 288 credits.

## Audit selection

`AuditSelector::new(rate_bps)` accepts `0..=10_000` basis points. Selection:

```
threshold = rate_bps * 2^64 / 10_000
value     = u64::from_be_bytes(BLAKE3("tensornet.audit.v1" || seed || postcard(SignedReceipt))[..8])
selected  = value < threshold
```

`rate_bps = 0` is never selected; `10_000` is always selected.

**M2 demo seed:** `audit_seed_for(request_id) = BLAKE3(domain || request_id)`. This lets the local
demo exercise the exact selection code without a beacon. **Production requirement:** the seed
must be a public randomness value whose round is committed before delivery and published after
the receipt-logging deadline, so the worker cannot predict or grind selection.

## Gateway HTTP contract

| Method | Path | Success | Errors |
|---|---|---|---|
| GET | `/health` | `200 {"status":"ok","service":"tensornet-gateway"}` | — |
| GET | `/v1/models` | `200` OpenAI list shape + `x_tensornet` metadata | `409 conflicting_model_digest`, `502 transport_error` |
| POST | `/v1/chat/completions` | `200` JSON `chat.completion` or `text/event-stream` chunks ending `data: [DONE]` | see below |

Error body: `{"error": {"message": "...", "type": "..."}}`.

| Status | `type` | Cause |
|---|---|---|
| 400 | `invalid_request_error` | malformed JSON, empty `messages`, empty role/content, `max_tokens` outside `1..=256` |
| 402 | `insufficient_credits` | pre-authorization exceeds available credits |
| 404 | `model_not_found` | no online node hosts the model |
| 409 | `conflicting_model_digest` | nodes advertise different digests for the same model id |
| 503 | `no_placement` | no node has enough usable memory for the model + KV |
| 502 | `no_healthy_node` / `transport_error` / `verification_failed` | worker failed or receipt failed verification |
| 500 | `ledger_error` / `internal_error` | internal failure |

Non-streaming response includes `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`)
and `x_tensornet` (`node`, `cost`, `verified`, `audit_selected`). Streaming response emits an
assistant role chunk, one chunk per word delta, a final `finish_reason: "stop"` chunk, then
`[DONE]`.

## Open protocol items (M3+)

- Activation-level digests + full-activation audit replay with calibrated tolerances.
- Multi-stage receipt chains from sharded rings; canary probes.
- Public randomness beacon for audits and ring assignment; VRF-based selection.
- Signed node manifests, hardware-bound identities, model/engine manifests and signatures.
- Ledger persistence/replication and global starter pool.
