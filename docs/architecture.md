# Architecture (M2)

## Scope of M2

M2 proves the trust loop locally before any real network or model exists:

1. a worker generates text with a deterministic mock engine and signs a receipt;
2. the loopback network moves request/response through the canonical wire codec;
3. the coordinator picks the best-fit whole-model node, verifies the receipt against the
   exact request/response/model/engine, settles credits atomically, and runs the audit lottery;
4. the CLI and an OpenAI-compatible gateway expose this loop to humans and programs.

## Crate graph

```
tensornet-core          types, postcard codec, receipt body, validation (no I/O)
tensornet-crypto        Ed25519 identities, BLAKE3 digests, SignedReceipt
tensornet-trust         verify_chain, AuditSelector, audit_seed_for
tensornet-ledger        credits + stake + append-only journal (in-memory)
tensornet-sched         fit-first whole-model ranking
tensornet-engine        Engine trait + deterministic MockEngine
tensornet-net           Directory/NodeTransport/NodeService traits + LocalNetwork loopback
tensornet-node          Worker, Coordinator, LocalSwarm demo builder
tensornet-gateway       axum router: /health, /v1/models, /v1/chat/completions
tensornet-cli           `tensornet` binary: demo, serve
```

Rules:

- `tensornet-core` is pure data: it has no workspace dependencies and performs no I/O.
- Dependencies point downward in the list above (plus crypto/trust/ledger are leaves of node).
- `unsafe_code = "forbid"` workspace-wide; every crate also has `#![forbid(unsafe_code)]`.
- `postcard` is the only wire/signed encoding: deterministic field order, explicit schema
  version fields, trailing bytes rejected on decode.

## Request lifecycle

```
client ──► gateway: build prompt, estimate context tokens, validate max_tokens
              │
              ▼
Coordinator::chat
  1. read manifests from Directory
  2. find the model by id; reject conflicting digests
  3. filter candidate nodes that host the model (id + digest)
  4. pre-authorize credits: max_cost = max_tokens * model.layers
  5. choose_whole_model: best fit by smallest sufficient usable memory
  6. send InferRequest to the worker via NodeTransport (up to 3 fitting nodes)
       Worker: run Engine, build ReceiptBody, sign with Ed25519, return InferResponse
  7. finish_request (no further I/O):
       - response.request_id matches
       - receipt signer == selected node
       - verify_chain(receipt, Some(layers))
       - model/engine/input/output digests match
       - accepted_tokens == completion_tokens <= max_tokens
       - settle_work atomically (client available -> worker earned)
       - AuditSelector::is_selected(seed, receipt)
  8. return ChatOutcome
```

On transport/handler error the coordinator tries the next fitting node (max 3 attempts) and
reports `NoHealthyNode { attempts, last }` if all fail. A failed request never moves credits.

## Threading and state

- `Coordinator` is `Send + Sync`: immutable `Arc` dependencies plus `Mutex<Ledger>`.
- The ledger lock is never held across an `.await`; `finish_request` is synchronous and runs
  after the worker response has been fully received.
- `LocalNetwork` keeps `RwLock<BTreeMap<NodeId, RegisteredNode>>`; the read guard is dropped
  before awaiting the handler, so a slow handler never blocks registration or listing.
- `Worker::handle_infer` is stateless apart from its identity, engine, and device profile, so
  one worker can serve concurrent requests.

## Extension points (why this is reusable)

| Trait / type | M2 implementation | Next implementation |
|---|---|---|
| `Engine` (`tensornet-engine`) | `MockEngine` | sandboxed llama.cpp worker (M3) |
| `Directory`, `NodeTransport`, `NodeService` (`tensornet-net`) | `LocalNetwork` | iroh/QUIC transport (M4) |
| `Ledger` | in-memory map + journal | persistent ledger, global starter pool (M6) |
| `AuditSelector` seed | deterministic demo seed from request id | public randomness beacon revealed after commitment (M6) |
| Placement | whole-model fit-first | sharded ring planner (M5) |
| Tiers | `Public` only at the gateway | Verified / Confidential / Private (M6) |

## M2 simplifications (explicit, not hidden)

- No network sockets: loopback means same-process routing. Wire compatibility is still
  exercised because `LocalNetwork::infer` encodes and decodes both request and response.
- Identities are generated per process and never persisted; demo only.
- One shared in-memory ledger per `LocalSwarm`; in a real swarm the ledger is settled across
  nodes and persisted.
- The mock engine outputs at most 24 deterministic words and ignores sampling parameters.
- `AuditSelector` selects receipts; no auditor replay service exists yet.
- No sharding, no invitations, no TEE, no persistence across restarts.
