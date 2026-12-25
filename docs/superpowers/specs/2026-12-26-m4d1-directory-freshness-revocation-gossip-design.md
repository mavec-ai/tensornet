# M4-D-1: Directory freshness, revocation, and bounded gossip

Status: implemented and delivered (M4-D-1)
Date: 2026-12-26
Milestone: M4-D-1 (first increment of M4-D)
Follows: M4-C streaming (delivered, commits through `9528bba`)

## Intent and why

M4-B/M4-C directory discovery is bootstrap-only: a client queries the peers it was configured
with, each server returns only its own freshly signed manifest, revocations do not exist, and
anti-rollback state lives only inside one query's merge. A malicious or stale bootstrap can
keep serving an older still-valid manifest, a compromised/retired key remains usable until its
manifest TTL expires, and records cannot spread beyond direct bootstrap peers.

M4-D-1 closes the highest-value directory gaps before private meshes (M4-D-2):

- **Freshness / anti-rollback**: keep per-node freshness state across directory queries; accept
  newer signed manifests, reject older ones, resolve same-issue equivocation deterministically,
  and bound state/expiry.
- **Self-signed revocation**: let a node key permanently revoke itself (retire / supersede /
  compromised) and propagate that signed statement; coordinators, loopback and iroh transports,
  and servers fail closed for revoked identities.
- **Bounded gossip**: directory protocol v2 exchanges a bounded snapshot of verified manifests
  and revocations with each peer in one request/response, so records spread transitively
  through peers' caches; old v1 peers keep interoperating through a v1 fallback.
- **Operator workflow**: `tensornet revoke` emits a copyable signed revocation token;
  `tensornet serve --p2p --revocation <token>` seeds and propagates it.

Invitations/private meshes, mesh-authority revocation, persistence, and abuse economics remain
M4-D-2/M6 (non-goals below).

## Goals

- `tensornet-net` gains signed revocation types under a dedicated domain and a reusable
  transport-independent `DirectoryCache` / `DirectoryView`.
  - `Revocation { schema, node_id, issued_unix_ms, reason }` and `SignedRevocation` signed by
    `node_id` under `tensornet.revocation.v1`; `RevocationReason` enum
    `{ Retired, Compromised, Superseded }`; `issued_unix_ms <= now + 5 min` skew; permanent (no
    expiry); 64-byte Ed25519 signature over `domain || postcard(revocation)`.
  - `DirectoryCache` bounded to `MAX_DIRECTORY_MANIFESTS = 64` manifests and
    `MAX_DIRECTORY_REVOCATIONS = 64` revocations, verifying every record at `now`.
    - Manifest freshness: reject manifests older than the cached `issued_unix_ms` (`Stale`);
      identical record → `Unchanged`; newer → `Updated`; equal `issued_unix_ms` with different
      signature → deterministic tie-break keeping the lexicographically smaller signature
      (`Updated`/`Stale`, order-independent); new node → `Accepted`; full cache prunes expired
      manifests first, otherwise `CapacityReached`; manifests for revoked nodes are rejected
      (`Revoked`); observing/accepting a revocation removes the node's cached manifest.
    - Revocation canonicality: one record per revoked node; keep the lexicographically smallest
      `(issued_unix_ms, signature)` so merge is order-independent; invalid/future revocations are
      rejected by `verify_at`. If the revocation cache is full for a new subject →
      `CapacityReached`: existing revocations are preserved and the new revocation is not
      stored (a valid revocation for a cached manifest still removes that manifest locally).
      `merge_records` applies revocations before manifests and remembers valid-but-unstored
      revocations for that merge so a manifest later in the same view cannot re-add the node;
      `add_revocation` maps `CapacityReached` to `IrohError::Revocation` and startup rejects a
      full/invalid initial list. Long-term resurrection after the merge is an accepted bounded
      cache residual (documented in the threat model). A cache can pin one local node id
      (`pin_node(node_id)`; first pin wins; `IrohNode` pins its own id): that node's valid
      manifest and revocation are always retained outside the 64-remote caps so a full remote
      cache can never evict an expired own manifest before refresh or defeat a running node's
      own revocation; wire messages still carry at most 64 manifests/revocations via
      `pack_directory_view` with the pinned own record required.
    - `manifest/revocation` state is in-memory per process; expired manifests are not returned by
      `manifests_at(now)` / `directory_view_at(now)`. Deterministic ordering everywhere:
      `manifests_at` and `revocations` return entries sorted by `NodeId` ascending (the
      `BTreeMap` order); `merge_records`/wire views preserve that order from callers; packing
      places required own records first and then remaining entries in input order.
  - `DirectoryView { manifests, revocations }` with `verified_manifests_at(now)` that verifies
    revocations and manifests at `now` and drops manifests whose node is validly revoked.
  - `Directory` trait keeps `manifests()` and adds default `directory_view()` (manifests +
    empty revocations); `LocalNetwork` overrides it, gains `revoke(SignedRevocation)` /
    `revocations()`, excludes revoked nodes from directory views, and rejects direct
    `infer`/`infer_stream` to revoked nodes with `NetError::Handler("node identity is revoked")`.
  - `NetError::InvalidRevocation(RevocationError)` for invalid revocation input.
- `tensornet-iroh` directory protocol v2 (`ALPN tensornet.directory.v2`, version 2 frames, same
  4-byte length prefix / 256 KiB frame cap):
  - `DirectoryMessageV2::{ SyncRequest(DirectoryView), SyncResponse(DirectoryView), Error(RemoteError) }`.
    Validation caps both vectors at 64, validates every manifest/revocation structure and
    64-byte signature length, and reuses sanitized `RemoteError`.
  - `DirectoryCache`-backed server state: `IrohNode::start_with_revocations(secret_key, config,
    service, manifests, revocations)` (existing `start` delegates with empty revocations);
    startup rejects invalid/future revocations, >64 revocations, or revocation of the node's own
    identity. v2 handler accepts one `SyncRequest`, merges offered revocations then manifests
    (ignoring invalid/stale/revoked/capacity records), refreshes own manifests from
    `ManifestSource`, and responds with a frame-size-bounded snapshot packed by a shared
    `pack_directory_view` (required own manifest or own revocation first; revocations before
    other manifests; skips records that would exceed 256 KiB) containing its own valid manifest
    or own valid revocation.
  - v1 handler preserved for old clients: serves cached non-revoked manifests (own manifest
    required; frame-bounded), refreshes from `ManifestSource`; returns sanitized errors if own
    identity is revoked or the source fails.
  - A node cannot start with its own revocation in the initial list (fail closed at startup).
    A running node observes its own revocation at runtime from gossip offers (a client or peer
    relaying the owner-signed token): inference handlers then reject requests with terminal
    `HandlerFailed("node identity is revoked")`; v2 directory serves its own revocation (no own
    manifest); v1 directory returns an error.
  - Client keeps a bounded `DirectoryCache` across queries: v2 sync offers its packed cached
    view (revocations first), applies response revocations then manifests via the cache, and
    requires the responder to include its own valid manifest or own valid revocation (else
    protocol error). If v2 connect fails (old peer ALPN rejection), the client falls back to
    directory v1 `ManifestRequest`; v1 responses require the bootstrap's own valid manifest,
    ignore invalid extras, are merged into the same cache (revocations for the bootstrap make
    it fail), and merge results by the cache's freshness rules. Straggler grace / overall
    directory timeout / `add_peer` behavior stays unchanged. `Directory::manifests` returns the
    cache's valid, non-revoked manifests; `Directory::directory_view` returns manifests +
    revocations. `IrohClient::add_revocation(SignedRevocation)` verifies and seeds the cache;
    `infer`/`infer_stream` refuse known-revoked targets with `Transport("node identity is
    revoked")`.
  - Copyable revocation token: `tensornet-revoke-v1:` + lowercase hex of
    `postcard(SignedRevocation)`, max 4 KiB, structural validation on decode
    (`encode_revocation_token` / `decode_revocation_token` in `tensornet-iroh::ticket`,
    re-exported); time/signature verification happens at use sites.
  - `IrohError::Revocation(String)` for invalid revocation config/token/source errors.
- `tensornet-node`:
  - Coordinator `models()` and `prepare_chat()` call `Directory::directory_view()` and use
    `DirectoryView::verified_manifests_at(now)` before existing unique-model/conflict/placement
    logic; revoked nodes are never candidates, so `ModelNotHosted` results when all hosts are
    revoked. The old coordinator helper was removed; existing tests were migrated to
    `DirectoryView::verified_manifests_at(now)`.
- `tensornet-cli`:
  - New `tensornet revoke --identity-key <path> [--reason retired|compromised|superseded]`:
    loads an existing `NodeKey` (does not create), signs a self-revocation at current time,
    prints the `tensornet-revoke-v1:...` token plus node id/reason.
  - `serve --p2p` gains repeatable `--revocation <token>` (requires `--p2p`): tokens are
    decoded, signature/time-verified, canonicalized/deduplicated per node id (smallest
    `(issued_unix_ms, signature)`) and capped at 64 distinct records before binding;
    self-identity tokens are rejected with dedicated `--identity-key` help before binding or
    starting an engine; records are passed to `IrohNode::start_with_revocations` and seeded on
    `IrohClient::add_revocation` inside the setup tail so errors close the client; revocation
    count (distinct records) is shown in the banner. No effect without `--p2p`.
- Tests (unit + localhost QUIC + CLI):
  - revocation signing/verification/tamper/future/schema/codec; token encode/decode/hostile.
  - directory cache freshness (newer/older/stale), equal-issue deterministic tie-break both
    orders, expiry pruning/capacity, revocation removal/permanence/canonical merge, view
    verification filters invalid/revoked.
  - directory v2 codec roundtrip/hostile frames/version/caps/revocation signature lengths;
    shared packing under frame cap.
  - iroh: v2 sync + revocations; transitive gossip (client 1 populates A's cache with B, new
    client bootstrapping only A discovers B); revocation propagation/self-revocation (running
    node stops serving its own manifest and rejects inference after valid self-revocation
    reaches cache, serving its own revocation in v2 while possibly relaying other cached
    non-revoked manifests and erroring v1); v1
    fallback with raw v1 servers and explicit new-server v1 compatibility; raw v2 hostile
    responses (missing own record, invalid revocation ignored, wrong kind, error frame);
    anti-rollback across queries (newer then older response keeps newer); coordinator excludes
    revoked node and direct transports refuse; overload/timeout/streaming behavior unchanged.
  - LocalNetwork revocation redaction + direct infer rejection; coordinator `models`/`chat`
    exclusion; CLI unit/integration tests (`revoke` token, `--revocation` requires `--p2p`,
    error help mapping) and multi-process CLI smoke with gossip/revocation.
- Docs: README, architecture, protocol (directory v2, revocation record/token, freshness,
  fallback, fail-closed), threat-model (new mitigations + honest residuals), roadmap (M4-D-1
  done, M4-D-2 next), design spec/plan delivered record.

## Non-goals

- Private meshes, invitations/capabilities, admission control, mesh-scoped directory filtering,
  and mesh-authority revocation (M4-D-2). Public M4-D-1 accepts only self-revocations signed
  by the revoked node key; a compromised key cannot be revoked by a third party yet (documented
  residual; private mesh roots will support authority revocation in M4-D-2).
- Persistence of directory/revocation caches across restarts (in-memory; M6 persistence).
- Full eclipse/Sybil resistance, global revocation gossip guarantees, or transport address
  gossip (gossiped manifests/revocations carry no dial address; offline direct peers still need
  peer tickets, while online mode resolves discovered endpoint ids via discovery).
- Revocation expiry/un-revocation (revocation is permanent within the cache).
- Connection pooling, per-IP/key rate limits, abort budgets, SSE `stream_options`, sharded
  ring, ledger persistence, OS sandbox, model artifacts.
- Changing `NodeManifest` schema 1 or inference wire v2 / gateway SSE contracts. Directory v1
  frames stay unchanged.

## Anti-goals (failure modes)

- Accepting an older manifest after a newer one was seen (rollback), or order-dependent merge
  of equal-issue conflicting manifests / multiple revocations.
- Serving or routing to a node whose valid self-revocation is known; refunding/settling a
  request from a revoked node; a revoked running node continuing to serve manifests or
  inference.
- Revoked records being resurrected by later gossip offers/manifests.
- Unbounded gossip loops, memory, or frame sizes: no recursive peer fan-out inside one
  request, bounded caches/messages/frame, no unbounded allocation before length checks.
- Breaking old v1 directory peers or weakening v1 bootstrap own-manifest verification;
  silently downgrading a v2 peer or accepting a response without the responder's own manifest
  or revocation.
- Invalid/forged revocation reverting a manifest, failing open on invalid records, or crashing
  on hostile frames.

## Constraints

- Rust 1.96.1, edition 2024, `#![forbid(unsafe_code)]`, no new external crates (CLI adds the
  existing workspace `tensornet-net` path dependency; no Cargo registry additions).
- Directory frame cap remains 256 KiB (`MAX_DIRECTORY_FRAME_BYTES`), manifest/revocation caps
  64 per v2 message/cache, zero-copy? not required; `postcard` only.
- `NodeManifest` schema 1 and `MANIFEST_SIGNING_DOMAIN` unchanged. `issued_unix_ms` is the
  signed monotonic freshness sequence for manifests.
- Old v1 directory frames/messages/ALPN unchanged; endpoints advertise both
  `tensornet.directory.v1` and `tensornet.directory.v2` (plus inference ALPNs). New clients try
  v2 first and fall back to v1 on v2 connect failure; old clients continue using v1.
- All existing gates + env-gated real llama tests; subagent review before every commit.

## Research findings (current code)

- `NodeManifest` (schema 1) is signed postcard with `issued_unix_ms`/`expires_unix_ms`; adding
  fields would break v1 decoding/verification and old-peer interop, so M4-D-1 keeps schema 1
  and treats `issued_unix_ms` as the signed sequence.
- `IrohClient::manifests` currently queries all peers concurrently, requires each bootstrap's
  own valid manifest, drops invalid extras, merges by newest `issued_unix_ms` (first-wins tie)
  and has no cross-query cache; `IrohNode` directory handler serves only `ManifestSource`
  output (own manifest), validated per request; `Directory` trait has only `manifests()`.
- `Coordinator::prepare_chat/models` verify manifests at `now` and dedupe newest issue; no
  revocation concept; `LocalNetwork` stores only manifests+services.
- `IrohNode::start` binds endpoint, validates own manifest from source, seeds limiter/router;
  client fallback to v1 on ALPN rejection is not implemented yet because only one directory
  ALPN existed.
- Existing raw-v1 directory tests (hostile/straggler/blackhole/malicious) rely on v1 ALPN;
  fallback must preserve their timing/error behavior and error sanitization.
- Workspace has `hex`, `postcard` via `tensornet_core::codec`, `serde`; no new crate needed.

## Approaches considered

### 1. Manifest freshness / sequence

- **A. Reuse signed `issued_unix_ms` as monotonic sequence + per-client/server `DirectoryCache`
  with deterministic tie-break (chosen)**: no manifest schema/wire change, fully compatible
  with M4-C manifests and v1 peers; cache rejects older issues across queries and merges
  equal issues deterministically by signature bytes; expiry bounds staleness. Limits:
  in-memory floor, ms granularity, equal-time equivocation is not attributed as malice but
  resolved deterministically.
- **B. Manifest schema 2 adding an explicit `sequence`/`epoch` field**: stronger semantic
  sequence, but breaks postcard compatibility for v1 manifests/directory v1 and forces a new
  manifest codec/version everywhere (including receipts? no, model digests only) for little
  gain; rejected for M4-D-1.
- **C. Persisted anti-rollback floor per node on disk**: survives restarts, but adds file
  lifecycle/permissions/atomicity and CLI config scope; deferred to M6 persistence
  (documented residual).

### 2. Gossip transport

- **A. Bounded anti-entropy snapshot sync over a new directory v2 ALPN with v1 fallback
  (chosen)**: one request/response per peer; requester offers its bounded cached view; server
  merges and returns its bounded cached view; no recursion, no background fan-out, no new
  crates, deterministic/testable, frame-bounded by shared packing; transitive spread happens
  through caches across queries (and CLI's client offers its cache to its own node).
- **B. `iroh-gossip` topic pubsub/plumtree**: scalable epidemic dissemination, but adds a new
  dependency/protocol surface, rumour/peer-sampling semantics and unbounded delivery queues
  that are harder to bound/test deterministically; overkill for this milestone; considered
  and deferred.
- **C. Push-only signed record flooding**: simple but no anti-entropy/omission recovery and
  amplification/loop control must be reinvented; rejected.

### 3. Revocation authority model

- **A. Self-signed revocations under `tensornet.revocation.v1` (chosen for M4-D-1)**: only the
  node key can revoke itself; owner can retire/rotate/supersede keys still in possession;
  coordinators/transports/servers fail closed once learned; gossip spreads. Honest limit:
  cannot revoke a stolen key without cooperation; private-mesh authority revocation is
  M4-D-2 (mesh roots), global public revocation authority is out of scope/M6.
- **B. Global public revocation authority / CRL issuer**: requires a trusted root/PKI or
  on-chain consensus that does not exist; rejected.
- **C. Shorten manifest TTL until expiry instead of revocations**: reduces exposure but does
  not propagate immediately and cannot revoke a key that keeps signing; rejected as sole
  mechanism (TTL/expiry stays as backstop).

### 4. Where revocations are enforced

- **A. Defense in depth (chosen)**: `DirectoryView::verified_manifests_at` filters at the
  coordinator/preflight boundary; `LocalNetwork` and `IrohClient` reject revoked targets;
  `IrohNode` omits revoked manifests, accepts own-revocation-only directory responses, and
  rejects inference once its own identity is revoked.
- **B. Coordinator-only filtering**: smaller change, but direct transport callers and a
  revoked running node would still serve/work; rejected.

### 5. Protocol compatibility

- **A. New `tensornet.directory.v2` ALPN + v2 frames, keep v1 handler/client fallback
  (chosen)**: additive, old peers continue on v1; new clients get gossip/revocations from new
  peers and still query old peers.
- **B. Extend directory v1 messages/version in place**: breaks old decoders/handlers and mixed
  swarms; rejected.
- **C. Always use v2 and drop v1 support**: simpler but drops M4-B/C non-stream/directory
  interop; rejected.

## Design

### 1. `tensornet-net`

New `revocation` module:
- `REVOCATION_SCHEMA_V1 = 1`, `REVOCATION_SIGNING_DOMAIN = b"tensornet.revocation.v1"`,
  `MAX_REVOCATION_CLOCK_SKEW_MS = MAX_MANIFEST_CLOCK_SKEW_MS`.
- `RevocationReason { Retired, Compromised, Superseded }` (`Serialize`, `Deserialize`, `Copy`).
- `Revocation { schema: u16, node_id: NodeId, issued_unix_ms: u64, reason: RevocationReason }`
  with `validate()` (schema 1, `issued_unix_ms > 0`), `SignedRevocation { revocation,
  signature: Vec<u8> }` with `sign(identity: &Identity, revocation: Revocation)` (requires
  `revocation.node_id == identity.node_id()`, validates, signs
  `domain || postcard(revocation)`), `verify_at(now)` (validate, future-skew check
  `issued <= now + skew`, 64-byte signature, Ed25519 verify under `node_id`), and
  `RevocationError` (`NodeIdMismatch`, `Schema`, `InvalidIssued`, `NotYetValid`, signature
  errors, `Encode`, `Clock`). `LocalNetwork::revoke` maps clock failure to
  `InvalidRevocation(RevocationError::Clock)`. Codec/signature tests mirror manifest tests.

New `directory` module:
- `MAX_DIRECTORY_MANIFESTS = 64`, `MAX_DIRECTORY_REVOCATIONS = 64`.
- `DirectoryView { manifests: Vec<SignedNodeManifest>, revocations: Vec<SignedRevocation> }`
  (`Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize`) with
  `verified_manifests_at(now) -> Vec<NodeManifest>` (verify revocations at now → revoked set;
  verify manifests at now → keep those whose node is not revoked; order preserved).
- `ObserveOutcome { Accepted, Updated, Unchanged, Stale, Revoked, CapacityReached }`.
- `DirectoryCache` with the bounded maps/rules described in Goals, including
  `merge_records(view, now)` applying revocations before manifests and ignoring per-record
  errors/stale/capacity, `manifests_at(now)`, `revocations()`, `directory_view_at(now)`,
  `is_revoked(node)`, `len` accessors. No lock inside; callers wrap in a mutex if shared.
- `Directory` trait adds default `async fn directory_view(&self) -> Result<DirectoryView,
  NetError>` implemented as `{ manifests: self.manifests().await?, revocations: vec![] }`.
- `LocalNetwork` adds `revocations: RwLock<BTreeMap<NodeId, SignedRevocation>>`,
  `revoke(SignedRevocation) -> Result<(), NetError>` (verify_at now; invalid →
  `NetError::InvalidRevocation`; keep canonical/existing; remove nothing from nodes but
  directory views filter), `revocations() -> Vec<SignedRevocation>`, `Directory::manifests`
  filters revoked registered nodes, `Directory::directory_view` returns filtered manifests +
  stored revocations, and `infer`/`infer_stream` return
  `NetError::Handler("node identity is revoked")` for revoked targets.

### 2. `tensornet-iroh::directory`

- Refactor shared framing into internal helpers used by v1 (`DIRECTORY_VERSION = 1`) and v2
  (`DIRECTORY_V2_VERSION = 2`); keep all v1 public types/functions signatures unchanged.
- `MAX_REVOCATIONS_PER_SYNC = 64` (alias of net cap); `MAX_MANIFESTS_PER_RESPONSE = 64` stays.
- `DirectoryMessageV2 { SyncRequest(DirectoryView), SyncResponse(DirectoryView),
  Error(RemoteError) }`; `validate()` checks `view.manifests.len() <= 64`,
  `view.revocations.len() <= 64`, each manifest `manifest.validate()` + signature len 64, each
  revocation `revocation.validate()` + signature len 64, `Error::validate`.
- `encode_directory_v2_frame`, `decode_directory_v2_frame`, `read_directory_v2_frame`,
  `write_directory_v2_frame` (same length prefix/version header/256 KiB cap/trailing-byte and
  hostile-length behavior as v1; tests mirror v1 plus v2 payload/caps).
- `pub(crate) fn pack_directory_view<F>(view: DirectoryView, required: Option<NodeId>, mut
  fits: F) -> Result<DirectoryView, WireError>` where `fits` encodes the wrapped message:
  required node's manifest/revocation are inserted first and must fit (else return error);
  remaining revocations then remaining manifests are pushed one at a time, popped if `fits`
  fails; returns deterministic frame-fitting view. Used by server responses (required own id)
  and client offers (no required id).

### 3. `tensornet-iroh::server`

- `NodeState` gains `directory: std::sync::Mutex<DirectoryCache>` (short critical sections, no
  lock across await; poison recovered). Helper `own_identity_revoked()`.
- `IrohNode::start_with_revocations(secret_key, config, service, manifests, revocations)`:
  existing validation of initial source manifests (count/verify/own present), then build cache:
  verify/observe every initial revocation after `cache.pin_node(node_id)` (invalid/future →
  `IrohError::Revocation`; own node revoked → `IrohError::Revocation("cannot start a node
  whose own identity is revoked")`; >64 or `CapacityReached` → `IrohError::Revocation`;
  duplicate/unchanged tolerated),
  seed initial manifests into cache. Existing `start` delegates with `Vec::new()`. Router
  registers `DirectoryV2Handler` on `ALPN_DIRECTORY_V2` in addition to existing handlers.
- v2 handler (`handle_directory_v2`): accept stream/read one `DirectoryMessageV2` under
  `io_timeout`; only `SyncRequest(offers)` accepted (other → `Error(InvalidRequest, "expected
  a directory sync request")`); decode/IO failures close connection. Lock cache and
  `merge_records(offers, now)` (revocations first), release. Fetch/validate fresh source
  manifests under `io_timeout` (errors → `Error(Internal, "manifest source ...")`), observe
  them into cache (ignored if own revoked/stale). Snapshot `directory_view_at(now)`; require
  own manifest present when not revoked or own revocation present when revoked (else Internal);
  `pack_directory_view(view, Some(own_id), fits SyncResponse)`; pack failure → Internal error;
  write response under `io_timeout`, finish, `close_grace`.
- v1 handler: same request parsing/error behavior; on `ManifestRequest` fetch/validate source
  manifests, observe into cache; if own revoked (cache) → `Error(Internal, "node identity is
  revoked")`; else snapshot `directory_view_at(now)` (own manifest guaranteed) and pack
  manifests under v1 frame cap with required own id / `ManifestResponse`; source failure maps
  as before.
- Inference handlers (non-stream + stream): after reading a `Request`, if
  `own_identity_revoked()` respond terminal `Error(HandlerFailed, "node identity is revoked")`
  without calling the service (stream: no chunks, write terminal under existing helper);
  limiter permit acquisition for revoked check? Check before acquiring permit; permits unchanged.
- `IrohNode::start`/`shutdown` API unchanged; error variant `IrohError::Revocation(String)`.

### 4. `tensornet-iroh::client` and endpoint/tickets

- Endpoint ALPN list adds `ALPN_DIRECTORY_V2 = b"tensornet.directory.v2"` (keep v1, infer v2,
  infer stream v1).
- `IrohClient` adds `directory: std::sync::Mutex<DirectoryCache>`. `add_revocation(&self,
  SignedRevocation) -> Result<(), IrohError>` verifies/observes at now (invalid/future or
  `CapacityReached` → `IrohError::Revocation`; accepted/updated/unchanged/stale applied or
  tolerated). Lock helpers recover poison; never hold lock across await.
- `sync_v2_from(addr)` (under `manifest_timeout` for stream exchange): compute offers =
  cache `directory_view_at(now)` packed with `pack_directory_view(offers, None, fits
  SyncRequest)`; write `SyncRequest`, finish; read one `DirectoryMessageV2`:
  - `SyncResponse(view)`: require valid own manifest OR valid own revocation for bootstrap id
    at now (else Protocol error); lock cache; observe every revocation then every manifest
    (ignoring invalid/stale/revoked/capacity per record); return Ok.
  - `Error(remote)` → Remote; `SyncRequest`/None → Protocol.
  - connect on v2 failed → fallback `sync_v1_from(addr)`.
- `sync_v1_from(addr)`: existing v1 `ManifestRequest` flow under `manifest_timeout`, but merge
  into client cache: verify response own valid manifest requirement (bootstrap known revoked
  → Protocol error), observe all manifests via cache (invalid extras ignored); no revocations
  from v1.
- `Directory::directory_view`: query all peers concurrently as today (straggler grace after
  first success, directory_timeout bound, errors summarized when none succeed), each fetch
  merges into cache; on success return `cache.directory_view_at(now)`. `manifests` returns
  `.manifests` from `directory_view`. Existing tests' raw v1 servers exercise fallback.
- `NodeTransport::infer`/`infer_stream`: if cache `is_revoked(node)` return
  `NetError::Transport("node identity is revoked")` before dialing.
- `ticket` module adds revocation token constants/functions:
  `REVOCATION_TOKEN_PREFIX = "tensornet-revoke-v1:"`, `MAX_REVOCATION_TOKEN_BYTES = 4096`,
  `encode_revocation_token(&SignedRevocation) -> Result<String, IrohError>` (structural
  validate + codec + hex + length), `decode_revocation_token(&str) -> Result<SignedRevocation,
  IrohError>` (trim, prefix, length, hex, codec trailing-byte rejection, schema/reason/sig-len
  structural validation; no time/signature check). Re-exported from crate root.

### 5. `tensornet-node` and `tensornet-cli`

- Coordinator `models()` and `prepare_chat()`: `let view = self.directory.directory_view().await?;
  let verified = view.verified_manifests_at(now);` then existing logic (unique model, conflict,
  deterministic dedupe, placement/preauth). The old coordinator helper was removed; existing
  tests were migrated to `DirectoryView::verified_manifests_at(now)`; add node tests with
  StaticDirectory/LocalNetwork revocations.
- CLI: add `tensornet-net` workspace path dependency.
  - `Command::Revoke { identity_key: PathBuf, reason: RevokeReasonArg }` with
    `RevokeReasonArg { Retired, Compromised, Superseded }` (`ValueEnum`), mapping to
    `RevocationReason`; `run_revoke` calls `load_node_key` (existing key only; map error with
    actionable help), builds `Revocation { schema: 1, node_id, issued_unix_ms: unix_ms_now,
    reason }`, signs `SignedRevocation::sign`, encodes token, prints token + node + reason.
  - `ServeArgs`/`Command::Serve` add `revocations: Vec<String>` (`#[arg(long = "revocation",
    requires = "p2p")]`); `run_serve_p2p` decodes + verifies each token at now before binding
    (errors mapped via `CliError::from_iroh` with Revocation help), passes list to
    `IrohNode::start_with_revocations(..., revocations.clone())` and calls
    `client.add_revocation(revocation)` for each after bind; banner prints revocation count
    when non-zero.
  - `CliError::from_iroh`: add `IrohError::Revocation(_)` arm (“Check --revocation tokens from
    `tensornet revoke` and node identity keys.”).
  - CLI tests: reason parsing, clap requires p2p for `--revocation`, error mapping; integration
    test creates the key with `tensornet_identity::create_node_key` directly, runs `revoke`,
    decodes and verifies the signed token, confirms the key file is untouched, and checks
    self-revocation rejection plus missing-key non-creation; multi-process smoke with gossip
    and revocation.
- Docs updates and gates as in Goals; commit groups: (1) net revocation/cache/LocalNetwork +
  tests, (2) iroh directory v2/server/client/tickets + tests, (3) node coordinator +
  LocalNetwork revocation tests, (4) CLI revoke/`--revocation` + tests, (5) docs + spec/plan;
  subagent review before each commit.

## Security analysis (summary)

- Anti-rollback: signed `issued_unix_ms` monotonic per node in cache; older rejected across
  queries; equal-issue conflicts resolved deterministically by signature bytes; expired entries
  can be pruned for capacity only under the documented cache rules. Revocations remove cached
  manifests and block re-observation; revocation merge keeps a canonical record per node.
- Revocation authenticity: only the node key can sign a valid self-revocation; future-dated
  invalid; signature verification before state change; invalid records ignored in gossip, fail
  closed where they are the responder's required own record or startup config. Revoked nodes
  are excluded by coordinator and direct loopback/iroh transports; a running node observing
  own revocation drops its own manifest, serves its own revocation in v2 (v1 errors), and
  rejects inference, while still relaying other cached non-revoked manifests in v2 snapshots.
- Gossip bounds/loops: single request/response per peer per query, no recursive fan-out;
  caches/messages capped at 64 remote manifests + 64 remote revocations (plus first-wins
  pinned own-identity manifest and revocation slots on servers; wire messages still ≤64
  manifests/revocations), frames capped 256 KiB and packed before send, decode length/version
  validated before allocation/codec; invalid/stale records skipped per record; straggler
  grace/overall timeouts unchanged.
- Compatibility: v1 frames/ALPN unchanged; new client falls back to v1 only on v2 connect
  failure; old peers cannot inject revocations (treated as unknown) but new clients still
  enforce locally known revocations against v1 manifests; v1 client requiring bootstrap own
  manifest preserved; new server v1 handler serves bounded cached manifests.
- Residuals documented in threat model: in-memory anti-rollback/revocation state (restart
  forgets; TTL still bounds manifest staleness; mixed-TTL expired-manifest pruning at capacity
  drops that entry's floor); self-revocation only (stolen key needs mesh authority/keystore
  M4-D-2/M6); bounded remote revocation cache can be crowded by self-generated revocations
  (new revocations at capacity are rejected; valid-but-unstored revocations block same-merge
  manifest resurrection; a server's pinned own manifest/revocation cannot be crowded out);
  gossip carries no dial addresses and old v1 peers neither understand nor propagate
  revocations; no full eclipse/Sybil resistance.

## Open questions / left to the builder

- Internal module naming/visibility, exact error strings, helper placement, test helper layout,
  and frame-budget packing details may be refined provided public behavior, wire formats,
  limits, compatibility/fallback, fail-closed semantics, and invariants above are preserved.
