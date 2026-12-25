# M4-D-2: Signed invitations, private meshes, and mesh-authority revocation

Status: implemented and delivered (M4-D-2)
Date: 2026-12-26
Milestone: M4-D-2 (second increment of M4-D)
Follows: M4-D-1 directory freshness, revocation and bounded gossip (delivered, commits through `f1d0e41`)

## Intent and why

M4-D-1 made the public directory freshness-aware, bounded and gossip-capable, and added
owner-signed self-revocations. It deliberately left two capability gaps:

- **No admission control**: any peer that knows a ticket can query public directory and
  inference endpoints; there is no way to run a closed group of workers/clients.
- **No third-party revocation**: only the node itself can revoke its key, so a stolen key
  cannot be revoked by the mesh owner while the key is still valid (until its manifest expires
  or the owner somehow regains the key). There is no scoped authority that can remove a member
  or cancel an invitation.

M4-D-2 adds private meshes as a first-class, opt-in mode:

- a **mesh authority** (an Ed25519 key; `MeshId` is its public node id) signs invitations and
  revocations;
- an invitation is an identity-bound, expiring, revocable capability for one invited node id;
- admission is enforced on every mesh directory and mesh inference connection (directory
  sync, non-streaming inference, streaming inference);
- directory state, manifests, invitations and mesh revocations are scoped to one mesh and
  exchanged only over mesh protocol ALPNs, never mixed with public M4-D-1 records;
- an invitee can delegate admission to an ephemeral client endpoint key (a node's gateway
  client must connect to its own server endpoint, and iroh rejects self-connect);
- mesh-authority revocations can target a member node id or an invite nonce, propagate through
  mesh snapshots, and make both the revoked node and its peers fail closed.

## Goals

- `tensornet-net` gains a transport-independent `mesh` module (reusable by non-iroh
  transports and tests):
  - `MeshId([u8; 32])`: authority Ed25519 public key bytes (equal to the authority's
    `NodeId`), hex `Display`, `from_authority(&Identity)`, `authority_node_id()`.
  - `MeshInvite` / `SignedMeshInvite` (schema 1, domain `tensornet.mesh.invite.v1`):
    `{ schema, mesh_id, invitee: NodeId, issued_unix_ms, expires_unix_ms, nonce: [u8; 16] }`
    signed by the authority identity whose node id equals `mesh_id`.
    - `MeshInvite::validate`: schema 1; `issued_unix_ms > 0`; `expires_unix_ms >
      issued_unix_ms`; TTL `<= MAX_MESH_INVITE_TTL_MS` (30 days); nonce not all zero.
    - `SignedMeshInvite::verify_signature()`: structure + 64-byte authority signature by
      `mesh_id` (no time check; used by delegation signing).
    - `verify_at(now)`: `verify_signature`; `issued > now + MAX_MESH_CLOCK_SKEW_MS` rejected
      (`NotYetValid`, skew 5 min); `now > expires_unix_ms` rejected (`Expired`).
    - Accessors `mesh_id()`, `invitee()`, `nonce()`, `expires_unix_ms()` on
      `SignedMeshInvite`; fields remain public for serde/wire.
    - `SignedMeshInvite::sign(authority, invite)` rejects a mesh id that is not the signer's
      node id; signatures are deterministic.
  - `MeshRevocationSubject { Member(NodeId), Invite([u8; 16]) }` and
    `MeshRevocation` / `SignedMeshRevocation` (schema 1, domain
    `tensornet.mesh.revocation.v1`):
    `{ schema, mesh_id, subject, issued_unix_ms, reason: RevocationReason }` signed by the
    mesh authority. Validation: schema 1; `issued_unix_ms > 0`; an `Invite` nonce is not all
    zero. `verify_at(now)`: future-skew check + 64-byte authority signature; revocations are
    permanent. Schema 1 wire layout is frozen: `Member` variant before `Invite`, field order
    exactly as listed. Subjects derive `Ord` in that variant order for deterministic sorting.
  - `MeshDelegation` (domain `tensornet.mesh.delegate.v1`):
    `{ invite: SignedMeshInvite, delegate: NodeId, proof: Vec<u8> }`.
    - `sign(invitee: &Identity, invite, delegate)` requires `invitee.node_id() ==
      invite.invite.invitee`, validates invite structure and verifies the authority signature
      (`invite.verify_signature()`, no time check), and signs `domain || postcard(invite) ||
      delegate bytes` with the invitee key (proof 64 bytes).
    - `verify_at(now)`: verifies the embedded invite at `now` (authority signature, time
      window) and the invitee proof. Callers must additionally check that `delegate` equals
      the authenticated connection remote id and that `invite.mesh_id()` is their mesh.
    - Delegation lets an invitee's ephemeral client endpoint prove admission without exposing
      the invitee secret key or needing a second invite; possessing the invitee key can mint
      delegations, matching the identity-bound capability model.
  - `MeshMember { invite: SignedMeshInvite, manifest: SignedNodeManifest }`:
    - membership proof pairs an authority-signed invite with the member's own signed manifest;
    - `verify_at(expected_mesh, now)`: `invite.mesh_id() == expected_mesh`; invite verifies at
      `now`; `invite.invitee() == manifest.manifest.node_id`; manifest verifies at `now`; any
      failure rejects the member. `NodeManifest` schema 1 is unchanged (no mesh field).
  - `MeshDirectoryView { mesh_id, members: Vec<MeshMember>, revocations:
    Vec<SignedMeshRevocation> }`:
    - caps `MAX_MESH_MEMBERS = 64`, `MAX_MESH_REVOCATIONS = 64`;
    - `validate_structure()` checks schema/caps/signature lengths (64-byte invite, manifest,
      revocation signatures), every invite/revocation `mesh_id == view.mesh_id`, invite
      invitee == manifest node id, invite/revocation structural validation and manifest
      structural validation (no time/signature math);
    - `verified_members_at(now)` verifies revocations first (mesh match + authority signature +
      time), builds revoked member-node and invite-nonce sets, then keeps only members whose
      invite/manifest verify at `now` and are not revoked; invalid records are ignored;
    - `verified_manifests_at(now)` returns those members' manifests (for coordinator/tests).
  - `canonicalize_mesh_revocations(revocations, mesh_id, now) -> Result<Vec<
    SignedMeshRevocation>, MeshError>`: verifies every input at `now` and its mesh id (any
    invalid/wrong-mesh/not-yet-valid item is an error; raw duplicates and losing records are
    allowed), keeps the smallest `(issued_unix_ms, signature)` per subject, rejects more than
    `MAX_MESH_REVOCATIONS` distinct subjects, and returns records sorted by subject. Used by
    iroh startup and CLI compatibility; cache observation remains per-record permissive.
  - `MeshDirectoryCache` (bounded, single-mesh, transport-independent):
    - constructed with a `MeshId`; all views/records must match it;
    - `pin_self(node_id, invite_nonce)` (first call wins): pins the local node's own member
      slot (and its pinned invite nonce) plus its two possible self-subject revocation keys
      (`Member(node_id)` and `Invite(invite_nonce)`). Bounds: at most 64 remote members + 1
      pinned own member; at most 64 remote revocation records + the pinned self-subject
      revocation records (max 66 stored records);
    - **bounded revocation floor**: valid remote revocations that cannot be stored as full
      records because the 64-record cap is full are remembered as revocation-subject
      tombstones in a bounded `BTreeSet<MeshRevocationSubject>` capped at
      `MAX_MESH_REVOCATION_TOMBSTONES = 64`; `is_revoked` and `observe_member` check both
      stored records and tombstones so a revoked remote member cannot resurrect on the next
      merge at capacity; full records beyond capacity are not gossiped (they have no stored
      record), so tombstones are local enforcement only; a pinned self-subject revocation
      always becomes a stored record (bypasses both caps);
    - `observe_member(member, now)`: verifies membership at the cache's mesh id; a member for
      the pinned node with an invite nonce different from the pinned nonce is rejected with
      `MeshError::PinnedInviteMismatch` (cannot replace the pinned self credential); revoked
      member node/invite returns `ObserveOutcome::Revoked`; identical record `Unchanged`;
      lower manifest `issued_unix_ms` `Stale`; higher `Updated`; equal manifest issue uses
      deterministic lexicographic `(manifest.signature, invite.signature)` with the smaller
      tuple winning (`Updated`/`Stale`); a new remote member at capacity prunes
      expired/invalid remote members first (never the pinned own member) then returns
      `CapacityReached`;
    - `observe_revocation(revocation, now)`: verifies mesh id + authority signature/time;
      canonical one record per `MeshRevocationSubject` keeping the smallest
      `(issued_unix_ms, signature)` (so the earliest record's `reason` is retained; operators
      must revoke once with the intended reason); accepting/updating/observing-valid removes
      the matching member (`Member(node)` removes that node; `Invite(nonce)` removes any
      member carrying that invite nonce); a new remote subject at capacity still removes
      affected members, records a tombstone when the tombstone floor has room, and returns
      `CapacityReached` without storing a full record (pinned self subjects bypass capacity);
      if the tombstone floor is also full, the subject is not remembered beyond the current
      merge;
    - `merge_view(view, now) -> Result<MeshMergeOutcome, MeshError>`: if `view.mesh_id` differs
      returns `MeshIdMismatch` without mutation; otherwise revocations first then members,
      ignoring every per-record rejection (invalid/stale/capacity and `PinnedInviteMismatch`
      for the pinned node) without failing the view; offer merges in the directory handler use
      the same per-record skip semantics. `MeshMergeOutcome { revoked_subjects:
      BTreeSet<MeshRevocationSubject> }` contains every valid revocation subject observed in
      the view (stored, canonical-losing, or capacity-rejected) with a helper
      `revokes_member(node, invite_nonce)`; members in the same view whose node/invite is in
      the outcome or already revoked/tombstoned are skipped (same-merge anti-resurrection
      holds even when the tombstone floor is full);
    - `members_at(now)`, `manifests_at(now)` return valid, non-revoked members/manifests sorted
      by `NodeId`; `pinned_member_active(now)` returns true only when the pinned node's cached
      member is valid at `now` and carries the pinned invite nonce; `revocations()` returns
      stored full records sorted by subject (tombstones are not included);
      `directory_view_at(now)` returns the cache's `MeshDirectoryView`; `is_revoked(node,
      invite_nonce)` checks stored records + tombstones; `is_active_member(node, now)`;
      counts for tests (`member_count`, `revocation_count`, `tombstone_count`);
    - `MeshDirectoryCache::new(mesh_id)` never mixes records from another mesh.
  - `MeshError` variants: schema, authority/mesh mismatch, invitee mismatch (with a message
    identifying signer vs invitee where useful), invalid validity window/TTL, invalid nonce,
    pinned invite mismatch, not-yet-valid, expired, signature length/signature, manifest
    passthrough, encode. `NetError::InvalidMesh(#[from] MeshError)`.
- `tensornet-iroh` gains a mesh wire protocol module (`pub mod mesh`) and mesh runtime mode:
  - New ALPNs (public ALPNs/frames untouched):
    - `ALPN_DIRECTORY_MESH = b"tensornet.directory.mesh.v1"`
    - `ALPN_INFERENCE_MESH = b"tensornet.infer.mesh.v1"`
    - `ALPN_INFERENCE_STREAM_MESH = b"tensornet.infer.stream.mesh.v1"`
  - Mesh protocol version 1 frames reuse the shared versioned framing helper
    (crate-private parameterization of max frame size; existing public directory frame
    functions/signatures unchanged):
    - auth frame `MeshAuth { delegation: MeshDelegation }`, version 1, max
      `MAX_MESH_AUTH_FRAME_BYTES = 8 KiB`;
    - directory frame `MeshDirectoryMessage::{SyncRequest(MeshSyncRequest), SyncResponse(
      MeshDirectoryView), Error(RemoteError)}` with `MeshSyncRequest { delegation:
      MeshDelegation, offers: MeshDirectoryView }`, version 1, max 256 KiB;
    - structural validation on encode/decode uses `MeshDirectoryView::validate_structure` and
      delegation structural validation (`invite.validate`, 64-byte invite signature, 64-byte
      proof) for both auth and directory messages, caps (64/64), mesh id consistency (every
      offer record matches `offers.mesh_id`; `delegation.invite.mesh_id() == offers.mesh_id`),
      and sanitized error rules; time/signature verification runs in handlers;
    - `pack_mesh_view(view, required_member: Option<NodeId>, fits)` keeps the mesh id, selects
      the first member with `node_id == required_member` as the required member (must fit),
      then considers revocations, then all remaining members in input order (same duplicate
      semantics as public packing), skipping optional records that would exceed the
      frame/cap budget; an oversized required member error propagates.
  - `MeshServerConfig { invite: SignedMeshInvite, initial_revocations:
    Vec<SignedMeshRevocation> }`, `MeshClientConfig { delegation: MeshDelegation,
    initial_revocations: Vec<SignedMeshRevocation> }`, and opaque cloneable
    `MeshCacheHandle` (shared `Arc<Mutex<MeshDirectoryCache>>`, no public constructor).
  - `IrohNode::start_mesh(secret_key, config, service, manifests, mesh: MeshServerConfig)`
    (existing `start`/`start_with_revocations` unchanged and public):
    - binds endpoint advertising only mesh ALPNs; registers only mesh directory and mesh
      inference handlers (public ALPNs rejected at ALPN negotiation);
    - invite must be signed, currently valid, not expired, and `invite.invitee() == endpoint
      node id`; initial mesh revocations are checked with `canonicalize_mesh_revocations`
      (invalid/not-yet-valid beyond skew/wrong-mesh records are errors; >64 distinct subjects
      rejected; raw duplicates/losers allowed; canonicalized sorted list used); pin self
      BEFORE observing initial revocations; reject if own member or own invite nonce is
      revoked; validate/observe own `MeshMember` (own invite + own fresh manifest) and reject
      if the own membership is not active;
    - `IrohNode::mesh_cache_handle(&self) -> Option<MeshCacheHandle>` returns the shared cache
      handle in mesh mode so in-process clients (CLI) can share observations;
    - directory handler: one request/response under `io_timeout`; wrong message kind ->
      `Error(InvalidRequest, "expected a mesh directory sync request")`; errors if own
      membership is revoked/expired (`Error(HandlerFailed, "mesh membership is revoked or
      expired")`); checks `offers.mesh_id == local` before caller admission (`Error(
      InvalidRequest, "mesh id mismatch")`, no merge; structural validation already ties
      offers mesh to delegation invite mesh, so this catches a structurally valid foreign-mesh
      request on the wire and is unit-testable); verifies caller delegation (`delegate ==
      connection.remote_id()`, invite valid/unexpired, invite mesh == local, caller
      member/invite not revoked) -> else `Error(HandlerFailed, "mesh admission denied")`;
      merges offers into cache (receiving `MeshMergeOutcome`; per-record rejections including
      pinned-invite mismatch are skipped); rejects caller if the merge outcome or updated
      cache revokes its member node or invite nonce (even at tombstone-floor capacity), and
      rejects own membership if the outcome/updated cache revokes this node/invite; refreshes
      own manifests via `fresh_source_manifests`,
      filters to own-node manifests, observes own member records (pinned nonce), re-checks own
      membership/invite time and `pinned_member_active(now)`; packs response with required
      own member, writes `SyncResponse` under `io_timeout`, finishes and waits `close_grace`.
      Unauthorized callers are rejected before any cache mutation; source/manifest/packing
      failures -> sanitized `Error(Internal, ...)`;
    - inference handlers (non-streaming and streaming) reuse the existing public handler code;
      in mesh mode, after accepting the bi-stream, they read one `MeshAuth` frame and then one
      bounded wire-v2 request frame under `io_timeout` (reading the bounded request first
      ensures the client's write completes and lets the server return a structured error with
      the request id). Auth-frame or request-frame read/decode/timeout failures before a
      request id exists close the connection exactly like the public path (protocol error / io
      timeout, no terminal frame). Once the request frame is decoded, validate
      delegation/own membership; on any failure write one terminal wire-v2 Error
      (`RemoteError::new(Some(request_id), HandlerFailed, "mesh admission denied" | "mesh
      membership is revoked or expired")`), finish the stream and connection, and return
      **before acquiring a limiter permit or calling the service**. Public mode skips
      auth/preamble entirely. On success, re-check own membership before calling the service;
      if missing, return the same terminal error with the request id. The limiter key in mesh
      mode is the delegation's invitee `NodeId` (not the ephemeral delegate endpoint id), so
      multiple delegations for one invitee share the per-peer cap; global cap unchanged.
      Requests that pass use the unchanged wire-v2 request/stream contract, limiter key,
      timeouts, receipts and settlement;
    - a running node that merges a mesh-authority revocation of its own member/invite fails
      closed immediately (directory errors, inference terminal error) even when the remote
      revocation cache is full (pinned self-subject slots); a node whose invite expires at
      `now` fails closed at each admission without needing gossip. Inference admission checks
      invite validity + revocation (not manifest expiry); directory serving additionally
      requires an active pinned member record (invite + manifest valid at now), which is
      refreshed from `ManifestSource` per directory request;
    - public `own_identity_revoked`/self-revocation paths remain untouched for public mode and
      are not registered in mesh mode.
  - `IrohClient` (existing `bind` unchanged and public):
    - `bind_mesh(secret_key, config, bootstraps, mesh: MeshClientConfig)` creates a private
      pinned cache and behaves as `bind_mesh_with_cache`;
    - `bind_mesh_with_cache(secret_key, config, bootstraps, mesh: MeshClientConfig, cache:
      MeshCacheHandle)` validates delegation (verifies at now, `delegation.delegate ==
      secret_key.public()` node id), validates initial revocations with
      `canonicalize_mesh_revocations`, and requires the supplied cache's mesh id and pinned
      self (`invite.invitee()`, invite nonce) to match the delegation invite (else
      `IrohError::Mesh`); pins self BEFORE observing initial revocations; seeds initial
      revocations; rejects own member/invite revoked; binds endpoint advertising only mesh
      ALPNs; stores `MeshClientState { delegation, invite, cache: shared handle }`.
      CLI uses `iroh_node.mesh_cache_handle()` with `bind_mesh_with_cache`, so server and
      client in one process share membership/revocation observations (a revocation observed
      by either immediately applies to both); standalone callers using separate caches
      enforce their own observations until records are offered/shared (documented residual);
    - `Directory::directory_view`/`manifests` in mesh mode: verify own membership at now
      (invite verifies at now + cache not revoked invitee/invite nonce; else
      `Transport("mesh membership is revoked or expired")`); query all bootstraps concurrently
      with existing connect/manifest/straggler/directory timeouts and `FuturesUnordered`
      aggregation; per peer only `ALPN_DIRECTORY_MESH` (no public fallback); pack offers from
      the shared mesh cache with own delegation in `SyncRequest`; require `SyncResponse` mesh
      id match and a valid active member for the bootstrap's own node id, merge the view
      (using `merge_view`), reject protocol errors; after successes re-check own membership
      (responses/other observations may deliver own revocation) and return `DirectoryView {
      manifests: <active mesh member manifests>, revocations: [] }`; 0 successes -> transport
      error;
    - `add_mesh_revocation(&self, SignedMeshRevocation) -> Result<(), IrohError>` mesh mode
      only (public mode returns `IrohError::Mesh("client is not configured for a mesh")`);
      verifies/observes into the cache (capacity/revoked errors via `IrohError::Mesh`);
    - `NodeTransport::infer`/`infer_stream` in mesh mode: require own membership valid and
      target `is_active_member(target, now)` (else `NetError::Transport` before dialing),
      connect only the mesh inference ALPN, write `MeshAuth` frame then the unchanged wire-v2
      request, finish/read as public; server admission errors surface as `NetError::Remote`;
      public mode code paths/ALPNs unchanged.
  - `IrohError::Mesh(String)` for mesh config/invite/delegation/revocation/token/startup
    errors (additive; CLI exhaustive match updated). `IrohError` root re-exports:
    `MeshServerConfig`, `MeshClientConfig`, `MeshCacheHandle`, mesh ALPN constants, token
    constants/functions; `mesh` module exposes wire types/codecs/constants.
  - Copyable operator tokens in `tensornet-iroh::ticket`:
    - `tensornet-mesh-invite-v1:` + lowercase hex `postcard(SignedMeshInvite)`, max 4 KiB;
    - `tensornet-mesh-revoke-v1:` + lowercase hex `postcard(SignedMeshRevocation)`, max 4 KiB;
    - encode/decode validate structure and signature length only; time/signature verification
      happens at use sites (`serve --mesh-invite`, startup helpers, `verify_at`).
- `tensornet-node`: no coordinator protocol change; mesh client `Directory` returns only
  active mesh member manifests, so `models`/`prepare_chat`/receipt verification/settlement work
  unchanged. Add integration coverage for non-streaming + streaming coordinator chat over a
  mesh.
- `tensornet-cli`:
  - `tensornet id --identity-key <path>`: load or create a private TNID key and print the full
    node id hex (operator needs the invitee id; no secrets printed).
  - `tensornet mesh init --mesh-key <path>`: load or create a TNID authority key, print mesh
    id (authority node id) and key path; key file 0600.
  - `tensornet mesh invite --mesh-key <path> --invitee <node-id> [--ttl-hours N]`: load
    existing authority key only (never create); parse 64-hex node id; default TTL 24 hours,
    accepted 1..=720; random non-zero 16-byte nonce from OS RNG; sign invite; print
    `tensornet-mesh-invite-v1:` token, mesh id, invitee, invite id (nonce hex), expiration,
    and a hint that older invites stay valid until expiry or explicit `mesh revoke --invite-id`;
  - `tensornet mesh revoke --mesh-key <path> (--member <node-id> | --invite-id <32-hex>)
    [--reason retired|compromised|superseded]`: load existing authority key only; require
    exactly one target; sign revocation (first revocation per subject decides canonical
    reason); print `tensornet-mesh-revoke-v1:` token, mesh id, subject, reason;
  - `serve --p2p` adds `--mesh-invite <token>` (clap requires only `--p2p`; the required
    existing `--identity-key` is enforced by manual preflight so missing it gets dedicated
    help instead of clap's generic error) and repeatable `--mesh-revocation <token>` (clap
    requires `--mesh-invite`):
    - validation order before binding a TCP listener or starting an engine:
      1. reject combining public `--revocation` with `--mesh-invite` (dedicated help);
      2. require an existing `--identity-key` for mesh mode (do not silently create a key
         that cannot match an already-issued invite; actionable help pointing at
         `tensornet id --identity-key`); decode/verify invite token at now; decode/verify mesh
         revocation tokens at now and same mesh id; canonicalize/cap distinct subjects at 64
         (using the shared net canonicalization semantics) — no key/binding side effects for
         invalid tokens;
      3. reject if an initial revocation targets the invitee (`Member`) or the invite nonce
         (`Invite`) with dedicated help (do not start a revoked member);
      4. load the existing worker key (`load_node_key`, never create in mesh mode); require
         `invite.invitee() == worker node id` with dedicated help naming `--identity-key`;
      5. bind listener, start engine/worker, start `IrohNode::start_mesh` with
         `MeshServerConfig { invite, initial_revocations }`; generate ephemeral client key,
         sign `MeshDelegation` with the worker identity for the client endpoint node id, and
         bind the coordinator client with `bind_mesh_with_cache` using
         `iroh_node.mesh_cache_handle()` and the same initial revocations;
    - banner shows mesh id and mesh-revocation count when present; mesh mode only uses mesh
      ALPNs/peers; graceful Ctrl-C cleanup unchanged; non-P2P and public P2P paths unchanged;
    - `CliError::from_iroh` handles `IrohError::Mesh` with actionable mesh/help text; dedicated
      preflight errors cover invitee mismatch, own revoked invite/member, public-revocation
      mix, missing identity key, invalid token.
- Tests (unit + localhost QUIC + CLI + env-gated real/smoke):
  - net mesh: invite/revocation/delegation signing, verification, tamper/domain/key-mesh
    mismatch, TTL/expiry/skew/nonce boundaries, structural validation, message roundtrips;
    cache member freshness/tie-break both orders, expiry/capacity/pruning/pin-self first-wins,
    pinned invite mismatch rejection, revocation canonicalization/removal by member+invite/
    capacity/pinned self slots, bounded tombstone floor behavior (revoked remote member does
    not resurrect on next merge; tombstone cap residual; merge outcome includes capacity-
    rejected valid subjects; same-merge anti-resurrection even when floor full), mesh-mismatch
    whole-view rejection, active member/views, pinned_member_active, verified views ignoring
    invalid/wrong-mesh/revoked records; canonicalize helper duplicates/losers/>64/wrong mesh/
    future.
  - iroh wire: auth + directory frame roundtrip, version isolation, hostile lengths/truncation/
    caps/signature lengths/proof lengths/mesh mismatch/invitee mismatch; packing with required
    member first, revocation priority, budget/cap trimming, oversized required error, duplicate
    semantics.
  - iroh transport: mesh directory sync + own-member requirement; delegated client endpoint
    admitted; transitive gossip; streaming + non-streaming inference through Coordinator;
    shared cache handle (server observes revocation via client C offer -> shared A client
    immediately fails closed; own revocation via `add_mesh_revocation` shared); admission
    denial for wrong mesh, expired/tampered invite/delegation, wrong delegate, revoked caller,
    public ALPN against mesh node and mesh ALPN against public node; server rejects
    unauthorized offers without mutating cache; invalid offered records ignored per record;
    caller offering its own revocation is denied and cache observes it; runtime authority
    revocation (member and invite) propagates, revoked server/client fail closed, full remote
    revocation cache + tombstone floor + pinned self slots, hostile 64-member crowd-out,
    invite expiry runtime fail-closed, revocation of old invite with new invite re-admission;
    cross-mesh isolation for records/tokens/peers; raw server missing own member/mesh mismatch/
    wrong kind/remote error; per-invitee limiter across delegated clients; existing public
    M4-D-1 tests unchanged.
  - CLI: clap args/requirements; `id` creates/loads stable key; `mesh init` creates key/mesh
    id; `mesh invite` token decodes/verifies/fields/expiry/nonce + old-invite hint; `mesh
    revoke` member+invite tokens decode/verify; missing mesh key never created; `serve
    --mesh-invite` rejects public-revocation mix, missing identity key, invitee mismatch,
    expired/invalid token, own-revoked invite/member before binding/engine and does not create
    keys for invalid input; multi-process mesh smoke: authority init/invites, mesh nodes A
    (real SmolLM2) + B/C (mock) with B/C gateway inference routed over mesh to A, C seeds A's
    authority revocation so A's node fails closed and B/C drop A, public node P bootstrapped
    to A sees nothing from the mesh; all nodes exit 0 with no leftover llama-server.
- Docs updated (README/architecture/protocol/threat-model/roadmap/spec/plan), with honest
  residuals and deferrals.

## Non-goals and anti-goals in M4-D-2

- **No multi-mesh membership per process**: a node or client joins at most one private mesh
  at a time; no routing/combining manifests across meshes. Running another mesh requires
  another process/config. (Residual documented; future work.)
- **No one-time-use consumption ledger for invites**: an invite is a single-identity
  capability (bound to one `invitee` node id, valid until expiry, revocable by nonce), not a
  bearer token for arbitrary nodes. Replay by the same identity is idempotent; global
  one-time use would require an online authority/ledger, deliberately out of scope. The
  16-byte nonce identifies the invite for revocation/canonicalization. Issuing a new invite
  for the same node does **not** invalidate the old invite: both remain valid until expiry or
  explicit `mesh revoke --invite-id`; operators rotating invites should revoke the superseded
  invite nonce.
- **No authority key rotation/chain/CRL transparency or threshold signing**: one authority
  key per mesh id; rotating the authority changes the mesh id (new mesh). Authority key
  compromise controls that mesh; OS keystore/device-bound identity remains M6.
- **No persistence**: mesh cache, revocation records, tombstones and freshness state are
  in-memory per process (restart forgets observed revocations/tombstones until re-seeded/
  gossiped); invite tokens and authority keys are files. Persistence remains M6.
- **No dial-address gossip or automatic invite distribution**: peer tickets still carry
  addresses; operators distribute invite/revocation tokens out-of-band. Revocation only takes
  effect on nodes that receive it (seed via `--mesh-revocation` or gossip via meshes); a
  revoked node isolated from all peers cannot be forced offline remotely (distributed
  propagation residual).
- **No traffic-analysis/anonymity guarantees**: QUIC encrypts payloads and authenticates
  endpoints; relay operators still observe connection metadata, and mesh admission does not
  hide that a node talks to a peer. Not a Tor/anonymity system.
- **No rate limiting/connection caps/abort budgets** for mesh auth/directory/inference beyond
  existing timeouts/frame caps/in-flight limits → **M4-E/M6**.
- **No automatic invite renewal**; invites expire and must be reissued; no background
  invite-refresh task.
- **No public-directory changes**: public M4-D-1 ALPNs, frames, caches, self-revocation
  tokens and behavior remain byte-compatible; public clients cannot join/query a mesh and
  mesh clients never fall back to public directory/inference. No manifest schema bump.

## Constraints

- `#![forbid(unsafe_code)]`; no new external crates (CLI adds `getrandom.workspace = true`
  for invite nonces; existing workspace dependency). No panics/unwraps on network/config
  input; no secrets in Debug/errors; sanitize remote errors via existing `RemoteError`.
- Caps/constants: `MAX_MESH_MEMBERS = 64`, `MAX_MESH_REVOCATIONS = 64`,
  `MAX_MESH_REVOCATION_TOMBSTONES = 64`, `MAX_MESH_INVITE_TTL_MS = 30 days`,
  `MAX_MESH_CLOCK_SKEW_MS = 5 min`, `MAX_MESH_AUTH_FRAME_BYTES = 8 KiB`, mesh directory
  frame cap 256 KiB, mesh token caps 4 KiB each, invite nonce 16 bytes, signatures 64 bytes.
- Public constants/frames/ALPNs/tests unchanged; mesh uses separate ALPNs and leaves public
  wire v2 unchanged.
- Review + gates before every commit: fmt, clippy workspace `-D warnings`, workspace tests,
  rustdoc `-D warnings`, env-gated real tests, mesh + public CLI smoke, subagent review.

## Approaches considered

1. **Separate mesh protocol ALPNs + paired `MeshMember` records + delegation (chosen)**:
   public M4-D-1 network/storage stays untouched; mesh directory/inference use dedicated
   ALPNs and a single-mesh cache; admission is proven on every connection; invitee can
   delegate to an ephemeral client endpoint; CLI shares the mesh cache between its server and
   client. Cost: parallel mesh message/cache/client/server code paths and one-mesh-per-process
   constraint. Chosen because it gives strict cross-mesh isolation, preserves public interop
   exactly, and makes admission enforceable for both directory and inference without changing
   public wire frames.
2. **Extend public directory v2 / inference wire with optional mesh fields (v3/additive)**:
   reuses one sync/cache path and fewer frames, but mixes public/private records in one
   directory cache, risks leaking mesh records to public peers or requiring complex
   view filters, changes public message shapes/wire version, and still needs an inference
   admission mechanism. Rejected for isolation/compatibility risk.
3. **Bearer invite token checked only at bootstrap, no authority revocation propagation**:
   smallest change, but tokens leak/are reusable by anyone, stolen keys cannot be revoked,
   and mesh directory would not be scoped. Rejected because it fails the core security
   goal of private meshes.

## Design details

### 1. `tensornet-net::mesh`

New module `crates/tensornet-net/src/mesh.rs`, re-exported from `tensornet-net` root:
`MeshId`, `MeshInvite`, `SignedMeshInvite`, `MeshRevocation`, `MeshRevocationSubject`,
`SignedMeshRevocation`, `MeshDelegation`, `MeshMember`, `MeshDirectoryView`,
`MeshDirectoryCache`, `MeshMergeOutcome`, `MeshError`, `canonicalize_mesh_revocations`,
`MAX_MESH_MEMBERS`, `MAX_MESH_REVOCATIONS`, `MAX_MESH_REVOCATION_TOMBSTONES`,
`MAX_MESH_INVITE_TTL_MS`, `MAX_MESH_CLOCK_SKEW_MS`, `MESH_SCHEMA_V1`,
`MESH_INVITE_SIGNING_DOMAIN`, `MESH_REVOCATION_SIGNING_DOMAIN`,
`MESH_DELEGATION_SIGNING_DOMAIN`. `NetError::InvalidMesh(#[from] MeshError)`.

Signing domains are distinct from manifest/revocation domains so cross-protocol signature
replay fails. All signed records encode with `tensornet_core::codec::encode` (postcard,
schema-versioned) and sign `domain || encoded`; delegation signs `domain || encode(invite) ||
delegate.as_bytes()`. Signature fields are `Vec<u8>` with exact 64-byte checks at validation/
verify/decode boundaries. `MeshRevocationSubject` variant order (`Member`, then `Invite`) and
record field order are frozen as schema-1 wire/token format.

`MeshId` is the authority's Ed25519 public key bytes (`NodeId` bytes), so mesh identity is
self-certifying: a record's `mesh_id` names the key that must have signed it. No global mesh
registry; two operators using the same authority key are the same mesh.

Validation/verification invariants:
- `MeshInvite::validate` and `MeshRevocation::validate` are structural/time-window checks only;
  `SignedMeshInvite::verify_signature`/`SignedMeshRevocation::verify_signature` verify the
  64-byte authority signature without time; `verify_at(now)` adds invite time window
  (`NotYetValid` beyond skew, `Expired` after `expires_unix_ms`) or revocation future skew.
  `SignedMeshInvite::sign`/`SignedMeshRevocation::sign` enforce signer == authority for
  `mesh_id`.
- `MeshDelegation::sign` enforces invitee signer and verifies the embedded invite structure +
  authority signature without time (`verify_signature`); `verify_at(now)` verifies invite at
  now and proof by invitee. Handlers bind `delegate == connection.remote_id()`; delegate id
  need not equal invitee (delegation) and may equal invitee (direct client).
- `MeshMember::verify_at(mesh_id, now)` enforces expected mesh + invitee==manifest node +
  both signatures/time windows; invalid/wrong-mesh/revoked records are ignored per record in
  views/merges; matching invalid records never mutate cache state.
- `MeshDirectoryCache` pinning is first-wins; remote member/revocation caps are counted
  excluding pinned self slots; pruning expired/invalid remote members happens only for
  non-pinned capacity; pinned own member is never pruned and only a member carrying the
  pinned invite nonce is accepted for the pinned node; pinned self revocation subjects
  (`Member(pinned node)`/`Invite(pinned nonce)`) bypass revocation and tombstone capacities so
  a running node always observes its own authority revocation even in a hostile full cache.
- Bounded revocation floor: when the 64 full remote revocation records are full, a new valid
  remote revocation still removes affected members and, if the 64-subject tombstone set has
  room, remembers the subject so `is_revoked`/`observe_member` reject it on all later merges.
  Tombstones have no full record and are not included in wire snapshots; valid authority
  revocations beyond `64 stored + 64 tombstones` remote subjects are not remembered after the
  offering merge (residual documented; the per-merge `MeshMergeOutcome` still records every
  valid subject observed in that merge, including ones beyond both caps).
- `merge_view` rejects a whole view with `MeshIdMismatch` before any mutation; within a
  matching mesh, revocations first, invalid/stale/capacity per record ignored, and every valid
  revocation subject (stored, canonical-loser, tombstoned, or capacity-rejected) is returned
  in `MeshMergeOutcome.revoked_subjects`; members whose node/invite is revoked or covered by
  the outcome are skipped (same-merge anti-resurrection even with full tombstones).
- Expired/invalid members are omitted from `members_at`/`manifests_at`/`directory_view_at`;
  a member record is valid only while both its invite and manifest verify at `now`.

### 2. Mesh wire protocol (`tensornet-iroh::mesh`)

Public module with:
- `MESH_PROTOCOL_VERSION = 1`, `MAX_MESH_AUTH_FRAME_BYTES = 8 * 1024`,
  `MAX_MESH_DIRECTORY_FRAME_BYTES = 256 * 1024`,
  `MAX_MESH_MEMBERS_PER_SYNC = 64`, `MAX_MESH_REVOCATIONS_PER_SYNC = 64`.
- `MeshAuth { delegation: MeshDelegation }`, `MeshSyncRequest { delegation: MeshDelegation,
  offers: MeshDirectoryView }`, `MeshDirectoryMessage::{SyncRequest(MeshSyncRequest),
  SyncResponse(MeshDirectoryView), Error(RemoteError)}`.
- Versioned frame codec functions `encode_mesh_auth_frame`, `decode_mesh_auth_frame`,
  `read_mesh_auth_frame`, `write_mesh_auth_frame`, and `encode_mesh_directory_frame`,
  `decode_mesh_directory_frame`, `read_mesh_directory_frame`, `write_mesh_directory_frame`.
  Shared crate-private versioned framing helpers are parameterized by max frame size; frame
  length/version/caps checked before allocation/decoding; `MeshDirectoryMessage::validate`
  calls `MeshDirectoryView::validate_structure` for both request offers and responses, checks
  delegation structure (invite structural validation, 64-byte invite signature, 64-byte proof)
  for `SyncRequest`, `delegation.invite.mesh_id() == offers.mesh_id`, and error rules; auth
  frame validation checks delegation structure. Time/signature verification happens in
  handlers and cache.
- `pack_mesh_view(view, required_member: Option<NodeId>, fits) -> Result<MeshDirectoryView,
  WireError>` preserving `mesh_id`, selecting the first member whose `node_id ==
  required_member` as the required member (must fit), then revocations, then remaining members
  in input order (duplicate node ids, including later duplicates of the required id, remain
  optional entries), dropping optional records that make `fits` fail; empty packed view must
  fit; required member error propagates. `fits` uses the exact mesh directory frame encoder
  with the intended message wrapper (and thus enforces 64/64 caps and 256 KiB).
- Auth frames are used only for mesh inference; directory sync carries delegation in
  `SyncRequest`.

### 3. Iroh mesh runtime

Endpoint binding gains an ALPN-list parameter internally (`bind_endpoint_with_alpns`);
existing `bind_endpoint` keeps public ALPNs for public mode and tests. Public mode endpoint
ALPNs = existing four; mesh mode endpoint ALPNs = the three mesh ALPNs only. Public node does
not accept mesh ALPNs; mesh node does not accept public ALPNs (iroh ALPN rejection is a failed
connect/fallback; mesh client never falls back to public).

`IrohNode`:
- Existing `start`/`start_with_revocations` construct `NodeState { mesh: None, ... }` and
  register the existing public four handlers unchanged.
- New `start_mesh(secret_key, config, service, manifests, MeshServerConfig { invite,
  initial_revocations })` validates config/invite/identity/revocations (pin self BEFORE
  observing initial revocations; `canonicalize_mesh_revocations`), builds pinned
  `MeshDirectoryCache`, validates own fresh manifest and inserts own `MeshMember`, and
  registers mesh directory + (shared) inference handlers for the mesh ALPNs.
- `NodeState` has `mesh: Option<Arc<MeshNodeState>>`; `MeshNodeState { invite,
  cache: Mutex<MeshDirectoryCache> }` (shared via `Arc`/`MeshCacheHandle`). Mesh helper
  methods: `own_membership_valid_at(now)` (invite verifies at now and `cache.is_revoked(
  self_node, invite.nonce())` false), `admit_delegation(delegation, remote_node, now)`
  (delegate == remote, delegation verifies at now, invite mesh == local, cache not revoked
  invitee/nonce; returns invitee node id for limiter key), `directory_view_at(now)`.
- Mesh directory handler `handle_mesh_directory`: accept one bi/read one
  `MeshDirectoryMessage` under `io_timeout`; `SyncRequest` only -> `Error(InvalidRequest,
  "expected a mesh directory sync request")`; check own membership -> `Error(HandlerFailed,
  "mesh membership is revoked or expired")`; admit caller -> `Error(HandlerFailed, "mesh
  admission denied")`; verify offers mesh id == local -> `Error(InvalidRequest, "mesh id
  mismatch")` (no merge); merge offers receiving `MeshMergeOutcome`; deny caller if outcome or
  updated cache revokes caller member/invite (`HandlerFailed`, "mesh admission denied");
  deny own if outcome or updated cache revokes self member/invite (`HandlerFailed`, "mesh
  membership is revoked or expired"); refresh own manifests via `fresh_source_manifests`,
  filter to own-node manifests, observe own members with pinned invite, re-check own
  membership/time and `pinned_member_active(now)`; snapshot/pack with required own member;
  write `SyncResponse` under `io_timeout`, finish, `finish_connection`. Source/manifest/
  packing failures -> sanitized `Error(Internal, ...)`. Unauthorized callers are rejected
  before any cache mutation.
- Inference handlers reuse existing `handle_infer`/`handle_infer_stream`: in mesh mode after
  accepting the bi-stream, read one `MeshAuth` frame and one bounded wire-v2 request frame
  under `io_timeout`; validate delegation (delegate == authenticated remote id, verify at
  now, mesh match, caller not revoked) and own membership; on any failure write one terminal
  wire-v2 Error (`RemoteError::new(Some(request_id), HandlerFailed, "mesh admission denied" |
  "mesh membership is revoked or expired")`), finish stream/connection, and return before
  limiter/service. Public mode skips auth/preamble entirely. On success, re-check own
  membership before calling service; if invalid return terminal error. Mesh limiter key is
  invitee `NodeId` from the delegation (multiple delegates share per-peer cap); public limiter
  key remains remote endpoint id. Passing requests use unchanged wire-v2 request/stream
  contract, timeouts, receipts and settlement. Inference admission checks invite validity +
  revocation (not manifest expiry); directory serving additionally requires an active pinned
  member record refreshed from `ManifestSource`.
- A running mesh node merging authority revocation of its own member/invite fails closed
  immediately (directory errors, inference terminal error) even with a full remote revocation
  cache (pinned self-subject slots + merge outcome); invite expiry at `now` fails closed at
  each admission without gossip. Public `own_identity_revoked`/self-revocation paths remain
  untouched for public mode.

`IrohClient`:
- Existing `bind` keeps public mode `mesh: None`.
- `bind_mesh(secret_key, config, bootstraps, MeshClientConfig { delegation,
  initial_revocations })`: creates a private pinned cache and calls the same internal setup as
  `bind_mesh_with_cache`.
- `bind_mesh_with_cache(secret_key, config, bootstraps, MeshClientConfig { delegation,
  initial_revocations }, cache: MeshCacheHandle)`: validates delegation verifies at now and
  `delegate == secret_key.public()` node id; validates initial revocations with
  `canonicalize_mesh_revocations`; requires cache mesh id == invite mesh and cache pinned self
  == (`invite.invitee()`, invite nonce) else `IrohError::Mesh`; pins self BEFORE observing
  initial revocations; observes initial revocations; rejects own revoked state; binds
  endpoint advertising only mesh ALPNs; stores `MeshClientState { delegation, invite,
  cache }`. CLI passes `iroh_node.mesh_cache_handle()` so server/client share membership and
  revocation state in-process; standalone separate caches enforce their own observations
  until records are offered/shared (documented residual).
- `Directory::directory_view`/`manifests`: mesh mode checks own membership at now; queries
  all bootstraps concurrently with existing connect/manifest/straggler/directory timeouts and
  `FuturesUnordered` aggregation; per peer only `ALPN_DIRECTORY_MESH` (no public fallback);
  packs offers from local mesh cache with own delegation in `SyncRequest`; requires
  `SyncResponse` mesh id match + valid active member for `bootstrap_node` + merges view;
  errors/remote errors aggregated as public; after successes re-checks own membership
  (responses/observations may deliver own revocation) and returns `DirectoryView { manifests:
  <active mesh member manifests>, revocations: [] }` (mesh revocations stay inside
  `MeshDirectoryCache`; coordinator sees only active members); 0 successes -> transport
  error.
- `add_mesh_revocation(&self, SignedMeshRevocation) -> Result<(), IrohError>` mesh mode only
  (public mode returns `IrohError::Mesh("client is not configured for a mesh")`);
  verifies/observes into cache (capacity/revoked errors via `IrohError::Mesh`).
- `NodeTransport::infer`/`infer_stream`: mesh mode requires own membership valid and target
  `is_active_member(target, now)` (else `NetError::Transport` before dialing), connects only
  mesh inference ALPN, writes `MeshAuth` frame then unchanged wire-v2 request, finishes/reads
  as public; server admission errors surface as `NetError::Remote`. Public mode code
  paths/ALPNs unchanged.

`IrohError::Mesh(String)` for mesh config/invite/delegation/revocation/token/startup errors
(additive; CLI exhaustive match updated). Root re-exports: `MeshServerConfig`,
`MeshClientConfig`, `MeshCacheHandle`, mesh ALPN constants, token constants/functions; `mesh`
module exposes wire types/codecs/constants.

### 4. CLI and operator workflow

- `tensornet id --identity-key <path>`: `load_or_create_node_key`, print full node id line
  (no secrets). Mesh modes require existing keys, so `id` is the way to create a worker key
  before issuing an invite.
- `tensornet mesh init --mesh-key <path>`: `load_or_create_node_key`, print `mesh` id
  (authority node id hex) and key path; idempotent for existing key; key 0600.
- `tensornet mesh invite --mesh-key <path> --invitee <node-id> [--ttl-hours N]`: existing
  authority key only (`load_node_key`; missing key actionable help "run mesh init"); parse
  64-hex node id with actionable error; `ttl_hours` default 24, accepted 1..=720
  (`MAX_MESH_INVITE_TTL_MS`); OS random 16-byte nonzero nonce; invite at now; sign; encode
  token; print token, mesh, invitee, invite id (nonce hex), expires unix ms, and hint that
  older invites remain valid until expiry or explicit `mesh revoke --invite-id`.
- `tensornet mesh revoke --mesh-key <path> --member <node-id> | --invite-id <32-hex>
  [--reason retired|compromised|superseded]`: existing authority key only; exactly one
  target; parse member node id / 16-byte nonce; sign revocation; print token, mesh, subject,
  reason, hint to seed via `serve --p2p --mesh-invite ... --mesh-revocation ...`.
- `serve --p2p` flags: `--mesh-invite <token>` (requires `--p2p` and `--identity-key`),
  repeatable `--mesh-revocation <token>` (requires `--mesh-invite`). Pre-bind validation order
  in §Goals: reject public `--revocation` + mesh; require existing identity key (no key
  creation for mesh); decode/verify invite/revocations at now, same mesh, canonicalize/cap;
  reject own revoked invite/member; load existing worker key (`load_node_key`) and require
  invitee == worker node id; then bind listener/start engine/node; client delegated via
  ephemeral key + worker-signed `MeshDelegation` and `bind_mesh_with_cache` with
  `iroh_node.mesh_cache_handle()`; banner mesh id + mesh-revocation count; Ctrl-C cleanup
  unchanged; errors map `IrohError::Mesh` to actionable mesh help (dedicated preflight errors
  for invitee mismatch, own revoked invite/member, public-revocation mix, missing identity key,
  invalid token).

### 5. Node/gateway integration

Coordinator uses `Directory`/`NodeTransport` traits unchanged. Mesh client filters manifests
in its shared cache/view to active members and enforces admission on inference; gateway
HTTP/SSE contracts, receipt verification, credits, audit lottery unchanged. Existing
`demo`/local/public modes untouched. Private mesh does not change model manifests or receipts;
receipts remain signed by the worker node id and bind request/output as before.

## Security analysis and residual risks (to be reflected in docs)

Threat mitigations (new):
- Closed admission: signed authority invite bound to invitee, expiring, revocable; every mesh
  directory/inference connection requires a verifiable delegation tied to the authenticated
  QUIC remote id; unauthorized callers rejected before cache mutation/limiter/service; public
  ALPNs not advertised by mesh nodes and mesh ALPNs not accepted by public nodes.
- Stolen-key revocation: mesh authority can revoke `Member(node_id)` or `Invite(nonce)` even
  when the node key is compromised; revocations are permanent, mesh-scoped, signed by the
  authority, verified by every cache/view, gossiped through mesh offers, pinned for the local
  node, and backed by a bounded tombstone floor so remote revocations cannot immediately
  resurrect on the next merge at capacity or let a caller deliver its own revocation and still
  receive a snapshot.
- Invite replay/abuse: invite expires, is bound to one invitee identity, has 16-byte random
  nonce for revocation/canonicalization; tampered/foreign/wrong-mesh/expired/future invites
  and delegations fail verification; delegation proof binds the delegate endpoint id and is
  useless without that endpoint key over QUIC; cross-mesh requests/records rejected; pinned
  self invite nonce cannot be replaced in the local cache.
- Cross-mesh/public isolation: separate ALPNs, separate `MeshDirectoryCache` keyed by mesh
  id, whole-view mesh mismatch rejection, mesh revocations never in public `DirectoryView`,
  mesh client never falls back to public directory/inference; public cache/behavior untouched.
- Hostile frames/caches: 8 KiB auth / 256 KiB directory caps, 64/64 wire counts, structural
  validation before decode/alloc, bounded member/revocation/tombstone caches with pinned self
  slots, canonical tie-breaks, same-merge anti-resurrection from merge outcome, per-record
  ignore of invalid offers, frame-bounded packing with required own member first, sanitized
  RemoteError, per-invitee mesh limiter across delegated endpoints.
- Runtime membership loss: invite expiry and authority revocation checked at every mesh
  directory/inference admission and before service; own member refresh uses the pinned slot;
  revoked/expired server stops serving own member and rejects inference; revoked/expired
  client refuses directory queries and inference; CLI shares cache between server/client so
  an observation by either applies to both immediately.

Residuals/deferrals (honest):
- Single mesh per node/client process; no multi-mesh membership/routing.
- Invite is identity-bound reusable capability (not globally one-time-use); invitee key can
  mint delegations to any delegate id while invite valid; authority revocation/invite expiry
  bounds it. Issuing a new invite does not cancel the old nonce until expiry or explicit
  revocation. No invite consumption ledger.
- Authority key is a single trust root (no rotation/threshold/transparency); compromise
  admits/revokes within that mesh; mesh id changes with authority key. Authority/worker keys
  are TNID files; OS keystore/device binding M6.
- In-memory mesh caches/revocation records/tombstones/freshness state per process; restart
  forgets until re-seed/gossip; bounded cache crowding/pruning-floor residual like M4-D-1
  (pinned self slots protect local fail-closed; tombstones local-only and not gossiped).
  Specifically: valid authority revocations beyond 64 stored remote records + 64 tombstone
  subjects are not remembered after the offering merge; crowding requires genuine
  authority-signed revocations (members cannot mint them) and bounded cache capacity remains
  a documented limit until persistence/larger bounded store in M6. Standalone
  `IrohClient::bind_mesh` + `IrohNode::start_mesh` without shared `MeshCacheHandle` have
  independent caches and enforce only observations each has received/been offered; CLI uses
  shared handle, embedders should do the same for in-process consistency.
- Revocation only affects nodes that receive it; no push/offline delivery; isolated revoked
  node can keep running locally; peers with revocation deny it and drop it. Gossip no dial
  addresses, no full eclipse/Sybil resistance; invites/tokens/tickets distributed out-of-band.
- Invites have max 30-day TTL and no automatic renewal; expired membership fails closed until
  new invite issued.
- Mesh admission doesn't hide connection metadata from relays; not anonymity.
- No rate limiting/connection caps/abort budgets for mesh auth/directory/inference beyond
  timeouts/frame caps/in-flight caps; per-peer mesh limiter keys on invitee identity so
  ephemeral delegates cannot evade it, but a compromised invitee key can still use many
  endpoints and only the global cap bounds it; persistence and broader abuse controls M4-E/M6.
- Active inference/stream already in progress is not aborted if own invite expires/revoked
  mid-request (same class as public M4-D-1 self-revocation mid-stream; next request fails
  closed). Inference admission checks invite validity+revocation, not manifest expiry;
  directory membership requires both valid.
- Public M4-D-1 nodes do not understand mesh; mesh nodes are not publicly discoverable; a
  node cannot serve public and private meshes simultaneously.
- Additive `NetError::InvalidMesh`/`IrohError::Mesh` variants are source-compatible for
  in-repo exhaustive matches updated here but semver-breaking for downstream exhaustive
  matches; public wire/frame/ALPN contracts unchanged.

## Builder-check resolutions (recorded)

- **H1 full revocation cache bypass**: added bounded tombstone floor
  (`MAX_MESH_REVOCATION_TOMBSTONES = 64`, checked by `is_revoked`/`observe_member`) and
  `MeshMergeOutcome.revoked_subjects` so valid capacity-rejected revocations are honored in
  the offering merge and callers delivering their own revocation are denied even when both
  caps are full; corrected residuals to state the exact 64 stored + 64 tombstone limit and
  that crowding requires genuine authority-signed revocations.
- **M2 server/client caches independent**: added opaque shared `MeshCacheHandle`,
  `IrohNode::mesh_cache_handle`, and `IrohClient::bind_mesh_with_cache`; CLI shares the cache
  so observations apply immediately to both; standalone separate-cache semantics documented.
- **M3 CLI validation order / mesh without `--identity-key`**: mesh serve requires an
  existing `--identity-key` (clap/manual preflight), validates tokens before touching/loading
  the key, never creates keys in mesh mode, and separates invitee/own-revoked help.
- **M4 pinned self invite overwrite**: pinned node only accepts a member with the pinned
  invite nonce (`MeshError::PinnedInviteMismatch`); directory own-member check uses
  `pinned_member_active(now)`; remote invite rotation remains valid until explicit
  revocation/expiry.
- **L1**: inference admission = invite valid + not revoked (not manifest expiry); directory
  membership requires active pinned member (invite+manifest).
- **L2**: accessor methods and explicit `.invite` field paths; delegation sign verifies
  authority signature without time; `pack_mesh_view` selector/duplicate semantics fixed;
  wire validation explicitly covers delegation proof + per-record structure for both auth and
  sync messages; offers mesh mismatch is checked before caller admission and returns
  `InvalidRequest("mesh id mismatch")` (reachable on the wire for structurally valid
  foreign-mesh requests); `merge_view` and directory handler skip `PinnedInviteMismatch`
  per-record without failing the merge; inference read/decode failures before a request id
  closes like the public path, while decoded-request denials return a terminal error with
  `Some(request_id)`; CLI `--mesh-invite` clap requires only `--p2p` so manual identity-key
  preflight provides dedicated help.
- **L3**: old invites remain valid until expiry or explicit `mesh revoke --invite-id`; CLI
  invite hint and docs updated.
- **L4**: pin self precedes observing initial revocations in both server/client; initial list
  is validated/canonicalized with duplicates/losers accepted and >64 distinct subjects rejected.
- **L5**: `IrohError::Mesh` kept for library/startup errors with actionable CLI help plus
  dedicated CLI preflight errors for known operator mistakes; `add_mesh_revocation` in public
  mode returns `IrohError::Mesh("client is not configured for a mesh")`.
- **L6**: mesh inference reads auth + bounded request before denying, writes structured
  terminal error with request id, then skips limiter/service; avoids write/flow-control race.
- **L7**: mesh limiter key is invitee `NodeId`; residual for compromised invitee documented.
- **L8**: schema-1 variant/field order frozen; canonical earliest revocation reason retained
  and documented.
- **L9**: root/module re-export locations specified; `CliError::from_iroh` exhaustive arm;
  crate-private framing parameterization preserves public directory APIs/tests.
- **L10**: "future" wording means beyond 5-minute skew; matches `verify_at`.

## Tests and gates summary

- Gates before each commit: `cargo fmt --all -- --check`, clippy workspace `-D warnings`,
  workspace tests, rustdoc `-D warnings`; env-gated real tests; CLI public + mesh smoke;
  subagent review of each commit group (net, iroh, cli, docs) before commit; builder check of
  this spec completed before plan.
- New test suites: net mesh unit tests; iroh mesh codec/packing unit tests; iroh transport
  mesh integration tests (localhost QUIC offline direct, no external network); CLI mesh/id
  unit+integration tests; optional env-gated real llama over mesh test; multi-process mesh CLI
  smoke.

## Open questions / left to the builder

Internal module/function naming (beyond specified public re-exports/types), exact error
strings except where fixed above, helper factoring (e.g. shared peer query loop/framing), and
test helper layout may be refined as long as public behavior, wire formats, limits,
admission/fail-closed semantics, cross-mesh/public isolation, pinning, bounds, and
compatibility invariants above are preserved.
