# Protocol (M6-B)

## Canonical encoding

All signed or transmitted structs use `serde` + `postcard` (`tensornet_core::codec`):

- struct fields are encoded in declaration order (no map ordering ambiguity);
- every signed structure carries an explicit schema version;
- `decode` rejects trailing bytes (`CoreError::TrailingBytes`) and truncated input;
- `RequestId` is validated at construction **and on deserialization**: 1..=128 ASCII bytes. A
  decoded id can never be empty, overlong, or non-ASCII.

## Message and request limits

Shared validation in `tensornet-core`:

- message rules are enforced at the gateway, coordinator, worker, engine, and wire layers;
- the model id is validated at the gateway, coordinator, worker, node/GGUF manifests, and wire;
- request token ranges are rejected by wire v2 and engine checks and capped by the gateway
  (`max_tokens` `1..=256`); the coordinator rejects `max_tokens == 0` and pre-authorizes
  `max_tokens * layers` against available credits.

| Rule | Limit |
|---|---|
| Messages per request | `1..=64` |
| Role | `1..=64` ASCII bytes, not blank |
| Content per message | not blank, `<= 256 KiB` |
| Total content across messages | `<= 1 MiB` |
| Model id | `1..=64` ASCII bytes of `[A-Za-z0-9._-]` |
| Request `max_tokens` (wire) | `1..=1_048_576` (gateway still caps clients at 256) |
| Request `context_tokens` (wire) | `1..=16_777_216` |

## Objects

### `ChatMessage`

`{ role: String, content: String }`. The message list is validated at the gateway,
coordinator, worker, and engine boundaries (`tensornet_core::validate_messages`). Requests
carry `messages` (not a single prompt string), so llama.cpp applies the model's chat template
exactly as the reference CLI does.

### `ReceiptBody` (schema `1`)

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `RECEIPT_SCHEMA_V1 = 1` |
| `request_id` | `RequestId` | binds the receipt to one coordinator request |
| `chunk` | `u32` | 0-based position in the receipt chain |
| `layer_lo`, `layer_hi` | `u32` | half-open layer range covered by this stage |
| `model_digest` | `[u8; 32]` | `ModelProfile.digest`: BLAKE3 of the GGUF file bytes (llama.cpp engine) or the synthetic mock domain digest |
| `engine_digest` | `[u8; 32]` | digest of the engine binary + configuration (see below) |
| `input_digest` | `[u8; 32]` | `messages_digest(messages)`: BLAKE3 of domain `tensornet.messages.v1` followed by `postcard(messages)` |
| `output_digest` | `[u8; 32]` | `BLAKE3(output_text_utf8_bytes)` |
| `accepted_tokens` | `u32` | output tokens the worker claims were produced |
| `nonce` | `[u8; 16]` | fresh OS randomness per receipt |
| `issued_unix_ms` | `u64` | worker clock at signing |

### Digest definitions

- **Input digest**: `tensornet_crypto::messages_digest(&messages)` — canonical postcard of the
  message list (roles, contents, order) under the `tensornet.messages.v1` domain. Changing a
  role, content, or message order changes the digest.
- **Output digest**: `BLAKE3(output.as_bytes())` with no domain prefix.
- **Model digest**:
  - `LlamaServerEngine`: `BLAKE3(GGUF file bytes)` computed by the scanner while pinning
    `ModelManifest`; also carried in `ModelProfile.digest` and `x_tensornet`.
  - `MockEngine`: `digest_domain("tensornet.mock-model.v1", b"mock-tiny")`.
- **Engine digest**:
  - `LlamaServerEngine`:
    `BLAKE3("tensornet.engine.llama.v1" || "llama-server|<hex blake3(llama-server binary)>|ctx=<ctx_size>|threads=<threads>")`.
    The binary is canonicalized before hashing.
  - `MockEngine`: `digest_domain("tensornet.mock-engine.v1", b"mock-engine")`.

### `SignedReceipt`

`ReceiptBody` + `signer: NodeId` + `signature: Vec<u8>` (64-byte Ed25519 signature; length is
validated on every verification).

Signature message: `b"tensornet.receipt.v1" || postcard(ReceiptBody)`. Ed25519 signatures are
deterministic, so re-signing the same body yields identical bytes.

### `ModelManifest` (format `1`)

Local JSON/Serde manifest produced by `tensornet_llama::ModelManifest` (`snake_case` field
names):

| Field | Type | Meaning |
|---|---|---|
| `format` | `u16` | `1` |
| `id` | `String` | 1..=64 ASCII bytes of `[A-Za-z0-9._-]`; derived from file name unless overridden |
| `file_name` | `String` | base file name only (1..=255 bytes, no separators/control characters) |
| `digest` | `[u8; 32]` (JSON array) | BLAKE3 of the GGUF file bytes |
| `size_bytes` | `u64` | file length at scan time (1..=512 GiB) |
| `architecture` | `String` | GGUF `general.architecture` (bounded ASCII) |
| `layers` | `u32` | `<arch>.block_count`, `1..=4096` |
| `weights_mb` | `u64` | `ceil(size_bytes / 1 MiB)`, at least 1 |
| `kv_kb_per_token` | `u64` | `ceil(sum_layers(kv_heads * (key_len + value_len) * 2 bytes) / 1024)`, at least 1 |

`ModelManifest::profile()` lowers this to `ModelProfile { id, digest, layers, weights_mb,
kv_kb_per_token }` for placement and receipts. `verify_file` re-scans the file and rejects any
size, digest, or metadata mismatch. Model artifact distribution over the network is M6 work
(signed node manifests and revocations are exchanged via directory v2 snapshot sync and
legacy v1 bootstrap in M4-D-1).

### `NodeManifest` (schema `1`) and `SignedNodeManifest`

What a worker advertises to the directory:

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `MANIFEST_SCHEMA_V1 = 1` |
| `node_id` | `NodeId` | Ed25519 public key of the advertising node (also the signer) |
| `device` | `DeviceProfile` | memory/device class; `memory_mb > 0`, `reserve_mb < memory_mb` |
| `models` | `Vec<ModelProfile>` | at least one; unique valid model ids; positive layers/weights/KV |
| `engine_digest` | `[u8; 32]` | engine digest bound in receipts |
| `issued_unix_ms` | `u64` | positive issue time |
| `expires_unix_ms` | `u64` | must be after issue; TTL `<= MAX_MANIFEST_TTL_MS` |

`SignedNodeManifest = { manifest: NodeManifest, signature: Vec<u8> }`, signature =
`Ed25519(signer = manifest.node_id, "tensornet.manifest.v1" || postcard(NodeManifest))`.
`SignedNodeManifest::sign` requires the signing identity to equal `manifest.node_id` and
validates the body first. `verify_at(now_unix_ms)` checks structure, validity window, and a
64-byte signature:

- `now_unix_ms <= expires_unix_ms` (else `Expired`);
- `issued_unix_ms <= now_unix_ms + 5 min` (else `NotYetValid`; tolerates clock skew);
- maximum TTL 7 days; default TTL 24 hours.

`LocalNetwork::register` verifies the manifest at current time before inserting it;
`LocalNetwork::refresh_manifest` verifies a freshly signed manifest for an already registered
`node_id` and replaces the stored one (the local swarm renews every 12 hours, half the default
TTL, while alive). The coordinator independently verifies every manifest and revocation
returned by `Directory::directory_view` at current time and
**ignores invalid/tampered/expired/future-dated entries and manifests for validly revoked
nodes** before model selection, placement, or digest-conflict checks, so a malicious directory
cannot inject nodes, resurrect revoked nodes, or poison conflict checks.

### Revocations (`schema 1`) and `SignedRevocation` (M4-D-1)

A self-revocation permanently retires a node identity independently of manifest TTLs:

| Field | Type | Meaning |
|---|---|---|
| `schema` | `u16` | `REVOCATION_SCHEMA_V1 = 1` |
| `node_id` | `NodeId` | Ed25519 public key being revoked (also the signer) |
| `issued_unix_ms` | `u64` | positive issue time; future-dated beyond 5 min skew is rejected |
| `reason` | enum | `retired`, `compromised`, or `superseded` |

`SignedRevocation = { revocation: Revocation, signature: Vec<u8> }`; signature =
`Ed25519(signer = revocation.node_id, "tensornet.revocation.v1" || postcard(Revocation))`
(64 bytes). Only self-revocations are accepted for this public record (`sign` requires
`node_id == identity.node_id()`); private-mesh authority revocations are separate M4-D-2
mesh records below and never enter public `DirectoryView`.
`verify_at(now_unix_ms)` validates schema/issued, rejects `issued > now + 5 min`, and verifies
the 64-byte signature. Revocations do not expire.

Canonical directory state keeps one revocation per node, chosen as the lexicographically
smallest `(issued_unix_ms, signature)` record, so merging is order-independent. Any valid
revocation permanently blocks the node within a cache: its manifest is removed and later
manifest observations return `Revoked`. A copyable token is
`tensornet-revoke-v1:` + lowercase hex of `postcard(SignedRevocation)`, max 4 KiB; token
decoding validates structure and signature length only, while signature/time verification
happens at token use (`serve --revocation`, `IrohClient::add_revocation`,
`IrohNode::start_with_revocations`, and directory/cache ingestion).

### Identity key file (`TNID`, version `1`)

Local binary file for a node's Ed25519 seed (38 bytes exact):

| Offset | Size | Value |
|---|---|---|
| 0 | 4 | magic `TNID` |
| 4 | 2 | format version `1`, `u16` big-endian |
| 6 | 32 | Ed25519 seed |

Loading requires a regular file (no symlink; opened with `O_NOFOLLOW | O_NONBLOCK` and
device/inode re-checked against `lstat`), owned by the effective user, with no group/other
permission bits (`0600`), inside a parent directory owned by the effective user and not
group/other writable. Creation writes a temp file in the same private directory with mode
`0600`, `fsync`s it, publishes it with an atomic `hard_link` (never overwriting an existing
file), and removes the temp name on every path. `load_or_create` converges on the winner's key
if a concurrent creator wins the race. Seeds never appear in errors or `Debug` output.

For transport binding, `load_or_create_node_key`/`generate_node_key` return
`NodeKey { identity, transport_secret }`: `TransportSecret` wraps the same seed in a
`zeroize::Zeroizing` buffer with a redacted `Debug`, and is converted by the transport to an
iroh `SecretKey`. Local seed/file buffers are also `Zeroizing`. `Identity` itself still never
exposes its seed. Because iroh and TensorNet both use Ed25519 with the same derivation,
`EndpointId` bytes equal `NodeId` bytes.

## Wire contract v2 (`tensornet_net::wire`)

One frame on a byte stream (all integers big-endian):

```
[u32 frame_len][u16 version = 2][postcard(WireBody)]
```

`frame_len` counts the version header plus postcard body, must be in `2..=MAX_FRAME_BYTES`
(4 MiB), excluding the 4-byte length prefix. Limits: output `<= 2 MiB`, stream delta
`<= 64 KiB`, remote error message `1..=4096` bytes and free of control characters.

`WireBody` variants:

- `Request(InferRequest)`
- `Response(Box<InferResponse>)` (boxed to keep the enum small)
- `Error(RemoteError { request_id: Option<RequestId>, code, message })` with `RemoteErrorCode`
  in `{invalid_request, model_not_offered, generation_failed, overloaded, handler_failed,
  internal_error}`; `RemoteError::new` replaces control characters with spaces, trims, falls
  back to the code label when empty, and truncates on a UTF-8 char boundary.
- `StreamChunk(StreamChunk { request_id, delta })` — incremental text delta; the terminal
  frame for a streaming request is always `Response` or `Error`. M4-C carries these frames on
  `tensornet.infer.stream.v1` (wire v2 schema and non-streaming ALPN are unchanged).

Validation on both encode and decode: version == 2; every embedded `RequestId` valid; request
model id, messages, `max_tokens`, `context_tokens` within limits; response output and chunk
delta sizes; remote error message rules. `decode_frame` checks prefix length against the
complete buffer and `MAX_FRAME_BYTES` before decoding; an unsupported version is rejected
before body decode; postcard trailing bytes are rejected. `read_frame`/`write_frame` operate on
any `AsyncRead`/`AsyncWrite`; `read_frame` returns `Ok(None)` on clean EOF before the first
byte, rejects zero/oversized declared lengths **before allocating**, and returns
`UnexpectedEof` for partial prefixes/bodies. Transports (M4-B) own per-operation timeouts and
must bound every read/write.

`LocalNetwork::infer` routes loopback calls through this framed contract: request frame →
handler → response frame, or an `Error` frame for handler failures. Handler
`NetError::Handler(message)` becomes `RemoteErrorCode::HandlerFailed`, other handler errors
become `Internal`, and the caller receives `NetError::Remote(RemoteError)`.

`LocalNetwork::infer_stream` uses the same request/response framing and additionally
round-trips every delta through a `WireBody::StreamChunk` frame (`encode_frame` +
`decode_frame`, proving chunk bounds) before forwarding it. Deltas larger than
`MAX_CHUNK_BYTES` (64 KiB) are split on UTF-8 boundaries; the default
`NodeService`/`NodeTransport` `infer_stream` implementations also split the full output so
fallback streaming is legal for any output up to `MAX_OUTPUT_BYTES`. Caller disconnect maps
to `NetError::Transport("stream consumer disconnected")`.

### Mesh invitations, authority revocations, delegations and membership (M4-D-2)

Private meshes use a separate, mesh-scoped record family in `tensornet-net::mesh`. `MeshId`
is the 32-byte authority Ed25519 public key, equal to the authority's `NodeId` (hex `Display`);
the authority key signs invites and revocations. Public manifest/revocation formats are
unchanged and never carry mesh fields.

| Record | Schema/domain | Fields / rules |
|---|---|---|
| `MeshInvite`, `SignedMeshInvite` | schema 1, `tensornet.mesh.invite.v1` | `{ schema, mesh_id, invitee: NodeId, issued_unix_ms, expires_unix_ms, nonce: [u8; 16] }`; `issued > 0`, `expires > issued`, TTL `<= 30 days`, non-zero nonce; signed by authority `mesh_id`; `verify_at(now)` checks not-future beyond 5 min skew, `now <= expires` (expired when `now > expires`), 64-byte signature. Accessors: `mesh_id()`, `invitee()`, `nonce()`, `expires_unix_ms()`. |
| `MeshRevocation`, `SignedMeshRevocation` | schema 1, `tensornet.mesh.revocation.v1` | `{ schema, mesh_id, subject: MeshRevocationSubject, issued_unix_ms, reason }`; subject `Member(NodeId)` (frozen variant 0) or `Invite([u8; 16])` (frozen variant 1, non-zero nonce); permanent; 5 min future-skew + 64-byte authority signature. Schema-1 variant/field order is token/wire format; canonical earliest `(issued_unix_ms, signature)` per subject keeps the earliest reason (operators revoke once with the desired reason). |
| `MeshDelegation` | `tensornet.mesh.delegate.v1` | `{ invite: SignedMeshInvite, delegate: NodeId, proof: Vec<u8> }`; `sign(invitee, invite, delegate)` requires invitee == invite invitee and a valid authority-signed invite; proof = 64-byte Ed25519 by invitee over the `tensornet.mesh.delegate.v1` domain concatenated with `postcard(SignedMeshInvite)` and `delegate.as_bytes()`; `verify_at(now)` verifies embedded invite at now and proof. Handlers require `delegate == connection.remote_id()`, mesh match and no caller revocation. |
| `MeshMember` | — | `{ invite: SignedMeshInvite, manifest: SignedNodeManifest }`; `verify_at(mesh_id, now)` requires invite mesh == expected, invite valid at now, `invite.invitee() == manifest.node_id`, manifest valid at now. |
| `MeshDirectoryView` | — | `{ mesh_id, members: Vec<MeshMember>, revocations: Vec<SignedMeshRevocation> }`; caps 64/64; `validate_structure()` checks schema/caps/signature lengths (64-byte invite/manifest/revocation), all records mesh id == view mesh id, invitee == manifest node, structural validation (no crypto/time); `verified_members_at(now)` verifies revocations first then members (invalid/wrong-mesh/revoked dropped per record); `verified_manifests_at(now)` maps valid members to manifests. |

`canonicalize_mesh_revocations(revocations, mesh_id, now)` verifies every input at `now` and
same mesh (invalid/wrong-mesh/future is an error), allows raw duplicates and canonical losers,
keeps the smallest `(issued_unix_ms, signature)` per subject, rejects more than 64 distinct
subjects, and returns subject-sorted records.

`MeshDirectoryCache` is single-mesh and bounded:
- `pin_self(node_id, invite_nonce)` (first-wins) reserves the pinned own member slot, restricts
  accepted members for that node to the pinned invite nonce (`PinnedInviteMismatch` otherwise),
  and lets `Member(node_id)`/`Invite(invite_nonce)` revocations bypass capacity.
- Members: at most 64 remote members + 1 pinned own member. `observe_member(member, now)`
  verifies membership at the cache mesh; revoked member node/invite -> `Revoked`; identical
  `Unchanged`; lower manifest `issued_unix_ms` `Stale`; higher `Updated`; equal manifest issue
  keeps the smaller `(manifest.signature, invite.signature)` tuple (`Updated`/`Stale`);
  new remote member at capacity prunes expired/invalid remote members (never the pinned own
  member) before `CapacityReached`.
- Revocations: at most 64 remote full records + pinned self-subject records (max 66 stored)
  + up to 64 local tombstone subjects (`MAX_MESH_REVOCATION_TOMBSTONES`). `observe_revocation`
  verifies mesh id, time, authority signature; keeps canonical smallest `(issued_unix_ms,
  signature)` per subject; accepting/updating/observing-valid removes the matching member
  (`Member(node)` with that node id, `Invite(nonce)` with that invite nonce). A new remote
  subject at capacity still removes affected members, stores a tombstone subject when the
  tombstone floor has room, returns `CapacityReached` without storing a full record, and
  cannot resurrect that member on later merges while tombstoned; if the tombstone floor is also
  full, only the current merge outcome remembers the subject. Tombstones have no full record
  and are not included in wire snapshots; pinned self-subject revocations always become stored
  records.
- `merge_view(view, now) -> Result<MeshMergeOutcome, MeshError>`: wrong `view.mesh_id` returns
  `MeshIdMismatch` before any mutation; otherwise revocations first then members, skipping every
  per-record rejection (including pinned mismatch). `MeshMergeOutcome.revoked_subjects()`
  contains every valid revocation subject observed in the view (stored, canonical-loser,
  tombstoned, or capacity-rejected) with `revokes_member(node, invite_nonce)`; members in the
  same view whose node/invite is revoked by the outcome/cache/tombstones are skipped
  (same-merge anti-resurrection even at full tombstone floor).
- Views: `members_at(now)`/`manifests_at(now)` return valid non-revoked entries sorted by
  `NodeId`; `revocations()` returns stored full records sorted by subject;
  `directory_view_at(now)` returns a `MeshDirectoryView`; `is_revoked(node, invite_nonce)` checks stored records
  + tombstones; `is_active_member(node, now)` and `pinned_member_active(now)` drive admission/
  serving; `member_count`, `revocation_count`, `tombstone_count` expose bounds for tests.

Mesh tokens are `tensornet-mesh-invite-v1:` + lowercase hex of `postcard(SignedMeshInvite)`
and `tensornet-mesh-revoke-v1:` + lowercase hex of `postcard(SignedMeshRevocation)`, each max
4 KiB. Token decoders validate prefix/hex/payload structure and 64-byte signature length only;
signature and time verification happen at use sites (`serve --mesh-invite`, startup helpers,
`verify_at`).

## P2P transport (iroh/QUIC, M4-B/M4-C/M4-D-1/M4-D-2)

### ALPNs and identity binding

Legacy single-RPC-per-connection ALPNs (wired to the unchanged M4-E-1 handlers):

- `tensornet.infer.v2` (`ALPN_INFERENCE`) — non-streaming inference wire v2 frames (`Request`,
  `Response`, `Error`; stream chunks are rejected as unexpected here).
- `tensornet.infer.stream.v1` (`ALPN_INFERENCE_STREAM`) — streaming inference wire v2 frames
  (M4-C): one `Request`, zero or more `StreamChunk`s, then exactly one terminal `Response` or
  `Error`.
- `tensornet.directory.v1` (`ALPN_DIRECTORY`) — legacy directory protocol v1 frames
  (own-manifest request/response), kept for M4-B/M4-C peers; v1 directory has no mux ALPN.
- `tensornet.directory.v2` (`ALPN_DIRECTORY_V2`) — directory protocol v2 frames (M4-D-1):
  bounded manifest + revocation snapshot sync (`DirectoryMessageV2`).
- `tensornet.directory.mesh.v1` (`ALPN_DIRECTORY_MESH`) — private-mesh directory sync frames
  (`MeshDirectoryMessage`, version 1, 256 KiB cap, delegation + mesh view).
- `tensornet.infer.mesh.v1` (`ALPN_INFERENCE_MESH`) — private-mesh non-streaming inference: one
  `MeshAuth` preamble frame (max 8 KiB) followed by the unchanged wire-v2 request/response
  frames.
- `tensornet.infer.stream.mesh.v1` (`ALPN_INFERENCE_STREAM_MESH`) — private-mesh streaming
  inference: one `MeshAuth` preamble frame followed by wire-v2 streaming request/chunks/terminal
  frames.

Multiplex capability ALPNs carry many concurrent bidirectional streams per connection. The six
M4-E-2 mux ALPNs carry the **same M4 wire/mesh frames**; the M5-A public-only shard mux ALPN
carries its own versioned shard RPC frames:

- `tensornet.directory.v2.mux` (`ALPN_DIRECTORY_MUX`) — directory v2 frames.
- `tensornet.infer.v2.mux` (`ALPN_INFERENCE_MUX`) — non-streaming inference wire v2 frames.
- `tensornet.infer.stream.v1.mux` (`ALPN_INFERENCE_STREAM_MUX`) — streaming inference wire v2
  frames.
- `tensornet.shard.v1.mux` (`ALPN_SHARD_MUX`) — public-only layer-shard RPC frames (M5-A; mesh
  nodes never advertise or accept it).
- `tensornet.directory.mesh.v1.mux` (`ALPN_DIRECTORY_MESH_MUX`) — mesh directory frames.
- `tensornet.infer.mesh.v1.mux` (`ALPN_INFERENCE_MESH_MUX`) — mesh `MeshAuth` + non-streaming
  wire v2 frames, per stream.
- `tensornet.infer.stream.mesh.v1.mux` (`ALPN_INFERENCE_STREAM_MESH_MUX`) — mesh `MeshAuth` +
  streaming wire v2 frames, per stream.

Public nodes advertise eight public ALPNs (four public mux incl. shard + four legacy); private-mesh
nodes advertise the six mesh ALPNs (three mesh mux + three legacy mesh); no public ALPN is
accepted by a mesh node and vice versa (mesh mode never falls back to public ALPNs). The ALPN
is the capability negotiation: there is no wire flag or banner, so old clients keep selecting
legacy ALPNs and new clients fall back unpooled to legacy ALPNs when the initial mux ALPN
connect is rejected.

The QUIC/TLS endpoint key is the node's Ed25519 identity (`EndpointId` bytes == `NodeId`).
On the server, `IrohNode::start` requires the manifest source to return at least one currently
valid manifest whose `node_id` equals the endpoint id; mismatch fails startup. Clients do not
need a TensorNet identity for the transport endpoint (CLI uses a fresh iroh key) because
receipts carry their own TensorNet client identity.

### Directory protocols v1 (legacy) and v2 (gossip)

Both versions use the same framing on the stream (v2 sets the version header to `2` and uses
`DirectoryMessageV2`):

```
[u32 frame_len, big-endian][u16 version, big-endian][postcard(message)]
```

`frame_len` counts version + body and must be in `2..=262144` bytes (256 KiB), checked before
allocation. Read helpers return `Ok(None)` on clean EOF, reject zero/oversized lengths before
allocating, return `UnexpectedEof` on partial prefix/body, and reject trailing
bytes/unsupported versions using the shared `WireError` shape. A v1 decoder rejects v2 frames
and vice versa (`UnsupportedVersion`).

#### Directory protocol v1 (legacy)

Messages:

- `ManifestRequest` (unit)
- `ManifestResponse(Vec<SignedNodeManifest>)` — at most 64 manifests; each must pass
  `NodeManifest::validate()` and carry a 64-byte signature. Signature and validity-time checks
  (`verify_at(now)`) are done by the handlers.
- `Error(RemoteError)` — same sanitized/truncated remote error as wire v2.

Client rules (`IrohClient::manifests`/`directory_view`):

- query every registered peer (`bootstraps` + `add_peer`) concurrently, one connection and one
  request/response per peer; try `tensornet.directory.v2` first and fall back to v1 only when
  the v2 connect fails (e.g. an old peer rejects the ALPN), never on a v2 protocol/remote
  error;
- per query: `connect_timeout` for connect, `manifest_timeout` for the stream exchange;
- once at least one bootstrap has answered, wait at most `straggler_grace` (default 1.5 s,
  WAN-safe for a local fast self-bootstrap followed by a remote peer) for stragglers before
  returning; every directory query is additionally bounded by `directory_timeout` (default
  6 s);
- v1 fallback requires at least one valid own manifest from the bootstrap (else that bootstrap
  fails), fails that bootstrap if its identity is already locally revoked, ignores invalid
  extras, and merges accepted manifests into the persistent client cache;
- v2 responses must contain the responder's own valid manifest **or** own valid revocation
  (else that bootstrap fails); every record is verified individually and merged into the
  cache (revocations before manifests); invalid/stale/revoked/capacity-limited records are
  ignored;
- if no bootstrap succeeds return `NetError::Transport` summarizing the failures; an
  unreachable/failing bootstrap is skipped when another succeeds; on success the client
  returns its cache's valid, non-revoked manifests (plus revocations for `directory_view`).

Server rules (`IrohNode` directory handlers): one stream per connection under `io_timeout`;
decode/IO failures close that connection; wrong message kinds get `Error(InvalidRequest)`
(`"expected a manifest request"` for v1, `"expected a directory sync request"` for v2). The v1
handler refreshes own manifests from `ManifestSource`, updates the cache, returns a
frame-bounded `ManifestResponse` of cached non-revoked manifests including its own manifest,
and returns `Error(Internal, "node identity is revoked")` once its own identity is revoked.
The v2 handler is described below.

#### Directory protocol v2 (`tensornet.directory.v2`, M4-D-1)

Messages (`DirectoryMessageV2`):

- `SyncRequest(DirectoryView)` — requester's offered cached view
  `{ manifests: Vec<SignedNodeManifest>, revocations: Vec<SignedRevocation> }`;
- `SyncResponse(DirectoryView)` — responder's snapshot, which must include its own valid
  manifest or its own valid revocation;
- `Error(RemoteError)` — same sanitized/truncated remote error as wire v2.

Validation on encode and decode (both view payloads): manifests `<= 64`, revocations `<= 64`,
every manifest/revocation passes structural validation and carries a 64-byte signature, error
messages obey `RemoteError` rules. Signature and validity-time checks run in the handlers at
`now`. Frame cap remains 256 KiB; before sending, `pack_directory_view` builds a message that
fits: when a required own node is supplied, its manifest and/or revocation are inserted first
and must fit; remaining revocations are considered before remaining manifests; any optional
record that would overflow is skipped. `DirectoryCache` snapshots are sorted by `NodeId`
ascending, so the packed output is deterministic.

Cache/freshness rules (`DirectoryCache` in `tensornet-net::directory`):

- manifests: verify at `now`; a revoked node yields `Revoked`; identical record `Unchanged`;
  lower `issued_unix_ms` `Stale`; higher `issued_unix_ms` replaces (`Updated`); equal
  `issued_unix_ms` with different signature keeps the lexicographically smaller signature so
  both insertion orders converge; a new remote node is `Accepted` up to 64 remote entries,
  pruning expired remote manifests (`expires_unix_ms < now`) before returning
  `CapacityReached`;
- revocations: verify at `now`; keep one canonical record per node (smallest
  `(issued_unix_ms, signature)`); accepting/updating removes the node's cached manifest; a
  new remote subject at 64 entries returns `CapacityReached` (existing records preserved; a
  cached manifest for the subject is still removed) and is not stored;
- pinning: a cache may pin one local node id (`pin_node`; first pin wins; `IrohNode` pins its
  own id) whose own valid manifest and revocation are always retained outside the 64-remote
  caps, so a full remote cache can neither evict a refreshed own manifest nor defeat runtime
  self-revocation; `pack_directory_view` still limits every wire view to 64 manifests and 64
  revocations with the required own record first;
- `merge_records(view, now)` applies revocations before manifests and remembers valid
  revocations that were not stored because of capacity so a manifest in the same view cannot
  resurrect that node in the same merge (long-term resurrection after the merge is a
  documented bounded-cache residual);
- `manifests_at(now)` returns valid, non-revoked manifests sorted by `NodeId`; `revocations()`
  returns cached revocations sorted by `NodeId`;
  `DirectoryView::verified_manifests_at(now)` independently verifies revocations then
  manifests and drops manifests whose node is validly revoked.

Server v2 flow: decode/read `SyncRequest(offers)` under `io_timeout`; lock the node's
`DirectoryCache` briefly and merge offers (revocations before manifests); refresh own
manifests from `ManifestSource` under `io_timeout` (source errors → `Error(Internal)`),
observe them (ignored if own revoked/stale), snapshot the cache, require own manifest when
not revoked or own revocation when revoked, pack under the frame cap with own node required,
and write `SyncResponse` under `io_timeout`. A valid owner-signed self-revocation for the
running node (seed at startup is rejected, so this arrives through offers) immediately removes
its own manifest: v2 requires and serves its own revocation (no own manifest, while other
cached non-revoked records may still be relayed), v1 returns an error, and inference handlers
reject requests with terminal
`Error(HandlerFailed, "node identity is revoked")` (no streaming chunks) without invoking the
service. Startup (`IrohNode::start_with_revocations`) rejects invalid/future revocations,
more than 64, or any revocation of the node's own identity; `start` delegates with an empty
list. `LocalNetwork::revoke` mirrors the revocation state for loopback directories and rejects
direct `infer`/`infer_stream` to revoked nodes; `IrohClient::add_revocation` verifies/seeds
the client cache (capacity/invalid → `IrohError::Revocation`) and `infer`/`infer_stream`
refuse locally known-revoked targets with `Transport("node identity is revoked")`.

The coordinator consumes `Directory::directory_view()` and filters through
`DirectoryView::verified_manifests_at(now)`, so revoked nodes never reach model selection,
conflict detection, or placement (`ModelNotHosted` if no valid host remains). Old v1 peers
neither serve nor understand revocations; new clients still enforce locally known revocations
against v1 manifests.

### Private-mesh protocol (`tensornet.directory.mesh.v1`, `tensornet.infer*.mesh.v1`, M4-D-2)

Mesh frames use the same length/version envelope with version `1`:
`[u32 frame_len][u16 version = 1][postcard(message)]`. Auth frames (`MeshAuth { delegation }`)
have an 8 KiB cap; directory frames (`MeshDirectoryMessage::{SyncRequest(MeshSyncRequest {
delegation, offers }), SyncResponse(MeshDirectoryView), Error(RemoteError)}`) have a 256 KiB
cap. Decode/encode validation checks the declared length before allocation, version 1,
`MeshDirectoryView::validate_structure` for offers/responses (64/64 caps, 64-byte signatures,
mesh consistency, invitee == manifest node), delegation structure (invite structure, 64-byte
invite signature, 64-byte proof) for `MeshAuth`/`SyncRequest`, `delegation.invite.mesh_id() ==
offers.mesh_id`, and sanitized `RemoteError` rules. Time/signature verification runs in
handlers/cache. `pack_mesh_view(view, required_member, fits)` preserves mesh id, inserts the
first member matching `required_member` first (must fit, error propagates), then revocations,
then remaining members, trimming optional records via the exact message encoder.

Directory server (`IrohNode` mesh mode): read one `MeshDirectoryMessage` under `io_timeout`;
wrong kind -> `Error(InvalidRequest, "expected a mesh directory sync request")`; require own
membership valid at now (`Error(HandlerFailed, "mesh membership is revoked or expired")`);
require `offers.mesh_id == local mesh` (`Error(InvalidRequest, "mesh id mismatch")`) before
caller admission; verify caller delegation (`delegate == connection.remote_id()`, invite
valid/unexpired, invite mesh == local, caller member/invite not revoked; else
`Error(HandlerFailed, "mesh admission denied")`); merge offers (receiving
`MeshMergeOutcome`, per-record rejections skipped); deny caller if outcome or updated cache
revokes caller member/invite; deny own membership if outcome/updated cache revokes self;
refresh own manifests from `ManifestSource` under `io_timeout`, filter own-node manifests,
observe own member with pinned invite, re-check own membership + `pinned_member_active(now)`;
snapshot cache, require own valid member present, pack with required own member, write
`SyncResponse` under `io_timeout`, finish, wait `close_grace`. Unauthorized callers never
mutate the cache; source/manifest/packing failures -> sanitized `Error(Internal, ...)`.

Inference server (non-stream + stream): after accepting the bi-stream, read one `MeshAuth`
frame and one bounded wire-v2 request frame under `io_timeout`; auth/request read/decode/timeout
failures before a request id close the connection like the public path (protocol error / io
timeout). After decoding the request, validate delegation + own membership; any failure writes
exactly one terminal wire-v2 Error with the request id (`RemoteError::new(Some(request_id),
HandlerFailed, "mesh admission denied" | "mesh membership is revoked or expired")`) and
finishes without acquiring a limiter permit or calling the service. Own membership is
re-checked before service in mesh mode. Passing requests use the unchanged wire-v2
request/stream contract, timeouts, receipts and settlement. Mesh per-peer limiter key is the
delegation invitee `NodeId` (multiple ephemeral delegates for one invitee share the cap);
global limiter unchanged. Inference admission checks invite validity + revocation (not
manifest expiry); directory serving requires both invite and manifest valid.

Client (`IrohClient` mesh mode): bind with `MeshClientConfig { delegation,
initial_revocations }`; `delegation.delegate` must equal the client endpoint node id,
delegation verifies at now, initial revocations canonicalize/verify same mesh/cap, cache mesh
id and pinned self must match the invite invitee/nonce (empty private cache is pinned), own
revoked membership is rejected, endpoint advertises mesh ALPNs only. `directory_view`/
`manifests`: require own membership valid at now (invite valid + cache not revoked invitee/
invite nonce; else `Transport("mesh membership is revoked or expired")`); query all peers
concurrently with existing connect/manifest/straggler/directory timeouts; per peer only
`ALPN_DIRECTORY_MESH`, offer packed cache + own delegation, require `SyncResponse` mesh id
match and a valid active member for the bootstrap node id, merge view via cache; after
successes re-check own membership and return `DirectoryView { manifests: active member
manifests, revocations: [] }` (mesh revocations remain in the mesh cache; no public fallback);
0 successes -> transport error. `infer`/`infer_stream`: require own membership valid and target
`is_active_member(target, now)` (else transport error before dialing), connect mesh inference
ALPN, write `MeshAuth` then unchanged wire-v2 request; server errors surface as
`NetError::Remote`. `add_mesh_revocation` verifies/observes into the mesh cache (mesh mode
only; public client returns `IrohError::Mesh`). `MeshCacheHandle` from
`IrohNode::mesh_cache_handle()` + `IrohClient::bind_mesh_with_cache` share one cache between
node and client (CLI), so observations apply to both immediately; startup errors map to
`IrohError::Mesh`.

### Peer, revocation and mesh tokens

A peer ticket is `tensornet-peer-v1:` followed by lowercase hex of `postcard(EndpointAddr)`
(endpoint id + direct IP/relay addresses), max 8 KiB. Decoders validate prefix, hex length,
postcard decoding (trailing bytes rejected) and Ed25519 endpoint id validity. A revocation
token is `tensornet-revoke-v1:` followed by lowercase hex of
`postcard(SignedRevocation)`, max 4 KiB; decoders validate prefix/hex/payload structure and
signature length, and callers verify signature/time at current time. Mesh invite/revocation
tokens are described in the mesh section above (`tensornet-mesh-invite-v1:` /
`tensornet-mesh-revoke-v1:`, max 4 KiB each).

### Inference RPC, timeouts, and limits

**Legacy inference ALPNs:** one RPC = one QUIC connection + one bi-directional stream
(M4-E-2 mux ALPNs multiplex many streams over one pooled connection; see the M4-E-2 section
above). Client writes one
`WireBody::Request`, finishes the send side, reads one frame and requires `WireBody::Response`
with matching `request_id` or maps `WireBody::Error` to `NetError::Remote`; I/O/timeout
failures plus unexpected frames, clean EOF, and request-id mismatch become
`NetError::Transport`, while local validation and non-I/O frame decode errors surface as
`NetError::Wire`.

| Setting | Default | Meaning |
|---|---|---|
| `connect_timeout` | 10 s | client QUIC connect attempt |
| `manifest_timeout` | 15 s | directory RPC after connect |
| `infer_timeout` | 150 s | inference RPC after connect |
| `straggler_grace` | 1.5 s | directory wait for remaining peers after first success |
| `directory_timeout` | 6 s | overall bound for one directory query across peers |
| `io_timeout` | 10 s | server accept/read/write of one frame |
| `request_timeout` | 150 s | server `NodeService::infer` / `infer_stream` call |
| `close_grace` | 2 s | wait for peer close after response |
| `online_timeout` | 15 s | wait for `endpoint.online()` when relays are enabled |
| `max_in_flight_requests` | 8 | global concurrent inference requests |
| `max_in_flight_per_peer` | 2 | concurrent inference requests per remote endpoint id/invitee |
| `max_in_flight_per_ip` | 4 | concurrent inference requests per normalized observed IP |
| `max_connections` | 64 | active protocol connections (global) |
| `max_connections_per_ip` | 32 (16 before M4-E-2) | active protocol connections per normalized observed IP |
| `max_connections_per_key` | 8 | active protocol connections per remote endpoint id |
| `max_directory_in_flight` / `_per_ip` / `_per_peer` | 16 / 8 / 4 | directory concurrency caps |
| `max_mesh_auth_in_flight` / `_per_ip` / `_per_peer` | 16 / 8 / 4 | mesh-auth concurrency caps |
| `max_tracked_rate_keys` | 4096 | bounded keys per rate/abort-budget limiter |

Token-bucket/abort-budget defaults and exact gate order are listed in the M4-E-1 abuse-controls
section below. New M4-E-1 limits live in `IrohServerConfig.abuse` (`AbuseConfig`); existing
inference global/per-peer caps (`max_in_flight_requests`, `max_in_flight_per_peer`) and
timeouts remain top-level `IrohServerConfig` fields.

Server inference flow (M4-E-1): enforce the connection cap; for mesh ALPNs run the pre-auth
mesh-auth gate (concurrency then rate) before stream/auth I/O; accept stream/read the optional
mesh auth frame and request frame under `io_timeout`; wrong frame kinds yield `InvalidRequest`
before any mesh admission crypto/metric; verify mesh admission and existing denial rules
(unchanged messages); then take the inference gate in order **concurrency permit → abort-budget
reservation → rate bucket** (concurrency denial → `Overloaded`, `"too many in-flight
requests"`, no rate/abort tokens consumed; abort denial → `Overloaded`, `"inference abort budget
exhausted"`, no rate token consumed; rate denial → `Overloaded`, `"inference rate limit
exceeded"`, reservation refunded). Run the service under `request_timeout` while selecting on
`connection.closed()`, latching `ClientClosed` / `TimedOut` / `ServiceDone`; map `Ok(Response)`
→ `Response`, `NetError::Handler` → `HandlerFailed`, other errors → `Internal`, timeout →
`GenerationFailed("inference request timed out")`. Write the terminal frame under `io_timeout`,
finish, then release the inference permit and abort reservation (refund unless the request was
aborted/timed out/terminal-write-failed), wait `close_grace`, close. A client close before
service completion drops the service future immediately without a terminal frame. Undecodable/
hostile frames close the connection with an application error code without allocating past
wire limits. Only the connection permit spans `close_grace`.

### Streaming inference RPC (`tensornet.infer.stream.v1`, M4-C)

**Legacy streaming ALPN:** one streaming RPC = one QUIC connection + one bi-directional stream
(same legacy one-RPC-per-connection rule; mux ALPNs multiplex streams over pooled connections).
Frame sequence:

```
client ── Request ──► server
client ◄─ StreamChunk* ── server   (non-empty delta <= 64 KiB, request_id matches)
client ◄─ Response (request_id matches) | Error ── server (terminal)
```

Server rules (`IrohNode` streaming handler, M4-E-1): same connection/pre-auth/read/wrong-kind/
admission/gate sequence as non-streaming (wrong frame kind returns sanitized
`Error(InvalidRequest, "expected an inference request frame")` before mesh admission).
Concurrency/abort/rate rejections emit one terminal `Error(Overloaded, ...)` with no chunks.
Spawn a writer task owning the send stream: it reads deltas from a bounded channel (capacity
64, empty deltas skipped, oversized deltas split to `<= MAX_CHUNK_BYTES`), writes each as
`StreamChunk { request_id, delta }` under `io_timeout`, and stops on connection close or write
failure; a write failure/timeout notifies the handler and returns `None`. The handler boxes
the service future and selects (biased) `connection.closed()` → `ClientClosed`,
writer-failure notification → `WriterFailed`, `timeout_at(request_timeout, service)` →
`TimedOut` or `ServiceDone(result)`, latching the outcome at the select. `ClientClosed` drops
the service future, aborts/awaits the writer, consumes the abort reservation and emits no
terminal frame. `WriterFailed` does the same, increments write-failed, and closes the
connection (`APP_CLOSE_PROTOCOL_ERROR`, "stream write failed") with no terminal frame.
`TimedOut` latches timeout before any writer await/drain, marks the reservation unpaid, and
maps to `GenerationFailed("inference request timed out")`. For `TimedOut`/`ServiceDone`, the
service future is dropped (releasing `delta_tx`), the writer drains remaining chunks and returns
the send stream (`None` → write-failed and close), one terminal frame is written under
`io_timeout` and finished, then the inference permit/reservation are released (refund on
delivered non-timeout terminal; timeout stays unpaid), followed by `close_grace` and close.
Malformed/truncated requests close that connection only.

Client rules (`IrohClient::infer_stream`): connect with `connect_timeout` on
`tensornet.infer.stream.v1`, write one validated `Request`, finish the send side, then read
frames under `infer_timeout`. `StreamChunk`s must match `request_id`, carry non-empty deltas,
keep the cumulative assembled text `<= MAX_OUTPUT_BYTES` (2 MiB), and are forwarded to the
caller's bounded delta channel as they arrive. The terminal `Response` must match
`request_id` and its `output` must equal the concatenation of all received chunks (else
`NetError::Transport("streamed chunks do not match final output")`). `Error` maps to
`NetError::Remote`. Semantic stream violations detected by the client (chunk/response
request-id mismatch, empty chunk delta, cumulative size overflow, assembled-output mismatch),
clean EOF, and unexpected frame kinds map to `NetError::Transport`; frame I/O errors map to
`NetError::Transport` and non-I/O frame decode/validation failures map to `NetError::Wire`,
matching non-streaming inference. Dropping the caller's receiver (`deltas.closed()` or a
failed send) closes the connection and returns `stream consumer disconnected`. An ALPN
rejection from an M4-B peer is an ordinary failed attempt (no silent fallback to
non-streaming `infer`).

Streaming verification, audit and settlement: chunks are forwarded tentatively; the worker signs
the same receipt as non-streaming inference over the complete assembled output and final
token count. After the terminal response arrives the coordinator verifies the final receipt
and then runs the M6-A audit gate before settlement: selected mock/reference completions are
replay-verified before credits move; selected unsupported engines (e.g. llama.cpp) report
`audit_replay: unavailable` and settle without a compute-replay claim; attributed `Mismatch`
rejects without settlement (and slashes the scoped culprit stake), and non-`Mismatch`
audit/trust errors reject without settlement. Streaming audit is raced against consumer
disconnect and rechecked before settlement. Because verification/audit happen at completion,
a worker can stream arbitrary wrong text before the finish chunk; if it differs from the
signed output the request is rejected after tentative text was shown, and if it is signed
consistently it passes receipt binding but fails replay for mock/reference (`unavailable` for
llama). The coordinator (and `LocalNetwork` for loopback callers)
accumulates forwarded deltas up to `MAX_OUTPUT_BYTES` and requires them to equal the final
`response.output`, rejecting a mismatch (`streamed chunks do not match final output`) without
settlement. It may fall back to another candidate only while **zero** deltas have been
forwarded; after any delta reached the caller a failure ends the request (`NoHealthyNode` /
SSE error event) with no fallback and no settlement. A caller disconnect — including before
the first delta — cancels the pending generation/attempt and suppresses settlement.
Empty-output (zero-delta) streams are valid. The receipt schema is unchanged.

### Transport abuse controls, close codes and metrics (M4-E-1)

No wire v2/mesh frame, ALPN or `RemoteErrorCode` variant changed in M4-E-1. Controls are
configured by `IrohServerConfig.abuse: AbuseConfig` (`TokenBucketConfig { burst,
refill_interval }`, `RateLimitConfig { ip, key }`; existing inference global/per-peer caps and
timeouts remain top-level `IrohServerConfig` fields) and enforced at the iroh protocol handler
after the QUIC/TLS handshake; `serve` enables documented defaults with no new CLI flags.

Default controls:

| Class | Per-IP rate bucket | Per-key rate bucket | Concurrency (global/per-IP/per-key) |
|---|---|---|---|
| Directory (public + mesh post-auth) | 64 burst, 1 per 125 ms | 32 burst, 1 per 250 ms | 16 / 8 / 4 |
| Mesh auth (pre-auth) | 32 burst, 1 per 125 ms | 16 burst, 1 per 250 ms | 16 / 8 / 4 |
| Inference (public + mesh post-auth) | 32 burst, 1 per 250 ms | 16 burst, 1 per 500 ms | 8 (`max_in_flight_requests`) / 4 (`max_in_flight_per_ip`) / 2 (`max_in_flight_per_peer`) |
| Abort budget (inference) | 16 burst, 1 per 5 s | 8 burst, 1 per 10 s | — |
| Connections | per-IP cap 32 (16 before M4-E-2) | per-key cap 8 | global cap 64 |

Keying and order:

- Rate/abort buckets and concurrency limiters charge the observed IP (direct IP path;
  selected path preferred, else first open IP path, captured at handler start) plus the key.
  IPv4 is used as-is, IPv4-mapped IPv6 becomes IPv4, other IPv6 addresses are normalized to
  `/64` (lower 64 bits zero). Relay-only connections expose no peer IP in iroh, so only key
  buckets/limits apply; NATed clients share an IP bucket.
- Token buckets are integer `burst` tokens refilled one per `refill_interval` from monotonic
  time. Idle-full resets the refill clock (no banking); cap discards excess and resets at
  `now`; partial progress is preserved across debits; debits do not reset `updated`. Multi-key
  checks are atomic (refill/peek all, reject without debiting if any is zero, insert missing +
  debit all or `TableFull`). Tables are bounded per limiter by `max_tracked_rate_keys` (4096):
  full buckets are pruned excluding requested keys when space is needed; if still full,
  `TableFull` fails closed and is counted as a rate/abort rejection. Refunds refill first,
  cap/reset clock at full, and never insert a missing key.
- Gate order per handler: connection cap (close `APP_CLOSE_OVERLOADED` 3, "connection limit") →
  mesh pre-auth (concurrency first: close 3 "mesh auth overloaded"; then rate: close 4
  `APP_CLOSE_RATE_LIMITED` "mesh auth rate limit") → frame reads (`io_timeout`/caps; wrong
  inference frame kind → `InvalidRequest` before mesh admission; public malformed frames are not
  charged to class buckets) → mesh admission (pre-auth permit dropped immediately) → directory
  gate: concurrency then rate (overload message `"too many in-flight directory requests"`, rate
  `"directory rate limit exceeded"`) → inference denial checks → inference gate: concurrency,
  then abort reservation, then rate (`"too many in-flight requests"`, `"inference abort budget
  exhausted"`, `"inference rate limit exceeded"`). Overload/abort rejection consumes no
  rate/abort tokens; a rate rejection drops the permit and refunds the abort reservation.
- App close reasons: `1` protocol error (legacy handlers; mux malformed churn limit), `2` io
  timeout (legacy), `3` overloaded (legacy connection cap or mesh pre-auth concurrency), `4`
  rate limited (legacy mesh pre-auth rate), `5` internal task failure (mux stream-task panic).
  On legacy ALPNs, rejections before a request id is available close the connection; peers see
  an ordinary transport closure. All other new rejections happen after frame parsing and are
  `WireBody::Error(RemoteErrorCode::Overloaded, <explicit message>)` without a request id for
  directory errors and with the request id for inference errors (mux mesh pre-auth structured
  errors are described in the M4-E-2 section above).
- Mesh specifics: `mesh_auth_attempts_total` counts every mesh auth attempt past connection
  admission (legacy: once per connection before stream accept; mux: once per stream before
  reading auth); `mesh_auth_denied_total` increments exactly once for (a) inference
  `mesh_inference_admission` Err, (b) mesh directory admission HandlerFailed errors (invalid
  own membership or delegation denial; not mesh-id mismatch/clock/internal errors), and (c)
  post-merge caller/own-revocation denials in directory response processing. Mesh directory
  admission is split from response processing so the post-auth directory gate runs before
  `merge_view`; if that gate rejects, the request returns `Overloaded` instead of a later
  offered-revocation denial and `mesh_auth_denied_total` is not incremented.
- Abort budget: before service execution a started inference reserves one token from its IP
  and key buckets. Delivered normal and service-error terminals refund it; client connection
  close (`inference_aborted_by_client_total`), request timeout (`inference_timed_out_total`),
  stream chunk-writer failure before completion, and terminal write/finish failure
  (`inference_write_failed_total`) keep it consumed. A timeout latched at the select increments
  `inference_timed_out_total` even if its terminal write later fails; a delivered timeout
  terminal also increments `inference_responses_total`. Denial/rate/abort/overload rejections
  start no service and consume no abort budget.
- Metrics: `IrohNode::metrics() -> ServerMetricsSnapshot` (`Copy`, `Serialize`, 26 fields in
  M4-E-2) exposes active gauges (`connections_active`, `streams_active`, `directory_active`,
  `mesh_auth_active`, `inference_active`) and monotonic totals for connections
  accepted/rejected by reason, `connections_idle_closed_total` (server mux idle closes only),
  `streams_accepted_total` (legacy + mux accepted streams), directory
  started/rate-limited/overloaded, mesh-auth attempts/rate-limited/overloaded/denied, and
  inference started/responses/rate-limited/abort-budget-rejected/overloaded/aborted-by-client/
  timed-out/write-failed. At quiescence `inference_started_total ==
  inference_responses_total + inference_aborted_by_client_total +
  inference_write_failed_total` (mux tasks use `InferenceAccounting` so aborts/panics still
  settle once). Legacy handlers drop class permits and abort reservations after terminal I/O
  before `finish_connection`; mux handlers drop them immediately after the terminal write and
  mux stream tasks finish before the connection's bounded drain/`shutdown`. Legacy connection
  permits span `close_grace`; mux connection permits span the connection lifetime.

### Multiplexed transport, client pool, timeouts and fallback (M4-E-2)

**Server mux loop.** Legacy ALPN handlers are unchanged (single accept, pre-auth gate before
accept for mesh, close on read/write/protocol failure, `finish_connection` wait
`close_grace`). Each mux connection admits one connection permit for its lifetime and runs a
`JoinSet` loop accepting bidirectional streams up to `max_concurrent_streams` (default 16,
1..=1024; server transport advertises this as `max_concurrent_bidi_streams` and
`max_concurrent_uni_streams = 0`). When the task set is empty, a `connection_idle_timeout`
timer (default 30 s) closes the connection with `connection.close(0, "idle")` and increments
`connections_idle_closed_total`; any active stream (including long service calls) suppresses
the idle close and the full timer restarts once tasks drain. Task panics are joined and close
the connection with app code 5 `"internal error"`; non-idle exits drain tasks for up to
`close_grace`, then `JoinSet::shutdown` aborts stragglers (accounting guards settle aborted
work), closing `0/"done"` if still open. Each accepted stream increments
`streams_accepted_total`/`streams_active` (RAII guard; legacy handlers added to the same
gauge).

**Stream scope.** Per-stream handlers read frames under `io_timeout`. A malformed, truncated,
reset or read-timeout stream is ended without a terminal frame via `send.reset(0)` +
`recv.stop(0)` and increments a per-connection consecutive-malformed counter; any successfully
decoded frame resets that counter; reaching `MAX_MUX_MALFORMED_STREAMS = 8` closes the
connection `APP_CLOSE_PROTOCOL_ERROR` (code 1) and aborts/settles siblings. Application
results (invalid frame kind, directory/inference denials, overload/rate/abort, service
errors, timeouts, write failure/stop) finish only that stream. Mux mesh pre-auth gate runs per
stream before auth (concurrency then rate, keyed by observed IP captured at stream accept +
remote endpoint): on denial it writes one structured terminal `Overloaded` error
(`"too many in-flight mesh auth requests"` / `"mesh auth rate limit exceeded"`) for that
stream (`MeshDirectoryMessage::Error` for directory mesh; `WireBody::Error` with
`request_id: None` for inference/stream), increments the existing metrics, stops recv without
reading auth/request, and keeps the connection/siblings alive. Legacy mesh pre-auth keeps
connection close codes 3/4.

**Cancellation, typed outcomes and resets.** Mux non-stream inference selects biased
`connection.closed()`, `send.stopped()`, `timeout_at(request_timeout, service.infer)`;
connection close or client `STOP_SENDING` drops the service future promptly and consumes the
abort reservation as `inference_aborted_by_client_total`; timeout latches
`inference_timed_out_total` and still writes a delivered `GenerationFailed` terminal.
Streaming mux spawns a writer task returning `WriterOutcome::{Send(SendStream), Stopped,
Failed, ConnectionClosed}` (writes race biased `send.stopped()` vs `io_timeout`); main selects
biased connection close, writer-stopped notify, writer-failed notify, timeout/service; on
writer failure the connection stays open and only the stream is reset/classified
`inference_write_failed_total`; sibling streams survive. Terminal/directory writes return
`Written | Stopped | Failed` (race `send.stopped()` vs write+finish timeout) and explicitly
`reset(0)` on non-written outcomes; the streaming writer task, the non-stream response path
after admission, and guarded directory write helpers use a `SendResetGuard` so panic/abort
unwinds reset instead of gracefully finishing (early denial/pre-auth responses write small
terminals through the helpers, which reset on write failure/stop, without an extra guard). Every started
mux inference has an `InferenceAccounting` guard: explicit settle methods
(`settle_response`, `settle_client_aborted`, `settle_writer_failed`/`settle_write_failed`)
apply exactly once; an unsettled drop (task abort/panic/loop shutdown) marks the reservation
unpaid and classifies `aborted_by_client` (or `write_failed` if timeout was latched). Thus
`inference_started_total == inference_responses_total +
inference_aborted_by_client_total + inference_write_failed_total` at quiescence even under
task aborts/panics. Delivered normal/service-error/timeout terminals count as responses and
refund budget unless timed out (timeouts consume budget); client abort, writer failure and
terminal failure consume budget.

**Client pool (`ConnectionPoolConfig`).** `IrohClientConfig.pool` defaults to
`idle_timeout = 20 s`, `max_connections = 64` (validated positive / ≥1). Entries are keyed by
`(NodeId, mux ALPN)`; one connection per key multiplexes concurrent streams. `acquire`:

1. fails closed with `IrohError::Io("connection pool is closed")` after `close_all`;
2. looks up/inserts an entry; at `max_connections` it evicts the LRU entry that is the sole
   Arc holder, unlocked, with `leases == 0` and a connection (`"pool evict"`, bumps
   `connections_evicted_total`), after purging empty entries orphaned by cancelled connects;
   if none is eligible it bumps `pool_full_errors_total` and returns
   `IrohError::Io("connection pool is full of active connections")` without inserting;
3. serializes per entry via a `tokio::sync::Mutex` connect lock; reuses a healthy connection
   when `leases > 0 || last_used.elapsed() < idle_timeout` (bumps
   `connections_reused_total`); otherwise takes/closes any existing connection with
   `"pool replace"` (bumps `connections_replaced_total` only if one was actually taken) and
   connects under `connect_timeout` (`Connect`/`Timeout` mapped as before);
4. on connect success stores the new connection (incremented non-zero generation, leases+1,
   `last_used = now`, bumps `connections_opened_total`) only while the pool is open and the
   entry still mapped (lock-ordered against `close_all`; a late connection is closed and
   `"connection pool is closed"` returned); on connect failure removes the empty entry when
   nothing else holds it (cleanup adds no replaced/evicted bumps; an old connection already
   taken and replaced before the failed connect stays counted); a closed race returns the
   closed error.

`PoolLease` Drop decrements leases and only updates `last_used`/clears a closed connection when
its generation still matches the entry (stale-generation drops never touch a replacement).
`invalidate` takes/closes the connection only on generation match (`"pool invalidate"`).
`close_all` sets closed, drains entries and closes connections `"client close"`;
`IrohClient::close()` calls it before closing the endpoint. `connections_open` in
`ConnectionPoolStats` counts healthy connections stored in entries. `connect_unpooled` checks
closed before and after connect (closing any late connection).

**Client RPC routing and timeouts.** Initial mux acquire uses `connect_timeout`; `open_bi`,
stale retry, request write, response/stream exchange all run inside the existing RPC timeout
(`manifest_timeout` for directory, `infer_timeout` for inference/stream), so queued `open_bi`
at the server stream cap is bounded. On client timeout/cancel/protocol error,
`ClientStreamGuard` resets the request send half and stops recv (unless a terminal frame
completed), leaving the pooled connection healthy for siblings. `open_mux_stream` retries
exactly once only when the lease was reused (`open_bi` failure → invalidate, drop, re-acquire
inside the same RPC budget, open once more); a fresh lease open failure invalidates and
returns `IrohError::Io(context: err)` without reconnecting; retry/reacquire errors are mapped
to `Io` (never raw `Connect`).

**Fallback predicate.** Only an initial mux `pool.acquire` error of `IrohError::Connect`
triggers unpooled legacy fallback. `Timeout`, pool-full/closed `Io`, and any post-connect,
open or exchange error never downgrade:

| RPC | Mux ALPN attempt | Fallback chain on initial `Connect` only | Legacy timeout/error text |
|---|---|---|---|
| Public directory | `tensornet.directory.v2.mux` | legacy `tensornet.directory.v2` → on its initial `Connect` only legacy `tensornet.directory.v1` | `directory sync timed out after ...` / `manifest request timed out after ...` |
| Mesh directory | `tensornet.directory.mesh.v1.mux` | legacy `tensornet.directory.mesh.v1` | `mesh directory sync timed out after ...` |
| Public inference | `tensornet.infer.v2.mux` | legacy `tensornet.infer.v2` | `inference request timed out after ...` |
| Public streaming | `tensornet.infer.stream.v1.mux` | legacy `tensornet.infer.stream.v1` | `inference request timed out after ...` |
| Mesh inference/stream | mesh mux ALPNs | `tensornet.infer.mesh.v1` / `tensornet.infer.stream.mesh.v1` | `inference request timed out after ...` |

Legacy fallback connections are one-shot unpooled connections closed after the exchange (or
timeout); only the mux path is pooled. Client `close()` closes all pooled connections and the
endpoint; pool stats are exposed via `IrohClient::pool_stats()`.

**Config defaults added in M4-E-2:** server `max_concurrent_streams = 16`,
`connection_idle_timeout = 30 s`, `AbuseConfig.max_connections_per_ip = 32` (raised from 16 so
several pooled clients with 4 public mux ALPN connections each (infer/stream/directory/shard) coexist behind one NAT/host;
tune `AbuseConfig` for larger NAT/CI hosts); client `ConnectionPoolConfig { 20 s, 64 }`. App
close codes: 1 protocol error (incl. malformed churn), 2 io timeout, 3 overloaded (legacy
connection cap/pre-auth concurrency), 4 rate limited (legacy pre-auth mesh rate), 5 internal
task failure (mux stream task panic).

### Model digests in P2P

Signed node manifests advertise `ModelProfile` entries with model digests. The coordinator
verifies manifests and rejects conflicting digests before placement, and every receipt binds
`model_digest` and `engine_digest`. Full GGUF artifact download/provenance is not part of this
protocol version.

## Receipt chain verification (`tensornet_trust::verify_chain`)

1. chain is non-empty;
2. every receipt: schema == 1, same `request_id`, `chunk == index`, `layer_lo < layer_hi`,
   valid signature over the canonical message;
3. consecutive receipts: `prev.layer_hi == next.layer_lo` and
   `prev.output_digest == next.input_digest` (chain of custody);
4. when `expected_layers = Some(n)`: first `layer_lo == 0`, last `layer_hi == n`.

M3/M4-A use a one-receipt chain for the whole model (`chunk = 0`, `0..layers`). M5-A sharded
reference execution produces verified multi-stage chains (one receipt per ring stage);
non-reference/llama.cpp sharding remains M5-B.

## Coordinator checks before settlement (`tensornet-node`)

Before any settlement the coordinator fetches `Directory::directory_view()` and filters
validly revoked nodes via `DirectoryView::verified_manifests_at(now)`; invalid/tampered/
expired/future manifests are ignored and valid revocations remove their node before model
selection. Public revocations are self-signed (a stolen public key cannot be revoked by a
third party until M6 keystore/authority work); private-mesh members/invites have
mesh-authority revocation from M4-D-2, enforced inside the mesh client/cache before the
coordinator sees active member manifests.

After receiving `InferResponse` from the selected `node` (selected from manifests whose
signature and validity window verified at current time):

1. `response.request_id` equals the request id created for this call;
2. `response.receipt.signer == node`;
3. `verify_chain(request_id, [receipt], Some(model.layers))`;
4. `body.model_digest == model.digest`;
5. `body.engine_digest == manifest.engine_digest`;
6. `body.input_digest == messages_digest(&request.messages)`;
7. `body.output_digest == BLAKE3(response.output bytes)`;
8. `body.accepted_tokens == response.completion_tokens <= request.max_tokens`;
8a. `response.output.len() <= 2 MiB` else `ReceiptMismatch("output exceeds maximum size")`
   before audit (ring already enforces this);
9. cost = `completion_tokens * model.layers`;
10. audit gate runs before settlement (M6-A):
   - if `!force && audit.rate_bps() == 0`: return `NotSelected`, no seed source/record/verifier;
   - otherwise `seed = seed_source.seed_for(request_id)` and `seed.validate()` (failures →
     `NodeError::Trust`), then `AuditSelector::selects(seed.value, receipts)` (empty → Trust);
   - unselected and not forced: no record/verifier, settle as before;
   - selected/forced: build `AuditRecord` (effective context hint, stages/costs, output/tokens,
     seed, whole or ring trace), validate universally, call `ReplayVerifier::verify`:
     `Ok` → `Verified`; `Unsupported` and not forced → `Unavailable` (settles); any other error or
     forced unsupported/mismatch → reject with no settlement; only `Mismatch` culprit slashes
     `min(stage cost, locked stake)` under one ledger lock (zero stake/bound skipped) before
     returning `NodeError::Audit`; non-`Mismatch` errors never slash;
   - streaming audit is raced against `deltas.closed()` and rechecked immediately before
     settlement (`Transport("stream consumer disconnected")`, no settlement);
11. after audit passes, when cost > 0, `Ledger::settle_work(client, node, cost)` (whole) or
   `Ledger::settle_work_batch(client, payments)` (ring per-stage costs) runs atomically
   (pre-computed overflow checks; on any error nothing mutates). A verified zero-token
   completion is valid and free; selected zero-token mock receipts are a replay `Mismatch` and
   reject without cost/slash.

Receipt mismatches return `NodeError::ReceiptMismatch`, verification/seed failures return
`NodeError::Trust`, and replay/record failures return `NodeError::Audit`; no credits move on any
error. `ChatOutcome` carries `audit_selected`, `audit_replay` (`not_selected`/`verified`/
`unavailable`), `audit_record` (`Some` when replay was attempted, including `Unavailable`).
Whole/ring settlement never occurs before the audit gate.

Before model selection, `prepare_chat` validates `context_tokens in 1..=16,777,216` for all
models. Reserved ids `mock-tiny` (`mock_model()`) and `shard-ref-tiny` (`reference_model()`) are
pinned to their exact canonical profile: `models()` omits non-canonical reserved entries
(preserving `ConflictingModelDigest` when differing digests conflict); model resolution/
`prepare_chat` ignores same-digest altered entries and returns `InvalidRequest` when only an
altered reserved profile is advertised (differing digests still yield
`ConflictingModelDigest`); candidate filtering requires the exact canonical profile.

## Cost model

`cost = completion_tokens * model.layers` credits, charged after verification. The coordinator
pre-authorizes `max_tokens * model.layers` against `available = earned + starter - spent -
stake_locked - slashed`.

- Mock model: 12 layers; 24 output tokens cost 288 credits.
- `SmolLM2-135M-Instruct-Q4_K_M.gguf`: 30 layers, 101 MiB, 23 KiB KV per token; 8 output
  tokens cost 240 credits.

## Audit selection

`AuditSelector::new(rate_bps)` accepts `0..=10_000` basis points. Selection:

```
threshold = rate_bps * 2^64 / 10_000
value     = u64::from_be_bytes(BLAKE3("tensornet.audit.v1" || seed || postcard(SignedReceipt))[..8])
selected  = value < threshold
```

`rate_bps = 0` is never selected; `10_000` is always selected.

**M4-A demo seed:** `audit_seed_for(request_id) = BLAKE3(domain || request_id)`. This lets the
local demo exercise the exact selection code without a beacon. **M6-A seed abstraction
(`tensornet-trust`):** `AuditSeed { value: [u8;32], beacon: Option<SignedBeaconEntry> }`;
`AuditSeedSource::seed_for(&RequestId) -> Result<AuditSeed, TrustError>`; `DemoAuditSeedSource`
returns the demo seed with no proof; `LocalBeacon` signs fresh OS-random `BeaconEntry { schema: 1,
round (from 0, increments only on successful publish), seed, issued_unix_ms }` under domain
`tensornet.beacon.v1` (domain raw + canonical postcard; Ed25519 signer identity) and fails closed
on round overflow, poisoned lock, RNG failure or clock before epoch; `AuditSeed::validate`
verifies a present beacon and requires `beacon.entry.seed == value`. `AuditSelector::selects`
dispatches empty → `EmptyChain`, one receipt → `is_selected` (`tensornet.audit.v1`), >1 →
`is_selected_chain` (`tensornet.audit-chain.v1`); selector math/domains unchanged.
**Local beacon honesty:** it is single-operator, self-attested randomness with no freshness,
round-monotonicity or trusted-signer anchor; it is not a public beacon. **Production
requirement:** the seed must be a public randomness value whose round is committed before
delivery and published after the receipt-logging deadline, so the worker cannot predict or grind
selection (VRF/public beacon remains future work in M6).

## Engine sampling contract

Both engines are greedy:

- `MockEngine`: deterministic word sequence, at most 24 words. `generate_stream` sends the
  first word bare and subsequent words with a leading space, returning the same final text
  and token counts as `generate`.
- `LlamaServerEngine`: sends `temperature: 0.0`, `top_k: 1`, `top_p: 1.0`, `min_p: 0.0`,
  `repeat_penalty: 1.0`, `seed: 0`, `cache_prompt: false`, and `stream: false` (non-streaming)
  or `stream: true` + `stream_options: {"include_usage": true}` (streaming) to llama-server's
  `/v1/chat/completions` over a private Unix socket. `accepted_tokens` is llama-server's
  `usage.completion_tokens`; `prompt_tokens` is `usage.prompt_tokens`. The engine rejects
  unknown model ids, invalid messages, and `max_tokens` outside `1..=ctx_size` (default 2048)
  before contacting the server. The gateway still caps client `max_tokens` at 256.
- Streaming engine rules (M4-C): the HTTP response is decoded incrementally (chunked,
  Content-Length, or close-delimited; headers `<= 64 KiB`, decoded body `<= 16 MiB`,
  chunk-size line `<= 1 KiB`); SSE lines (`<= 1 MiB`) are parsed into `data` payloads
  (comments/other fields ignored, multi-line data joined with `\n`, EOF dispatches pending
  data). Each non-empty `choices[0].delta.content` is forwarded to the bounded delta channel;
  accumulated text is capped at 2 MiB. The event data buffer is a single bounded string, so
  the 1 MiB event cap also bounds memory. The stream must contain `usage.prompt_tokens` /
  `usage.completion_tokens` and end with `[DONE]`; JSON error objects, invalid JSON, malformed
  framing, or missing usage/`[DONE]` fail the generation. `[DONE]` terminates reading (bytes
  after it are not read). The whole stream is bounded by `request_timeout`. Retry-once
  semantics match non-streaming (transport/timeout or HTTP 5xx on the first attempt) but
  never retry after any delta was forwarded; a transport failure after HTTP 200 (including a
  truncated stream) before any delta is classified as transport and may retry once. Dropping
  the delta receiver cancels generation and drops the HTTP stream.

## Gateway HTTP contract

| Method | Path | Success | Errors |
|---|---|---|---|
| GET | `/health` | `200 {"status":"ok","service":"tensornet-gateway"}` | — |
| GET | `/v1/models` | `200` OpenAI list shape + `x_tensornet` metadata | `409 conflicting_model_digest`, `502 transport_error` |
| POST | `/v1/chat/completions` | `200` JSON `chat.completion`, or `text/event-stream` chunks ending `data: [DONE]` on success (mid-stream failure: one error event, no finish chunk/`[DONE]`) | see below |

Error body: `{"error": {"message": "...", "type": "..."}}`.

| Status | `type` | Cause |
|---|---|---|
| 400 | `invalid_request_error` | malformed JSON, invalid `model` id, empty/over-limit `messages`, blank role/content, `max_tokens` outside `1..=256`, over-limit content, `n != 1` (`"n must be 1 (multi-choice n>1 is not supported), got {n}"`), malformed `stream_options`/`n` JSON types |
| 402 | `insufficient_credits` | pre-authorization exceeds available credits |
| 404 | `model_not_found` | no online node hosts the model (after manifest verification) |
| 409 | `conflicting_model_digest` | verified nodes advertise different digests for the same model id |
| 503 | `no_placement` | no node has enough usable memory for the model + KV |
| 502 | `no_healthy_node` / `transport_error` / `verification_failed` | worker failed or receipt failed verification |
| 500 | `ledger_error` / `internal_error` | internal failure |

Non-streaming response includes `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`)
and `x_tensornet` (`node`, `cost`, `verified`, `audit_selected`, `audit_replay`).

Streaming (`"stream": true`, M4-C): validation, placement, and credit pre-authorization run
before the response format is chosen, so preflight failures return their normal HTTP status
and JSON error body (not SSE). Once streaming starts, events are:

1. an assistant role chunk (`delta: {"role":"assistant","content":""}`);
2. one chunk per non-empty delta as the worker engine produces it
   (`delta: {"content":"..."}`, `finish_reason: null`);
3. only after the final signed receipt verifies and the audit gate/replay passes (or a selected unsupported engine is recorded `unavailable`), credits settle: one
   finish chunk with `choices[0].delta == {}`, `choices[0].finish_reason == "stop"`, and
   top-level `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`) plus `x_tensornet`
   (`node`, `cost`, `verified: true`, `audit_selected`, `audit_replay`);
4. `data: [DONE]`.

Content chunks emitted before the finish chunk are **tentative/unverified**. If a failure
occurs after streaming started (worker/transport error, receipt verification failure, timeout),
the gateway emits one SSE error event `data: {"error":{"message":"...","type":"..."}}` using
the same `NodeError` → error-type mapping and ends the stream **without** a finish chunk or
`[DONE]`; no credits move and no audit record is produced. If the client drops the SSE
connection mid-stream, the delta receiver drops, generation is cancelled, and the request is
not settled.

OpenAI compatibility options (M4-E-2): the request accepts optional
`stream_options: {"include_usage": <bool>}` (validated as an object/boolean; `true`, `false`
and absent are all accepted) and optional `n`. The verified finish chunk always includes
`usage` and `x_tensornet` for every `include_usage` value (documented superset). `n` absent or
`1` is accepted; `n: 0`, `n > 1` (including values beyond `u32`), and negative `n` return HTTP
400 `invalid_request_error` with `"n must be 1 (multi-choice n>1 is not supported), got {n}"`
before placement/SSE; non-integer `n` or malformed `stream_options` types are JSON rejections
mapped to 400 `invalid_request_error`. Multi-choice `n>1` streaming remains deferred.

## M5-A — shard protocol, reference ring, receipts and gateway metadata

### Activation tensors and transcripts

- `ActivationTensor` fields are private; every constructor/`Deserialize`/wire decode enforces
  `1 <= rows <= 4096`, `1 <= cols <= 4096`, `rows*cols <= 1_048_576`,
  `data.len() == elements * elem_size`, and finite values only (F32 exponent 255 rejected; F16
  exponent 31 rejected). F32Le stores exact LE IEEE bits; F16Le uses safe-Rust IEEE binary16
  RNE (normal/subnormal/signed zero; finite inputs with `|x| > 65504` rejected; exact widening).
- `ShardTranscript` starts its BLAKE3 hasher with raw domain `b"tensornet.shard.transcript.v1"`;
  each tensor update feeds `u64_be(postcard_len) || postcard(ActivationTensor)` in field order
  `rows, cols, encoding, data`; `finalize` clones the hasher. Empty digest is BLAKE3(domain).
- Shared core shard I/O: `ShardForwardInput::Prompt{messages}` (valid messages),
  `Tokens{ids}` (`1..=128`), `Hidden(tensor)`; `ShardForwardOutput{hidden?, logits?,
  prompt_tokens?}` requires exactly one tensor and `prompt_tokens != Some(0)`.

### Shard wire v1 (`tensornet-net::shard`)

- Frame: `[u32 BE len][u16 BE version=1][postcard(message)]`, `len` counts version+body in
  `2..=MAX_SHARD_FRAME_BYTES` (5 MiB = 5,242,880), checked before allocation; clean EOF before
  the first prefix byte returns `Ok(None)`; partial header/body → `UnexpectedEof`/wire errors;
  zero/too-large declared length rejected from the 4-byte prefix; version mismatch
  `UnsupportedVersion`; trailing bytes rejected by `codec::decode`.
- Requests: `ShardOpen{request_id, chunk, model, layer_lo, layer_hi, context_tokens}`,
  `ShardForward{request_id, chunk, input}`, `ShardRollback{request_id, chunk, tokens}`,
  `ShardFinalize{request_id, chunk, accepted_tokens, output_text?}`,
  `ShardClose{request_id, chunk}`. Replies: `ShardReply::Ok(Opened | Forward(ShardForwardOutput)
  | RolledBack | Finalized(SignedReceipt) | Closed)` or `Error(RemoteError)`.
- Validation on every encode/decode: valid request id; valid model id; Open `layer_lo < layer_hi`,
  `context_tokens in 1..=MAX_CONTEXT_TOKENS`; forward input rules (`1..=128` tokens);
  Rollback `tokens in 1..=128`; Finalize `accepted_tokens in 1..=MAX_REQUEST_TOKENS` (>=1),
  `output_text` <= 2 MiB when present; Reply Forward output valid + prompt_tokens 1..=MAX_REQUEST_TOKENS
  if present; Reply Finalized receipt request id valid, schema 1, non-empty layer range,
  accepted_tokens 1..=MAX_REQUEST_TOKENS; Error `RemoteError::validate`.
- `LocalNetwork::shard` looks up the registered service, rejects revoked targets, round-trips
  request and reply through the shard frame codec, calls `NodeService::shard` (trusted local,
  caller None), maps Handler → RemoteError HandlerFailed and other errors → Internal with
  sanitized/truncated message + request id, invalid service replies → `NetError::Wire`.

### Worker sessions and stage receipts

- `ShardOpen` uses model profile exactly matching one offered engine profile. Worker session key
  is `(request_id, chunk)`; owner is `Some(remote QUIC NodeId)` on `shard_from` or `None` for
  trusted local `shard`; quotas 128 global + 16 per peer; TTL 120 s pruned call-driven (engine
  backstop 256 sessions / 300 s). Duplicate Open → Handler "shard session already exists"; global
  cap → "too many active shard sessions"; per-peer → "too many shard sessions for peer"; owner
  mismatch → "shard session owner mismatch" without mutating/closing the session.
- Stage 0 first Forward must be Prompt (sets messages input digest + prompt token count), later
  Forwards Tokens; non-zero stages accept only Hidden. Input-role violations reject without
  changing active session state. Hidden inputs are fed into the stage input transcript; non-final
  hidden outputs are fed into the stage output transcript. Engine/transcript/output validation
  failures fail closed (remove map entry, close engine, set Closed).
- Finalize is terminal (success or validation failure): final stage requires `output_text` Some
  and hashes its bytes; non-final requires `output_text` None and uses output transcript digest;
  stage0 input digest is messages digest, other stages use input transcript digest; accepted
  tokens must be 1..=MAX_REQUEST_TOKENS; signs `ReceiptBody` schema 1 with chunk = stage index,
  layer range, model digest, engine digest, digests, accepted tokens, OS random 16-byte nonce,
  unix ms. Engine close happens before returning; repeated Finalize → "unknown shard session";
  Close is idempotent, calls engine close unconditionally for absent keys, and non-owner Close is
  rejected while a session exists. Open failure/Close/Finalize/prune retain the map entry
  (Closed) until engine close finishes; RAII guards remove on cancellation, preventing a trailing
  close from deleting a concurrently reopened engine session. Cancelled Open releases its
  Opening placeholder.

### Reference engine protocol constants

- `shard-ref-tiny`: layers 8, hidden 8, vocab 16, weights 120 MiB, KV 1 KiB/token, max sequence
  4096, max whole `max_tokens` 4096, attention scale `0.353_553_38` (f32 nearest 1/√8), LN eps
  `1e-5`; model digest domain `tensornet.shard-ref.model.v1` data `shard-ref-tiny`; engine digest
  domain `tensornet.shard-ref.engine.v1` data `reference-shard-engine-v1`; token domain
  `tensornet.shard-ref.token.v1` (`digest[0] % 16` per whitespace word); weight domain
  `tensornet.shard-ref.weight.v1` with material `layer u32 BE || name_len u16 BE || name bytes ||
  index u32 BE`, `u = first4 BE`, `centered = u % 2001 - 1000`, value `centered / 12500` f32.
  Attention uses deterministic rational weights `1/(1+max_score-score)` (no exp); fixed fold order
  in f32 makes whole vs any contiguous split bit-exact. Full algorithm in the M5-A design spec §2.

### Ring coordinator, speculation, settlement and audit

- Reference-model preflight: tokenize prompt; `prompt + max_tokens <= 4096`; valid
  `context_tokens` 1..=16,777,216; planning context `max(context, needed).min(4096)`; whole
  ranking first else contiguous ring; non-reference no-whole-fit keeps `InsufficientMemory`.
- Speculation `k in 1..=16` (`MAX_SPECULATION_TOKENS`, default 0): at each round
  `remaining = max_tokens - emitted`, `k_round = min(k, remaining - 1)`; input token batch is
  `[pending] + drafts`; logits row j predicts drafts[j] (rows 0..=K); on first mismatch at j,
  accept prefix + replacement target, rollback `K - j` KV entries at every stage in order, set
  pending = replacement; all-accept appends bonus token from row K, rollback 0, pending = bonus.
  Draft proposer errors/invalid length/token/invalid timeout → fatal `NodeError::Draft`; consumer
  close during draft/shard/delta → `Transport("stream consumer disconnected")` after cleanup.
- Timeouts: 150 s per shard/draft RPC, 2 s per cleanup Close; timed-out stage RPC is a retryable
  Stage error (non-stream), no retry after any streaming delta. Hot spare excludes failed node
  plus contacted nodes whose Close failed/timed out, up to 3 attempts, fresh prompt prefill; whole
  hot-spare Close failures are not settled.
- Finalize verification: `verify_chain(request_id, receipts, Some(model.layers))` plus all
  signers == stage nodes, layer ranges == plan stages, model digest == model profile, engine
  digest == node manifest, first input digest == messages digest, last output digest == digest
  (output_text bytes), every accepted_tokens == emitted tokens, completion <= max_tokens.
  Wire-invalid receipts fail `ShardReply::validate` earlier (Stage retryable); wire-valid
  mismatches are fatal Trust/ReceiptMismatch with no settlement.
- Settlement uses one atomic `Ledger::settle_work_batch`: per-stage cost =
  `completion_tokens * (layer_hi - layer_lo)`; validation order zero amount, payer==worker,
  first-seen duplicate aggregation checked, total checked, available >= total, precomputed
  spent/earned checked; journal appends one `Spend(payer,total)` then one `Earn` per unique
  worker in first-seen order; empty batch no-op; any error leaves accounts/journal untouched.
- Audit: >1 receipts use `AuditSelector::is_selected_chain` (raw domain
  `b"tensornet.audit-chain.v1"`, seed, postcard receipt slice, first 8 bytes BE, threshold
  `rate_bps * 2^64 / 10000`); single stage keeps `is_selected` (`tensornet.audit.v1`). Empty
  chain is `EmptyChain` before rate shortcuts. M5-A baseline used
  `audit_seed_for(request_id)` as the demo seed; M6-A replaces direct seed use with the
  configured `AuditSeedSource` (default `DemoAuditSeedSource`; signed `LocalBeacon` optional,
  still not a public beacon) and gates replay before `settle_work_batch` (see M6-A section).

### Public shard transport and gateway metadata

- **Tuning:** shard RPCs share inference limits (defaults: inference rate key burst 16 @ 0.5 s / IP burst 32 @ 0.25 s; abort budget key 8 @ 10 s / IP 16 @ 5 s; per-peer in-flight default 2). Multi-stage/multi-round rings issue many sequential RPCs; operators/embedders must raise `inference_rate`, `abort_budget`, and `max_in_flight_requests`/`max_in_flight_per_peer`/`abuse.max_in_flight_per_ip` (QUIC shard tests use burst 10,000 and 64 in-flight).
- Public-only `ALPN_SHARD_MUX`; server shares inference admission (`begin_inference`: global/
  per-peer/per-IP limiter, rate buckets, abort budget), `request_timeout`, connection/send-stopped
  cancellation, `InferenceAccounting`, guarded writes and shared inference metrics; malformed/
  truncated/oversized streams are stream-scoped and count toward the 8-consecutive churn limit;
  denial/overload/invalid-service replies are guarded structured `ShardReply::Error` (HandlerFailed/
  Overloaded/Internal sanitized; invalid service response replaced with Internal "shard response
  validation failed"). Client requires public mode, checks revocation, validates request, uses
  `(node, ALPN_SHARD_MUX)` pool entry with no legacy fallback, retries open once only on reused
  stale lease, wraps open/write/finish/read in `infer_timeout` ("shard request timed out after
  ..."), resets stream on timeout/error, and keeps pooled siblings usable.
- Gateway `x_tensornet` adds `"ring": [{node, layer_lo, layer_hi, cost, receipt_signer,
  accepted_tokens}]` only when `stages.len() > 1` (non-stream and SSE finish chunk); single-stage
  JSON is unchanged. `NodeError::ShardConfig`/`Draft` → HTTP 500 `internal_error` preserving the
  inner message.

## M6-A — audit records, deterministic replay, gate and canary

### Audit record (`tensornet-audit`, schema 1)

`AuditRecord { schema, request_id, model: ModelProfile, messages, context_tokens, max_tokens,
output, prompt_tokens, completion_tokens, cost, stages: [AuditStage { node, layer_lo, layer_hi,
cost, receipt }], trace: AuditTrace::{Whole | Ring(RingTrace { ops: [RingTraceOp::{Tokens(ids),
Rollback{tokens}}], tokens })}, seed: AuditSeed }`; `audit_id = BLAKE3` under domain
`tensornet.audit-record.v1` over canonical postcard(record). Universal `validate()` (must pass
for any legitimate coordinator completion, including unsupported engines with large fields):
schema 1; valid request id, model id, `model.layers >= 1`, valid messages, `context_tokens >= 1`,
`max_tokens >= 1`, `output.len() <= 2 MiB`, `completion_tokens <= max_tokens` (zero allowed),
any `prompt_tokens`; stages 1..=64 with contiguous non-empty ranges covering `0..model.layers`,
stage cost = `completion_tokens * (layer_hi - layer_lo)` checked u64 and sum == `record.cost`;
`seed.validate()` errors mapped to `InvalidRecord("invalid seed: ...")`; Whole = one stage; Ring
= `trace.tokens.len() == completion_tokens`, ops ≤ 8192 and ≤ 2*max_tokens, each Tokens batch
1..=17 ids, Rollback 1..=16, checked forwarded rows ≤ 69,632 and ≤ max_tokens*17 (all u64/
saturating overflow-safe). No replay-profile caps live here; no audit wire RPC exists (embedders
decoding untrusted bytes cap input first and budget replay work, which can match a generation).

### Deterministic replay (`DeterministicReplay`, `ReplayVerifier`)

1. universal validate; `verify_chain(request_id, receipts, Some(model.layers))`; stage node ==
   receipt.signer, stage range == receipt range, chunk == index; failures `Trust`/`InvalidRecord`.
2. identify family by reserved id: `mock-tiny` requires exact `mock_model()`, `shard-ref-tiny`
   requires exact `reference_model()` else attributed `Mismatch(stage 0, first signer,
   "model profile does not match canonical ... profile")`; any other id → `Unsupported` before
   any bounds/replay work.
3. before any engine call: mock `max_tokens <= 256`; reference tokenize messages and require
   `max_tokens <= 4096` and `prompt_len + max_tokens <= 4096` (tokenize failure or over-bound →
   attributed `Mismatch(stage 0, "prompt is outside reference replay bounds"/"request exceeds
   reference replay sequence bounds")`); ring ops token ids `< 16` else `ReplayMismatch("ring
   trace contains an invalid reference token")`; mock ring trace → `InvalidRecord("mock model
   requires a whole audit trace")`.
4. whole: signed model/engine/accepted/layer checks and input/output digest checks attributed
   `Mismatch`; replay `GenerateRequest` with `MockEngine` or `ReferenceShardEngine`; compare
   prompt/completion/text order with reasons `"prompt token count does not match replay"`,
   `"completion token count does not match replay"`, `"output does not match replay"`; report
   `WholeMock`/`WholeReference`.
5. ring: per-stage model/engine/accepted checks (`Mismatch`); open reference sessions with
   effective `record.context_tokens`; replay implicit prompt forward then each `Tokens(ids)`
   batch via every stage with role/row/col (hidden 8, logits 16)/prompt_tokens validation and
   worker-identical transcript updates (input transcript for stage >0, output transcript for
   non-final stage; rollback does not touch transcripts); simulate coordinator acceptance
   exactly (`d = len-1`, mismatch rollback `d-j`, all-accepted bonus; bounded `sim_total`/
   `sim_tokens`; pending token check; expected rollback regressions mark `acceptance_ok=false` but
   continue so final-logits blame stays attributable). One ascending stage loop compares input
   digest then output digest per stage (`"input digest does not match messages"/"input digest
   does not match replayed transcript"`, `"output digest does not match output"/"output digest
   does not match replayed transcript"`). Then prompt count, acceptance (`"replayed logits do not
   match generated tokens"`), greedy completion/tokens/output (`"completion token count does not
   match replay"`, `"generated tokens do not match reference greedy decode"`, `"output does not
   match reference replay"`); report `RingReference`. Transcript/receipt/wrong-output mismatches
   carry `Mismatch {stage,node,reason}`; trace/engine-shape failures are `ReplayMismatch`.
   `AuditError::culprit()` returns Some only for `Mismatch`; `is_unsupported()` only for
   `Unsupported`.

### Seed, gate, slashing, canary, metadata

- `NodeError::Audit(AuditError)` display `"audit failed: {0}"`; gateway maps it to HTTP 502
  `verification_failed` with inner `AuditError` display. Only `Mismatch` culprit slashes under
  one ledger lock: `amount = min(stage_cost, account(node).stake_locked)`, zero skipped,
  `Ledger::slash(node, amount)` (errors propagate `Ledger`; poison `LedgerPoisoned`); no
  settlement on error. `Unavailable` settles (not compute-verified); `NotSelected`/`Verified`
  settle as before; non-forced audit-disabled rate 0 skips seed/record/verifier.
- Seed errors/invalid proof at gate → `NodeError::Trust` before selection/settlement.
- Reserved profile/context/output invariants listed under coordinator checks; `models()`
  omits non-canonical reserved entries; canonical+same-digest altered ignored; canonical+
  differing digest → `ConflictingModelDigest`; resolution/`prepare_chat` rejects only-altered
  reserved profiles with `InvalidRequest`.
- Canary: `CANARY_PROMPT` (11 reference tokens: `"tensornet canary audit probe honest peer woven
  shard verified layer receipt"`), `CANARY_MAX_TOKENS = 8`, `CANARY_CONTEXT_TOKENS = 64`;
  `Coordinator::canary_probe(model) -> CanaryReport { model, audit_id, outcome }` prepares the
  fixed request, executes with forced replay (works at rate 0; `audit_selected` remains lottery
  result, `audit_replay = verified`, record Some), settles normally on success; forced
  `Unsupported`/`Mismatch` return `NodeError::Audit` without settlement (Mismatch slashes).
- Gateway `x_tensornet` adds `"audit_replay": "not_selected"|"verified"|"unavailable"` always
  alongside `audit_selected` in non-stream and SSE finish metadata; `verified: true` still means
  receipt-chain/binding only; no `audit_id`/`audit_record` in gateway metadata.
- CLI demo JSON adds `"audit_replay"` and `"audit_id"` (64-hex when record present, null when
  not selected); `receipt_line` uses exact statuses `"selected for audit · replay verified"`,
  `"selected for audit · replay unavailable"`, `"selected for audit"`, `"replay verified"`,
  `"not selected for audit"` (selected + NotSelected; unselected + Verified/Unavailable/
  NotSelected).
- Compatibility: `ChatOutcome` adds two fields; `TrustError::InvalidBeacon`; new workspace crate
  `tensornet-audit`; `tensornet-trust` deps add workspace serde/getrandom; no wire/ALPN/receipt/
  manifest/HTTP-route/CLI-flag changes.

## M6-B — local persistence formats (no wire change)

M6-B adds no ALPN, frame, RPC, schema, token or HTTP-route change. Persistence is private local
state under a single-writer state directory (CLI `--state-dir`); nothing in this section is
transmitted between peers. Files are regular `0600` files inside a `0700` directory owned by the
effective user, opened with `O_NOFOLLOW | O_NONBLOCK` + owner/mode/`fstat` dev/ino checks; a
non-blocking `File::try_lock` on `LOCK` enforces one process per directory, and per-snapshot
in-process `Store::claim` guards prevent two caches attaching the same snapshot name.

### Snapshot envelope (`tensornet-store`)

60-byte header + payload:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `TNSN` |
| 4 | 2 | version `u16` BE (`1`) |
| 6 | 2 | reserved `u16` BE (must be `0`) |
| 8 | 8 | generation `u64` BE |
| 16 | 8 | last sequence `u64` BE |
| 24 | 4 | payload length `u32` BE |
| 28 | 32 | BLAKE3 checksum over domain `tensornet.store.snapshot.v1` + header[0..28] + payload |

Writes always use a unique same-directory temp file (`create_new`, `0600`, fsync), then rename
over the target (commit point), then directory fsync. `SnapshotWrite::Durable` and
`SnapshotWrite::PublishedUnsynced { path, source }` are both committed outcomes (the rename
happened; only the directory fsync failed); any error before rename leaves the prior snapshot
intact. Payload size is capped by the store (256 MiB hard envelope limit) and per consumer
(ledger snapshot 256 MiB; directory/mesh snapshot 32 MiB and writers refuse larger payloads;
audit snapshot bounded by `max_bytes`). Generation/last-seq are consumer-defined (ledger/audit
use generation rotation; directory/mesh write generation 0, last_seq 0).

### WAL frames (`tensornet-store`)

84-byte header + payload per frame:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `TNWL` |
| 4 | 2 | version `u16` BE (`1`) |
| 6 | 1 | kind (`0` = record) |
| 7 | 1 | reserved (`0`) |
| 8 | 8 | sequence `u64` BE |
| 16 | 4 | payload length `u32` BE |
| 20 | 32 | BLAKE3 header checksum over domain `tensornet.store.wal.header.v1` + header[0..20] |
| 52 | 32 | BLAKE3 frame checksum over domain `tensornet.store.wal.v1` + header[0..52] + payload |

Sequence starts at the consumer-provided first sequence (1 for new WALs), must increase by one,
and is checked along with record/total byte caps and overflow-safe arithmetic. Replay truncates
only an incomplete final/header-truncated tail (torn write); a complete frame with bad magic,
version/kind/reserved, checksum, sequence, or oversized lengths fails closed
(`StoreError::Corrupt`/`Sequence`/`TooLarge`). Each append writes one frame and fsyncs.

### Consumer state files

- **Ledger**: `ledger.snapshot` (generation, last_seq) payload = postcard
  `LedgerSnapshot { schema: 1, journal: Vec<JournalEntry>, slashed_total: u64 }`; WAL
  `ledger.<generation>.wal` frames = postcard `LedgerWalRecord { schema: 1, entries:
  Vec<JournalEntry> }`. One WAL record per mutation; a batch settlement is one record with all
  entries. Opening requires the snapshot's journal to validate and `slashed_total` to match, and
  fails closed when `ledger.snapshot` is missing/stale while a non-empty higher-generation
  `ledger.*.wal` exists. Replay applies records in sequence. Pre-append compaction triggers at
  `128` WAL records or `64 KiB` WAL bytes (16 MiB WAL cap, 4 MiB per-record cap): create the
  new-generation WAL (`ledger.<newgen>.wal`, new first seq), commit the new snapshot generation,
  swap the active WAL/generation, and remove the old WAL (best-effort; the active WAL is never
  truncated). The applied state is updated only after the WAL append
  succeeds; store failures return `LedgerError::Persistence` without mutating memory.
- **Audit evidence store**: `audit.snapshot` payload = postcard `AuditSnapshot { schema: 1,
  records: Vec<AuditRecord> }`; WAL `audit.<generation>.wal` frames = postcard `AuditWalRecord
  { schema: 1, record: AuditRecord }`. On load every record envelope and `audit_id` is
  validated (duplicates rejected/collapsed consistently); full deterministic replay is explicit
  via `verify_record`/`verify_all`. Configurable bounds (`AuditStoreConfig { max_records,
  max_bytes, compact_records, compact_bytes }`; defaults 256 records/64 MiB and 64 records/16 MiB
  compaction; maxima 4096 records/256 MiB; hard 8 MiB record, 32 MiB WAL). Records are deduped by
  `audit_id` and FIFO-evicted at record/byte caps; appending a still-retained id is a no-op (no
  order change and no WAL write), while a duplicate record re-appended in the WAL after eviction
  is skipped and refreshes its FIFO position on replay; compaction runs before append at
  thresholds with generation rotation. Opening reads
  the snapshot under the global max caps even when configured smaller (config shrink trims), and
  fails closed on missing/stale snapshot with non-empty higher-generation WAL. Coordinator
  appends validated audit records (verified, unavailable, mismatch evidence, forced canary)
  before replay verification; an append failure returns `NodeError::AuditStore` with no replay,
  slash, or settlement.
- **Directory/mesh caches**: `directory.snapshot` payload = postcard `DirectoryCacheState
  { schema: 1, pinned_node, manifests, revocations }`; `mesh.snapshot` payload = postcard
  `MeshDirectoryCacheState { schema: 1, mesh_id, members, revocations, tombstones, pinned_node,
  pinned_invite }` (all generation 0/last_seq 0, no WAL). `from_state` re-validates all
  signatures/timestamps/containment/caps on load (see architecture); snapshots encode expired
  records as freshness floors. Mesh caps: 64 remote members; 64 remote full revocations plus
  pinned member/invite revocation slots (up to 66 total); 64 local-only tombstone subjects.
  Missing snapshot + attached empty cache writes nothing until first mutation; non-empty attach
  writes once; existing snapshot must equal the cache state and is never overwritten.

### State directory layout and errors

`--state-dir` holds `LOCK`, `worker.key`, `client.key` (TNID identity files), `ledger.snapshot`,
`ledger.*.wal`, `audit.snapshot`, `audit.*.wal`, `directory.snapshot`, and `mesh.snapshot` (P2P
modes). `StoreError::{Locked, AlreadyClaimed, InsecureDirectory, InsecurePermissions, WrongOwner,
NotRegularFile, Corrupt, UnsupportedVersion, Sequence, TooLarge, Io, ...}` are mapped to
actionable CLI help; state is never reset automatically. Gateway maps `NodeError::Ledger`
persistence/corrupt to HTTP 500 `ledger_error` with fixed sanitized messages (no paths) and
`NodeError::AuditStore` to HTTP 500 `audit_store_error`; other ledger/audit errors keep their
existing mappings. `IrohError::State` carries state load/persist/identity-mismatch errors;
remote handlers expose only fixed-string `RemoteError::Internal` messages.

## Open protocol items (M5-B/M6)

- WAN/scale benchmark evidence (`bench-net` supports WAN; only local loopback numbers are
  claimed), `n>1` multi-choice streaming, and gateway HTTP rate limits (M6).
- Gossip transport addresses (not signed/carried; tickets carry them), multi-mesh membership
  (single mesh per process; research note in `docs/roadmap.md`), local persistence of
  directory/mesh/revocation floors/tombstones/ledger/audit **delivered in M6-B** (single-writer,
  non-replicated); replicated state/global economy and persisted rate/abort state remain (M6).
- Partial billing/settlement or hard engine cancellation for aborted streams; pre-handshake
  connection/rate filtering; per-IP visibility for relay-only peers; Sybil resistance beyond
  bounded tables/per-IP caps (M6/future).
- M6-A/M6-B delivered deterministic mock/reference replay, pre-settlement gate with scoped local slashing, canary probe, gateway/CLI `audit_replay`, and local snapshot+WAL audit evidence persistence; remaining M6 audit research: llama.cpp/quantized replay with calibrated tolerances, public randomness beacon/VRF with commitment/reveal freshness, audit record wire RPC, auditor pool/bonds/two-auditor rule and external/third-party slashing with attested traces.
- M5-B: native llama.cpp layer-shard adapter (stock 1.1.0 lacks layer-range/hidden-state API), mesh-mode sharding, generic non-reference tokenizer/coordinator contract, cross-token overlap/direct-return routing, KV checkpoint migration.
- Model artifact fetch with provenance verification, hardware-bound identities.
- Ledger replication and global starter pool (local durable ledger delivered in M6-B).
