# M4-A: Persistent identity, signed node manifests, and framed wire contract

Status: approved for implementation (user approved starting M4 with "gas, lakukan yg terbaik").
Date: 2026-12-25
Milestone: M4 (real P2P transport), preparatory step M4-A

## Intent and why

M3 delivered a real llama.cpp worker, but every TensorNet node still runs in one process with
ephemeral identities, unauthenticated in-memory manifests, and unframed postcard payloads.
M4 will add an iroh/QUIC transport. Before any transport is chosen, three pieces must be
stable and transport-independent:

1. a node's Ed25519 identity must survive restarts so its `NodeId` and receipts are stable;
2. every directory entry must be a signed, time-bounded node manifest so a malicious
   directory or relay cannot inject arbitrary nodes, models, or engine digests;
3. every network message must have a versioned, length-prefixed, size-bounded framing contract
   with strict field validation and explicit streaming frames, usable over any byte stream
   (iroh QUIC streams, pipes, in-memory duplex streams).

Building these first avoids coupling the protocol to iroh and prevents rework in M4-B/M4-C.

## Goals

- `tensornet-identity`: file-backed Ed25519 identity store with atomic creation, `0600` key
  files, symlink/regular-file checks, strict format validation, no seed leakage in errors, and
  a documented load/create/load-or-create API.
- `RequestId` becomes a validated type even across deserialization (custom `Deserialize`), so
  no wire/receipt decode can smuggle an empty, overlong, or non-ASCII request id.
- Signed `NodeManifest`: schema-versioned body (`schema = 1`, `node_id`, device, models,
  engine digest, `issued_unix_ms`, `expires_unix_ms`) plus Ed25519 signature under domain
  `tensornet.manifest.v1`; strict structural validation, TTL ceiling, clock-skew bound,
  signature verification; local directory registration and coordinator consumption both
  verify manifests.
- Framed wire contract v2 (`WIRE_PROTOCOL_VERSION = 2`) in `tensornet-net::wire`:
  length-prefixed frames, fixed version header validated before body decode, hard maximum
  frame size checked before allocation, request/response/remote-error/stream-chunk bodies,
  request field validation with documented limits, async `read_frame`/`write_frame` over any
  `AsyncRead`/`AsyncWrite` (ready for iroh streams), and clean EOF handling.
- Central message-size limits in `tensornet-core::validate_messages` so gateway, worker,
  engine, and wire contract agree on one set of bounds.
- CLI `demo`/`serve --identity-key <path>` to use a persistent worker identity; existing
  builders remain and a new builder accepts explicit identities.
- Documentation and tests for all of the above, including new threat-model rows.

## Non-goals

- No iroh/QUIC dependency, socket, or network I/O in M4-A.
- No token-by-token engine streaming (`Engine` API unchanged); only the wire frame type and
  validation for stream chunks is defined.
- No signed manifest distribution/gossip, revocation list, or sequence numbers. M4-A verifies
  a signed manifest wherever a directory yields one; discovery/gossip is M4-B/M4-D.
- No OS keystore/keychain integration (file store only; keychain/revocation stays M4-B+/M6).
- No change to ledger persistence, audit beacon, privacy tiers, or sharding.
- No change to receipt schema; receipts still bind model/engine/messages/output digests.

## Anti-goals (failure modes)

- Storing an Ed25519 seed in a world-readable file, overwriting an existing key during a
  concurrent create race, or printing key material in errors/logs.
- Accepting an unsigned, expired, future-dated, over-long-lived, or structurally invalid
  manifest from a directory.
- Allowing an attacker-controlled length prefix to trigger a huge allocation before bounds
  checking.
- Two sources of truth for message/content limits (core vs net vs gateway).
- Breaking existing M3 behavior: mock demo, real llama.cpp demo/serve/bench, receipts,
  ledger settlement, gateway JSON/SSE contract.

## Constraints

- Rust 1.96.1, edition 2024, `#![forbid(unsafe_code)]`, no new heavyweight dependencies.
  New crate uses existing workspace crates (`tensornet-crypto`, `thiserror`, `uuid`,
  `getrandom`, plus `libc`/`rustix` for `O_NOFOLLOW`/`O_NONBLOCK` and effective-UID checks);
  all are already in the workspace dependency tree.
- `tensornet-core` stays pure data/validation (no I/O, no clock, no crypto dependency).
- Dependencies point downward: core <- crypto <- net <- node <- gateway/cli.
- Wire compatibility: postcard remains the only canonical encoding; trailing bytes rejected.
- Disk is tight (~8 GiB free); avoid unnecessary dependency growth.
- Every commit is reviewed by a subagent before commit; all gates must be clean
  (`fmt`, `clippy -D warnings`, `test --workspace`, `doc -D warnings`, real engine tests).

## Approaches considered

### A. Transport-agnostic foundation first (chosen)

New `tensornet-identity` crate for file key storage; manifest signing/verification inside
`tensornet-net::manifest`; framed contract inside `tensornet-net::wire` operating on generic
async byte streams; core gains shared message limits; CLI opts into persistent identity via
`--identity-key`.

- Pros: no QUIC coupling, reusable by any future transport (iroh, tests, relays); layering
  matches existing `ReceiptBody` (core) / `SignedReceipt` (crypto) patterns; easy to test with
  in-memory duplex streams; smallest dependency footprint.
- Cons: `NodeManifest` type changes ripple to node/gateway tests (small, contained: 15 uses in
  net+node).
- Why chosen: maximizes reuse and minimizes rework in M4-B; matches the "build stable
  contract before transport" discipline.

### B. Put identity, signing, and framing inside `tensornet-cli` / `tensornet-node`

- Pros: fewer crates/types touched.
- Cons: key storage has filesystem I/O and cannot be reused by future node daemon/SDK without
  depending on CLI; framing buried in node cannot be reused by remote transport; layering
  violations.
- Rejected.

### C. Jump directly to iroh endpoints; derive identity/manifest/framing from iroh

- Pros: visible P2P sooner.
- Cons: ties TensorNet `NodeId` and frame format to iroh's key/stream API; iroh streams are
  byte streams anyway, so framing is still needed; rework likely when gossip/streaming arrive;
  adds large dependency tree while disk is tight; no offline testability of manifest/wire
  contract.
- Rejected for M4-A (still the plan for M4-B).

### Manifest type placement

Considered moving `NodeManifest` to `tensornet-core` and signing helpers to `tensornet-crypto`
(parallel to `ReceiptBody`/`SignedReceipt`). Rejected for M4-A: `NodeManifest` holds
`DeviceProfile`/`ModelProfile` (core) but is exclusively a network directory object; keeping
it in `tensornet-net::manifest` with `tensornet-crypto` signature calls avoids widening core
and keeps signing next to the directory/wire contract. If layer-sharded manifests need it in
core later, moving is mechanical.

## Design

### 1. Message limits in `tensornet-core` (single source of truth)

Add to `tensornet_core::protocol` (re-exported from crate root):

- `MAX_MESSAGES: usize = 64`
- `MAX_MESSAGE_CONTENT_BYTES: usize = 256 * 1024` (per message content)
- `MAX_TOTAL_CONTENT_BYTES: usize = 1024 * 1024` (sum of content bytes across messages)
- `MAX_MODEL_ID_BYTES: usize = 64`
- `validate_model_id(&str) -> Result<(), CoreError>`: 1..=64 ASCII bytes of
  `[A-Za-z0-9._-]` matching the GGUF manifest model-id rule.
- `CoreError::InvalidModelId(String)`.
- `validate_messages` additionally enforces the three limits above (after existing checks),
  with clear error messages naming the limit.

`tensornet-llama::manifest` reuses `core::validate_model_id` (keeping its public function as a
thin wrapper so existing API stays stable and both agree by construction).

Also in `tensornet-core::ids`: replace `RequestId`'s derived `Deserialize` with a validating
implementation that goes through `RequestId::parse` (serialization format is unchanged:
postcard length-prefixed string), and add `RequestId::validate(&self) -> Result<(), CoreError>`
so already-constructed values can be re-checked at boundaries. This guarantees no decoded
request id (wire frame, receipt, anything) can be empty, over 128 bytes, or non-ASCII.

### 2. `tensornet-identity` crate

- Depends on `tensornet-crypto`, `thiserror`, `uuid`, `getrandom`, plus `libc` and `rustix`
  (workspace, transitive already) for `O_NOFOLLOW`/`O_NONBLOCK` and effective-UID checks. No
  tokio/async.
- Seed generation: `create` obtains a fresh 32-byte seed directly from `getrandom::fill`,
  persists those bytes, and builds the returned identity with `Identity::from_seed`. We do
  **not** add a seed-export or generate-with-seed API to `tensornet-crypto`; `Identity`'s
  private seed stays private and `tensornet-identity` owns the only place a new seed is
  written to disk.
- File format (38 bytes, exact): magic `TNID` (4) || version `u16` big-endian (`1`) || seed
  (32). No trailing bytes. Exact-length check before constructing `Identity::from_seed`.
- `IdentityStoreError` (thiserror): `Io { path, source }`, `InvalidFormat(String)`,
  `InsecurePermissions { path, mode }`, `InsecureDirectory { path, reason }`,
  `WrongOwner { path, uid, expected }`, `NotRegularFile(PathBuf)`, `AlreadyExists(PathBuf)`,
  `MissingFileName(PathBuf)`, `Random(String)`.
- `load(path)` (Unix): reject symlink/non-regular file (`symlink_metadata` + handle metadata),
  require file owner == effective UID and no group/other permission bits (`mode & 0o077 == 0`;
  created `0600`), require the immediate parent directory to be owned by the effective UID and
  not group/other writable (`mode & 0o022 == 0`), open with
  `O_NOFOLLOW | O_NONBLOCK` (`ELOOP` maps to `NotRegularFile`), and compare the opened
  descriptor's `dev`/`ino` with the initial `lstat` metadata to close symlink/FIFO/swap races;
  read at most 39 bytes, require exact 38-byte length, parse magic/version, return `Identity`.
- `create(path)`: fail with `AlreadyExists` if the target exists (checked via atomic hard link
  below, not just pre-check). Parent directory: if missing, create recursively with mode
  `0700`; if it exists or was created, require it to be a directory owned by the effective
  UID and not group/other writable (`InsecureDirectory` otherwise). Write seed to a unique
  temp file in the same directory opened `create_new` with mode `0600`,
  `set_permissions(0o600)`, `write_all`, `sync_all`. Publish atomically with
  `hard_link(temp, path)` (never overwrites); remove temp on every path; best-effort fsync
  parent directory. If `hard_link` reports `AlreadyExists`, return `AlreadyExists`.
- `load_or_create(path)`: try `load`; on NotFound call `create`; if `create` returns
  `AlreadyExists` (race lost), `load` again. Thus concurrent creators converge on one key.
  Existing loose/insecure files are never silently repaired.
- API returns `Identity` (Debug already prints only node id). Errors never include seed bytes.
- Unit tests: create exact 38-byte format with mode 0600; load returns same `NodeId`; stable
  across reload; `create` never overwrites existing; `load_or_create` idempotent; concurrent
  `load_or_create` (8 threads, barrier) all return the same key and file remains valid; bad
  permissions (0644), wrong magic, wrong version, truncated/empty/oversized payload, symlink,
  directory path, missing file name all rejected; missing parent dirs created 0700; shared or
  group/world-writable parents (`0777`/`0770`/`0722`) rejected for create/load/load_or_create;
  Debug and error renderings contain no seed bytes.

### 3. Signed node manifests (`tensornet-net::manifest`)

Constants: `MANIFEST_SCHEMA_V1 = 1`, `MANIFEST_SIGNING_DOMAIN = b"tensornet.manifest.v1"`,
`DEFAULT_MANIFEST_TTL_MS = 24h`, `MAX_MANIFEST_TTL_MS = 7 days`,
`MAX_MANIFEST_CLOCK_SKEW_MS = 5 min`.

```rust
pub struct NodeManifest {
    pub schema: u16,
    pub node_id: NodeId,
    pub device: DeviceProfile,
    pub models: Vec<ModelProfile>,
    pub engine_digest: Digest,
    pub issued_unix_ms: u64,
    pub expires_unix_ms: u64,
}

pub struct SignedNodeManifest {
    pub manifest: NodeManifest,
    pub signature: Vec<u8>, // 64-byte Ed25519
}
```

- `NodeManifest::validate(&self)`: schema == 1; `memory_mb > 0` and `reserve_mb < memory_mb`;
  `models` non-empty; each model has valid id, `layers > 0`, `weights_mb > 0`,
  `kv_kb_per_token > 0`; no duplicate model ids; `issued_unix_ms > 0`;
  `expires_unix_ms > issued_unix_ms`; `expires - issued <= MAX_MANIFEST_TTL_MS`.
- `SignedNodeManifest::sign(identity, manifest) -> Result<Self, ManifestError>`: require
  `manifest.node_id == identity.node_id()`, validate structure, sign
  `MANIFEST_SIGNING_DOMAIN || postcard(manifest)` (via `codec::encode`), store signature.
- `SignedNodeManifest::verify_at(now_unix_ms) -> Result<(), ManifestError>`: structural
  validation, time checks (`now <= expires`; `issued <= now + skew`, checked with saturating
  arithmetic; errors `Expired` / `NotYetValid`), signature length exactly 64 and Ed25519
  verification with `manifest.node_id` as public key. Variant `InvalidSignatureLength` or
  `InvalidSignature`.
- `unix_ms_now() -> Result<u64, ManifestError>` helper (`SystemTime` since epoch, overflow
  mapped to u64::MAX consistently with worker receipt timestamps).
- `ManifestError` variants (thiserror): `Schema(u16)`, `NodeIdMismatch`, `InvalidDevice(String)`,
  `NoModels`, `InvalidModel(String)`, `DuplicateModel(String)`, `InvalidValidity(String)`,
  `Expired { now, expires }`, `NotYetValid { now, issued }`, `InvalidSignatureLength(usize)`,
  `InvalidSignature`, `Encode(String)`, `Clock(String)`.
- Node integration:
  - `Worker::signed_manifest() -> Result<SignedNodeManifest, NetError>` builds body from its
    identity/device/engine with `issued = now`, `expires = now + DEFAULT_MANIFEST_TTL_MS` and
    signs; `Worker::signed_manifest_at(now_unix_ms)` is the deterministic helper for tests;
    `Worker::manifest_body_at(now) -> Result<NodeManifest, ManifestError>` for tests that
    mutate before re-signing.
  - `LocalNetwork::register(SignedNodeManifest, service)`: verifies `verify_at(unix_ms_now()?)`
    before inserting; duplicates rejected; returns `NetError::InvalidManifest(#[from]
    ManifestError)` on failure. Stores and lists `SignedNodeManifest`.
  - `Directory::manifests() -> Result<Vec<SignedNodeManifest>, NetError>`.
  - `Coordinator`: fetches signed manifests, verifies and converts with one helper
    `verified_manifests_at(signed, now) -> Vec<NodeManifest>` (filters invalid/tampered/expired
    entries instead of trusting or letting them poison digest-conflict checks); `models()` and
    `chat()` use it; channel/network errors still propagate. Unit test with a malicious
    `Directory` returning valid + tampered + expired entries shows only valid entries are used
    and only tampered entries yield `ModelNotHosted`.
  - Existing node tests that mutate manifests re-sign with the owning identity (or the
    advertised identity for the wrong-signer test) so each test still exercises its intended
    receipt/tampering path.

### 4. Framed wire contract v2 (`tensornet-net::wire`)

Wire bytes of one frame (all integers big-endian):

```
[u32 frame_len][u16 version = 2][postcard(WireBody)]
```

`frame_len` counts the version header + body bytes; must be in `2..=MAX_FRAME_BYTES`.

Constants: `WIRE_PROTOCOL_VERSION = 2`, `MAX_FRAME_BYTES = 4 * 1024 * 1024`,
`MAX_OUTPUT_BYTES = 2 * 1024 * 1024`, `MAX_CHUNK_BYTES = 64 * 1024`,
`MAX_REMOTE_ERROR_BYTES = 4096`, `MAX_REQUEST_TOKENS = 1_048_576`,
`MAX_CONTEXT_TOKENS = 16_777_216`.

```rust
pub struct WireFrame { pub version: u16, pub body: WireBody }

pub enum WireBody {
    Request(InferRequest),
    Response(Box<InferResponse>), // boxed to keep frame enum moves small
    Error(RemoteError),
    StreamChunk(StreamChunk),
}

pub struct RemoteError {
    pub request_id: Option<RequestId>,
    pub code: RemoteErrorCode, // InvalidRequest | ModelNotOffered | GenerationFailed | Overloaded | HandlerFailed | Internal
    pub message: String,       // sanitized printable text, 1..=MAX_REMOTE_ERROR_BYTES bytes
}

pub struct StreamChunk { pub request_id: RequestId, pub delta: String }
```

Validation (`WireFrame::validate`):
- version == 2;
- every embedded `RequestId` (request, response, response receipt body, remote error if
  present, stream chunk) passes `RequestId::validate()` (also enforced by validating
  `Deserialize`, belt-and-braces);
- Request: valid model id, `validate_messages` (now bounded), `max_tokens` in
  `1..=MAX_REQUEST_TOKENS`, `context_tokens` in `1..=MAX_CONTEXT_TOKENS`;
- Response: `output.len() <= MAX_OUTPUT_BYTES` (receipt/coordinator checks remain in node);
- Error: message byte length in `1..=MAX_REMOTE_ERROR_BYTES` and contains no Unicode control
  characters (`char::is_control`); constructor `RemoteError::new` replaces control characters
  with spaces, trims, falls back to the code's label if empty, and truncates to
  `MAX_REMOTE_ERROR_BYTES` on a char boundary. `validate` rejects hostile frames that bypassed
  the constructor;
- StreamChunk: `delta.len() <= MAX_CHUNK_BYTES`.

Codec/IO API:
- `encode_frame(&WireFrame) -> Result<Vec<u8>, WireError>`: validates first; encodes body;
  checks total length; writes prefix, version, body. Deterministic.
- `decode_frame(&[u8]) -> Result<WireFrame, WireError>`: requires a complete frame; checks
  prefix/length vs actual length BEFORE decoding; rejects zero/oversized length and unsupported
  version before postcard decoding; rejects trailing bytes; validates decoded body.
- `write_frame<W: AsyncWrite + Unpin>(&mut W, &WireFrame) -> Result<(), WireError>`: encodes
  and `write_all`s the complete frame.
- `read_frame<R: AsyncRead + Unpin>(&mut R) -> Result<Option<WireFrame>, WireError>`: reads the
  4-byte prefix byte-by-byte only as needed to distinguish clean EOF (`Ok(None)`) from a partial
  prefix (`UnexpectedEof`); rejects zero/oversized declared length BEFORE allocating; reads
  exact payload; decodes via `decode_frame`; partial body is `UnexpectedEof`.
- Transport callers own per-operation timeouts (tokio `timeout`); the contract doc requires
  transports to bound every frame read/write and handshake. (M4-B implements this over iroh.)
- `WireError` (thiserror): `Io`, `EmptyFrame`, `FrameTooLarge { len, max }`,
  `LengthMismatch { declared, actual }`, `TruncatedHeader`, `UnexpectedEof`,
  `UnsupportedVersion { got, expected }`, `Encode`, `Decode`, `InvalidFrame(String)`.

LocalNetwork uses the wire contract for its loopback calls, including failures:

- request -> `WireFrame::Request` -> `encode_frame` -> `decode_frame` -> handler;
- handler `Ok(response)` -> `WireFrame::Response` -> `encode_frame` -> `decode_frame`;
- handler `Err(err)` -> map to `RemoteError`: `NetError::Handler(message)` becomes
  `RemoteErrorCode::HandlerFailed` with `request_id = Some(request.request_id)`; any other
  handler error becomes `RemoteErrorCode::Internal` with the error's display text; message is
  built with `RemoteError::new` (sanitized + truncated) and round-tripped as
  `WireFrame::Error` -> `encode_frame` -> `decode_frame`. The caller receives
  `NetError::Remote(RemoteError)` (new variant). `NodeService` implementations keep returning
  `NetError::Handler` for local handler failures, so the two sides stay distinct.

This exercises every frame variant (`Request`, `Response`, `Error`) in the loopback path
without sockets and keeps wire compatibility continuously tested. `NetError` gains
`InvalidManifest(#[from] ManifestError)`, `Wire(#[from] WireError)`, and
`Remote(RemoteError)`. Existing net test expectations for handler failures update to
`NetError::Remote` with `HandlerFailed` + the sanitized message; node direct `handle_infer`
tests keep `NetError::Handler`. Frame read/write timeouts are the transport's responsibility
(M4-B); LocalNetwork is in-process and bounded by encode/decode limits.

### 5. Local swarm and CLI identity

- `tensornet-node::local`:
  - `build_swarm_with_identities(engine, worker_identity: Arc<Identity>, client_identity:
    Arc<Identity>, device, starter_credit, audit_bps) -> Result<LocalSwarm, NodeError>` is the
    core builder; existing `build_swarm_with_engine` generates both identities and delegates;
    `build_local_swarm` unchanged externally.
  - Registration uses `worker.signed_manifest()?`; model profile taken from the signed body.
- `tensornet-cli`:
  - `demo` and `serve` gain `--identity-key <PATH>` (optional). When provided, worker identity
    comes from `tensornet_identity::load_or_create(path)`; client identity stays ephemeral.
    Errors map to miette diagnostics with actionable help (permissions must be `0600`, path
    writable). Without the flag behavior is unchanged (ephemeral, honest print unchanged).
  - Update `LocalSwarm` doc comment: identities are ephemeral unless the caller supplies a
    persistent worker identity.

### 6. Documentation updates

- `docs/protocol.md`: manifest schema + signature/TTL rules, wire v2 frame layout/limits,
  stream chunk semantics (chunk* then terminal Response/Error), identity key file format.
- `docs/architecture.md`: new crate, manifest/wire modules, LocalNetwork wire round-trip,
  CLI identity path, trust boundaries still absent (no transport yet).
- `docs/threat-model.md`: new rows for insecure key files/concurrent creation, unsigned/
  tampered/expired manifests, manifest DoS/clock skew, oversized frames/length-prefix
  allocation, unbounded messages/content, remote error injection; residual gaps (key at rest
  is not passphrase-protected, no revocation/gossip, no OS keystore, no transport yet).
- `docs/roadmap.md`: M4 breakdown updated to show M4-A delivered, M4-B (iroh) next, M4-C
  streaming, M4-D gossip/invitations.
- `README.md`: status mention M4-A foundations, identity flag quick-start example.

## Test plan

- `tensornet-core`: existing tests + new `validate_messages` boundary tests (64/65 messages,
  content 256 KiB ± 1, total 1 MiB ± 1) and `validate_model_id` charset/length tests.
- `tensornet-identity`: all unit tests listed in §2.
- `tensornet-net::manifest`: sign/verify roundtrip, deterministic signature, wrong signer,
  tampered field, wrong schema, zero models, duplicate models, invalid model/device fields,
  TTL=0, TTL>7d, expired, not-yet-valid (future skew), skew boundary accepted, codec roundtrip,
  unix_ms_now sanity.
- `tensornet-net::wire`: roundtrip all four body kinds; deterministic encoding; version
  mismatch; zero/oversized length; length mismatch/trailing; truncated prefix/body; clean EOF
  (`Ok(None)`); multi-frame read; async duplex roundtrip; request/response/error/chunk bound
  rejection; RemoteError sanitization/truncation; no large allocation on hostile length.
- `tensornet-net::tests`: register rejects tampered/expired manifests; list returns signed
  manifests; infer roundtrips through framed wire; existing tests updated to signed manifests.
- `tensornet-node`: existing tests updated to sign manifests; new malicious-directory filtering
  test; persistent identity builder test (same `worker_id` across two builds with same
  identity); CLI error mapping unit tests where applicable.
- `tensornet-cli`: `--help`/clap validation for new flag; automated integration test
  (`crates/tensornet-cli/tests/identity_key.rs`) runs mock `demo --identity-key` twice in a
  private `0700` temp dir, asserts the same worker id and a 38-byte `0600` key; real model
  `demo --model --identity-key` and `serve --identity-key` Ctrl-C cleanup verified manually.
- Real engine ignored tests rerun (`TENSORNET_TEST_GGUF=... -- --ignored`) and CLI bench.
- Gates: fmt check, clippy `-D warnings`, workspace tests, rustdoc `-D warnings`.

## Security analysis (summary)

- Key at rest: file created `0600`, atomic create via hard link, reject symlinks/directories,
  loose permissions (group/other bits), foreign ownership, and shared/group-writable parent
  directories; open with `O_NOFOLLOW | O_NONBLOCK` and re-check `dev`/`ino` against `lstat` to
  close swap/FIFO races; reject malformed lengths/magic/version; no seed in Debug/errors.
  Residual: no passphrase/OS keychain; file readable by same-user processes (documented, M6).
- Manifest trust: signed under distinct domain; signer must equal `manifest.node_id`; bounded
  validity window and skew; local registration and coordinator both verify; invalid directory
  entries filtered before digest-conflict/placement logic so an attacker cannot poison choices
  or cause bogus conflicts. Residual: no revocation/sequence; a stolen key can sign until
  expiry (max 7 days); gossip freshness is M4-D.
- Wire: version checked before body decode; length checked against a 4 MiB cap before any
  allocation; complete-frame/trailing checks; all request fields validated with bounded message
  sizes in core; error text sanitized/truncated. Residual: no encryption/authentication at
  this layer (QUIC/iroh in M4-B), no per-peer rate limiting yet (M4-B/M6).
- No `unsafe`; no secrets logged; no new heavyweight dependencies.

## Open questions / left to the builder

None blocking. Builder may choose exact error wording, module layout inside `tensornet-net`,
and test helper organization, provided public behavior, limits, formats, and invariants above
are preserved.
