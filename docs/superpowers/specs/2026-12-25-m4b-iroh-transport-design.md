# M4-B: iroh/QUIC P2P transport design

Status: approved for implementation (user: "gas, lakukan yg terbaik ...").
Date: 2026-12-25
Milestone: M4-B (real P2P transport)

## Intent and why

M4-A finished the transport-independent foundations: persistent Ed25519 identities, signed
time-bounded node manifests, framed wire v2, and strict validation limits. Nodes still talk
only through the in-process `LocalNetwork`. M4-B makes TensorNet actually peer-to-peer:

1. a worker runs a real iroh/QUIC endpoint whose TLS identity **is** its TensorNet `NodeId`;
2. a coordinator fetches signed node manifests from configured bootstrap peers, verifies them,
   places a request, and sends the inference request over QUIC using the existing wire v2
   frames;
3. the worker verifies limits/timeouts, runs the same `Engine`/`Worker`, and returns the
   signed receipt over QUIC; the coordinator verifies and settles credits exactly as before;
4. `tensornet serve --p2p` exposes this to users so two processes (or two machines) can
   cooperate, with offline/LAN direct mode and an online relay/discovery mode.

## Goals

- New crate `tensornet-iroh` (working name) using iroh `1.7.0` with minimal features
  (`default-features = false`, `features = ["tls-ring"]`), implementing:
  - `Directory + NodeTransport` client (`IrohClient`);
  - `NodeService + ManifestSource` server node (`IrohNode`) with an iroh `Router`;
  - directory protocol on its own ALPN for signed manifest exchange over QUIC;
  - inference over `tensornet-net::wire` v2 frames on a separate ALPN;
  - explicit timeouts, global and per-peer in-flight concurrency limits, bounded directory
    frames, remote error sanitization, and closed-connection/error handling.
- Identity binding: the iroh `SecretKey` is built from the **same** 32-byte Ed25519 seed as the
  TensorNet `Identity`, so `EndpointId` bytes == `NodeId` bytes. TLS authenticates the exact
  key that signs receipts and manifests; no extra binding signature or manifest schema change
  is needed. `tensornet-identity` gains a `NodeKey`/`TransportSecret` API that exposes the seed
  only as an opaque zeroizing transport secret; `Identity` itself still never exposes it.
- Signed manifest bootstrap: a client configured with one or more bootstrap `EndpointAddr`s
  queries them (`ManifestRequest` → `ManifestResponse`), verifies every returned manifest
  (structure, signature, validity at now), requires each bootstrap's own manifest to match
  its endpoint id, deduplicates by node id, and ignores invalid extras. Multiple bootstrap
  operators are supported; one unreachable bootstrap does not block healthy ones.
- Model digests: the fetched signed node manifests include `ModelProfile` digests; the
  coordinator checks conflict-free digests before placement and binds the model digest into
  receipts. Full GGUF artifact transfer/provenance stays out of M4-B (documented honestly).
- CLI: `tensornet serve --p2p` runs a real iroh worker node and a coordinator/gateway backed by
  `IrohClient` (self-bootstrap + optional `--peer <ticket>`), `--p2p-offline` for direct-only
  relays-disabled operation, and prints a copyable peer ticket. Existing non-P2P behavior is
  unchanged.
- Tests: unit tests for directory framing, tickets, limits, identity-key equivalence; real
  in-process two-endpoint QUIC tests over localhost (relay disabled, no external network):
  manifest exchange, end-to-end receipt verification/settlement, tamper rejection, remote
  errors, overload, timeouts, malformed/truncated streams, multiple bootstraps; ignored real
  llama.cpp test over iroh; two-process CLI smoke.

## Non-goals

- No manifest gossip beyond configured bootstraps, no sequence numbers/revocation lists
  (M4-D).
- No token-by-token streaming over the transport yet; `StreamChunk` frames are rejected as
  unexpected on the request/response path (M4-C adds streaming once the engine supports it).
- No GGUF/model artifact download or provenance verification (M6; signed model digests are
  checked, not files).
- No persistent/replicated ledger, no global starter pool, no audit beacon, no TEE/crypto
  tiers, no sharding (M5/M6).
- No OS syscall sandbox for llama-server (M6).
- No connection pooling/multiplexing optimization; M4-B opens one QUIC connection per RPC
  (measure/revisit in M4-C).
- No custom relay server binary or relay deployment; iroh's relay map is configurable in the
  library and defaults to n0 relays in online mode.

## Anti-goals (failure modes)

- Accepting a QUIC peer whose endpoint id differs from the manifest/receipt `NodeId`.
- Trusting manifests returned by a bootstrap without signature/validity verification.
- Letting one unreachable bootstrap block directory reads, or letting invalid extras suppress
  a bootstrap's valid own manifest.
- Unbounded allocation or hanging forever on a hostile/hung peer; missing timeouts around
  connect, frame I/O, or handler work.
- Leaking seed bytes through `Debug`/errors or duplicating the signing seed in a second file.
- Breaking existing wire v2 semantics or M4-A tests.
- Running external relays/DNS in unit tests.

## Research / comparison

### Transport library

- **iroh 1.7.0 (chosen)**: current release, QUIC with Ed25519 endpoint keys (same
  `ed25519-dalek` 3.x as TensorNet), hole punching, relays, DNS/Pkarr discovery, `Router` +
  `ProtocolHandler`, `SendStream`/`RecvStream` implement tokio `AsyncRead`/`AsyncWrite` so
  existing `read_frame`/`write_frame` work directly. MSRV 1.91 (toolchain pinned 1.96.1; bump
  workspace `rust-version` to 1.91). Requires a larger dependency tree (noq, rustls, iroh-relay,
  iroh-dns, reqwest); mitigated with `default-features = false, features = ["tls-ring"]` and
  `cargo clean` before building (disk is tight).
- **iroh 0.95.1**: older MSRV 1.85 but older API and no advantage; rejected.
- **raw quinn + rustls + custom discovery**: less dependency overlap but requires manual TLS
  identity binding, hole punching, relays, and DNS discovery — months of work already solved
  by iroh. Rejected.
- **libp2p**: heavier, less focused on QUIC relay/hole-punch defaults. Rejected.

### Identity binding

- **Same Ed25519 seed for signing and iroh endpoint (chosen)**: `EndpointId == NodeId`;
  QUIC authenticates the exact receipt-signing key; zero protocol changes to manifests or
  receipts. `tensornet-identity` adds `NodeKey { identity, transport_secret }` where
  `TransportSecret` is an opaque zeroizing wrapper around the same seed with redacted Debug;
  existing `load/create/load_or_create` keep returning `Identity`, so no existing caller
  changes. `generate_node_key()` supports ephemeral P2P identity.
- **Separate transport key + signed binding in manifest/handshake**: avoids seed reuse but
  requires a manifest schema change or extra handshake signature, address/binding tests, and
  more state. Rejected as needless complexity; Ed25519 keys are designed to be used across
  protocols with domain separation, and iroh TLS and TensorNet signatures use distinct
  protocols/domains.
- **Derived transport key via HKDF/hash**: still needs an explicit binding and adds a hash
  dependency; rejected.

### Directory protocol placement

- **Separate ALPN + own small framed protocol (chosen)**: keep inference wire v2 untouched;
  directory messages (`ManifestRequest`, `ManifestResponse`, `Error`) use a 256 KiB-capped
  length-prefixed postcard frame with version 1 on `ALPN_DIRECTORY`. Directory/gossip can
  evolve (M4-D) without bumping inference wire; both use the same request-id-free/one-RPC-per-
  connection model.
- **Extend wire v2 with manifest variants / bump to v3**: mixes discovery and inference
  evolution, forces churn in M4-A tests/docs and every peer; rejected.
- **No manifest RPC (static config only)**: cannot fetch signed manifests/models from peers
  and would not exercise signed bootstrap; rejected.

### Connection model

- One QUIC connection per RPC (chosen for M4-B): simplest state machine, clean close semantics,
  no stale connection cache; iroh connection setup is cheap relative to LLM inference and
  directory RPCs are rare. Revisit pooling in M4-C.
- Connection pooling/multiplexing: deferred; adds cache invalidation/retry complexity now.

## Design

### 1. `tensornet-identity`: transport-bound `NodeKey`

Add (existing `load`/`create`/`load_or_create` behavior and 38-byte `TNID` v1 file unchanged):

```rust
pub struct TransportSecret(zeroize::Zeroizing<[u8; 32]>); // Debug redacted, drop zeroizes, as_bytes() -> &[u8;32]
pub struct NodeKey { pub identity: Identity, pub transport_secret: TransportSecret }
pub fn load_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError>;
pub fn create_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError>;
pub fn load_or_create_node_key(path: &Path) -> Result<NodeKey, IdentityStoreError>;
pub fn generate_node_key() -> Result<NodeKey, IdentityStoreError>;
```

- `NodeKey` is built from the same 38-byte seed file; existing functions delegate and return
  only `identity` (dropping/zeroizing the secret).
- `NodeKey` Debug prints only `node_id` (never secret bytes). `generate_node_key` uses
  `getrandom::fill` (same error variant `Random`).
- Tests: file seed == `transport_secret.as_bytes()`; `load` still returns same `NodeId`;
  Debug redaction; `generate_node_key` unique node ids; no seed bytes in Debug/error.

### 2. `tensornet-net`: `ManifestSource` trait

Add transport-agnostic trait:

```rust
#[async_trait]
pub trait ManifestSource: Send + Sync {
    async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError>;
}
```

`tensornet-node` implements it for `Worker` (returns `vec![self.signed_manifest()?]`, freshly
signed at current time, so manifests never expire on a long-running server). `LocalSwarm`
exposes `pub worker: Arc<Worker>` so the CLI can pass the same worker as `NodeService` and
`ManifestSource`.

### 3. `tensornet-iroh` crate

Dependencies: `iroh = { version = "1.7.0", default-features = false, features = ["tls-ring"] }`,
`tensornet-core`, `tensornet-net`, `tokio` (workspace), `serde`, `postcard`, `hex`,
`thiserror`, `async-trait`, `futures-util`; dev-dependencies add `tensornet-crypto`,
`tensornet-engine`, `tensornet-ledger`, `tensornet-llama`, `tensornet-node`,
`tensornet-trust`. (`zeroize` is a direct dependency of `tensornet-identity`, not of
`tensornet-iroh`.) Re-export `iroh::{EndpointAddr, EndpointId, RelayMode, SecretKey, RelayMap}`.

Constants:

- `ALPN_INFERENCE: &[u8] = b"tensornet.infer.v2"` (wire v2 frames)
- `ALPN_DIRECTORY: &[u8] = b"tensornet.directory.v1"` (directory frames)
- `DIRECTORY_VERSION: u16 = 1`, `MAX_DIRECTORY_FRAME_BYTES: usize = 256 * 1024`,
  `MAX_MANIFESTS_PER_RESPONSE: usize = 64`
- `DEFAULT_CONNECT_TIMEOUT = 10s`, `DEFAULT_MANIFEST_TIMEOUT = 15s`,
  `DEFAULT_INFER_TIMEOUT = 150s`, `DEFAULT_IO_TIMEOUT = 10s`, `DEFAULT_CLOSE_GRACE = 2s`,
  `DEFAULT_ONLINE_TIMEOUT = 15s`, `DEFAULT_MAX_IN_FLIGHT = 8`,
  `DEFAULT_MAX_IN_FLIGHT_PER_PEER = 2`
- `PEER_TICKET_PREFIX = "tensornet-peer-v1:"`

Config structs (public fields + defaults/builders):

```rust
#[derive(Clone, Debug)]
pub struct EndpointOptions {
    pub relay_mode: RelayMode,       // default RelayMode::Default
    pub bind_addr: Option<SocketAddr>,
    pub use_n0_discovery: bool,      // default true (N0 preset: relays + DNS/Pkarr lookup)
    pub online_timeout: Duration,    // default 15s; only used when relays are enabled
}
impl EndpointOptions { pub fn offline_direct() -> Self; } // Disabled, false, no relay wait

pub struct IrohServerConfig {
    pub endpoint: EndpointOptions,
    pub io_timeout: Duration,
    pub request_timeout: Duration,
    pub close_grace: Duration,
    pub max_in_flight_requests: usize,
    pub max_in_flight_per_peer: usize,
}
pub struct IrohClientConfig {
    pub endpoint: EndpointOptions,
    pub connect_timeout: Duration,
    pub manifest_timeout: Duration,
    pub infer_timeout: Duration,
    pub straggler_grace: Duration,   // default 1.5 s after first bootstrap answer
    pub directory_timeout: Duration, // default 6 s overall bound per directory query
}
```

Validation at bind/start: all timeouts non-zero, limits >= 1. Endpoint builder:
`Endpoint::builder(if discovery { presets::N0 } else { presets::Minimal })`, then
`.secret_key(secret.clone())`, `.alpns(vec![ALPN_INFERENCE, ALPN_DIRECTORY])` (server; client
also accepts these), `.relay_mode(endpoint.relay_mode.clone())`, optional `.bind_addr(addr)`.
Online/N0 mode uses default relay + DNS/Pkarr discovery; offline mode uses `Minimal` +
`RelayMode::Disabled` and no address lookup (manual addresses only). Errors map to
`IrohError` with typed variants (`Config(String)`, `Bind(String)`, `Connect(String)`,
`Io(String)`, `Timeout(String)`, `Protocol(String)`, `InvalidPeer(String)`).

**Online startup wait:** `Endpoint::bind` returns before a relay is selected or the endpoint
is published, so in any mode with relays enabled (`relay_mode != RelayMode::Disabled`) the
shared bind helper awaits `endpoint.online()` wrapped in `online_timeout` (default 15 s)
before returning. If it times out, the endpoint is closed and bind fails with
`IrohError::Timeout("endpoint did not come online ...")`; the CLI tells the user to check
network/relay access or use `--p2p-offline`. Offline mode (`RelayMode::Disabled`) skips the
online wait entirely (it would pend forever without relays). Only after a successful bind is
the server ticket printed; the ticket is a snapshot (relay URL + addresses at startup) and is
not reprinted if addresses later change. Both `IrohNode` and `IrohClient` use this helper.

#### Directory frame (`directory` module)

Wire bytes: `[u32 BE frame_len][u16 BE version=1][postcard(DirectoryMessage)]`, frame_len
counts version + body and is bounded by `MAX_DIRECTORY_FRAME_BYTES` checked before allocation.

```rust
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum DirectoryMessage {
    ManifestRequest,
    ManifestResponse(Vec<SignedNodeManifest>),
    Error(RemoteError), // reuse sanitized RemoteError from tensornet-net
}
```

Validation: version == 1; response count <= 64; every manifest structurally valid
(`manifest.validate()`) with 64-byte signature; Error mirrors `RemoteError::validate`.
`encode_directory_frame`/`decode_directory_frame`/`read_directory_frame`/`write_directory_frame`
with the same hostile-length/EOF/truncation discipline as wire v2 (clean EOF `Ok(None)`,
zero/oversized length rejected before allocation, partial prefix/body `UnexpectedEof`).
Separate ALPN ensures inference wire v2 stays unchanged.

#### Peer tickets

- `encode_peer_ticket(&EndpointAddr) -> Result<String, IrohError>`: postcard-serialize the
  `EndpointAddr`, hex encode, prefix `tensornet-peer-v1:`. Bounded length (e.g. 8 KiB).
- `decode_peer_ticket(&str) -> Result<EndpointAddr, IrohError>`: strict prefix/hex/postcard
  decode with trailing-byte rejection and size limit; validate `id` is a valid Ed25519 point
  (EndpointAddr deserialize already does).
- Tests: roundtrip direct-only addr and addr with relay + IP; reject wrong prefix, bad hex,
  trailing bytes, huge input.

#### `IrohNode` (server)

```rust
pub struct IrohNode { endpoint: Endpoint, router: Router, node_id: NodeId }
impl IrohNode {
    pub async fn start(
        secret_key: SecretKey,
        config: IrohServerConfig,
        service: Arc<dyn NodeService>,
        manifests: Arc<dyn ManifestSource>,
    ) -> Result<Self, IrohError>;
    pub fn node_id(&self) -> NodeId;          // endpoint id bytes
    pub fn endpoint_id(&self) -> EndpointId;
    pub fn addr(&self) -> EndpointAddr;       // endpoint.addr()
    pub fn endpoint(&self) -> &Endpoint;      // reuse for clients/tests
    pub async fn shutdown(self) -> Result<(), IrohError>;
}
```

- `node_id = NodeId::new(*endpoint.id().as_bytes())`.
- **Start-time binding check**: fetch `manifests.manifests()`; require exactly/at least one
  valid manifest with `manifest.node_id == node_id` (verify_at(now), count <= 64, all
  manifests verified). If not, fail `IrohError::Config` and close endpoint. This guarantees a
  node can only advertise manifests signed by its own QUIC identity.
- Router: `.accept(ALPN_INFERENCE, InferHandler).accept(ALPN_DIRECTORY, DirectoryHandler)
  .spawn()`. Both handlers share `Arc<NodeState>` (service, manifests, limiter, config,
  node_id).
- **Inference handler**: one bi stream per connection. Timeout `io_timeout` for
  `accept_bi`/`read_frame`. First frame must be `WireBody::Request`; decode/validate via
  wire v2. Acquire limiter (global `max_in_flight_requests`, per-peer
  `max_in_flight_per_peer` keyed by remote endpoint id). If full → write
  `WireBody::Error(RemoteError::new(Some(request_id), Overloaded, "too many in-flight
  requests"))`. Otherwise hold a RAII permit while awaiting
  `tokio::time::timeout(request_timeout, service.infer(request))`:
  - `Ok(Ok(resp))` → `Response(Box::new(resp))`;
  - `Ok(Err(NetError::Handler(msg)))` → `Error(HandlerFailed, msg)`;
  - `Ok(Err(other))` → `Error(Internal, other.to_string())`;
  - timeout → `Error(GenerationFailed, "inference request timed out")`;
  - wrong frame variant → sanitized `WireBody::Error(InvalidRequest)` response frame; decode/IO
    failures → close connection with an app error code and return `Ok(())` (no unbounded work).
  Write response with `io_timeout`, `send.finish()`, wait up to `close_grace` for
  `connection.closed()`; after grace call `connection.close(0, b"done")` and return. Permit
  drops before waiting. Any error closes connection cleanly; no panics.
- **Directory handler**: one bi stream per connection. Read one directory frame with
  `io_timeout`; must be `ManifestRequest`. Call `manifests.manifests()` with `io_timeout`?
  (use request_timeout? manifest source is local, use io_timeout via timeout). Validate
  outbound list: count <= 64, every manifest `verify_at(now)` okay, own manifest present
  (node_id == node_id), else respond `Error(Internal, "manifest source returned invalid
  manifests")`. Write `ManifestResponse(list)` with `io_timeout`, finish, close grace.
  Unexpected/hostile frames close connection.
- **Limiter** (`LimitGuard`/`Permit`): `Mutex<{ total: usize, per_peer: BTreeMap<NodeId,
  usize> }>`; `try_acquire(peer)` returns `Option<Permit>`; Drop decrements both counters.
  Poisoned mutex recovered via `into_inner` (no panic in request path). Unit tests: global
  limit, per-peer limit, permit drop releases, different peers independent.
- Shutdown: `router.shutdown().await` (closes endpoint).

#### `IrohClient` (directory + transport)

```rust
pub struct IrohClient {
    endpoint: Endpoint,
    config: IrohClientConfig,
    peers: RwLock<BTreeMap<NodeId, EndpointAddr>>, // bootstraps + dial addresses
}
impl IrohClient {
    pub async fn bind(secret_key: SecretKey, config: IrohClientConfig, bootstraps: Vec<EndpointAddr>) -> Result<Self, IrohError>;
    pub fn endpoint_id(&self) -> EndpointId;
    /// Registers or replaces a peer as both a directory bootstrap and dial address.
    pub fn add_peer(&self, addr: EndpointAddr);
    pub async fn close(&self); // idempotent; safe while Arc clones exist
}
```

- `peers` is a single `BTreeMap<NodeId, EndpointAddr>` guarded by `std::sync::RwLock`
  (poison recovered via `into_inner`). It is seeded from the bootstrap list (duplicate node ids
  keep the latest entry) and updated by `add_peer`, which is idempotent per node id and adds
  the peer to **both** directory bootstrapping and inference dialing; there is no separate
  address-book-only API. `Directory::manifests` snapshots and queries all current peers, so
  peers added after `bind` are queried on the next directory call. For an infer target not in
  `peers`, construct `EndpointAddr::new(EndpointId)` (works with N0 discovery; fails cleanly
  in offline mode with a Connect error).
- `Directory::manifests`:
  - Reject empty bootstraps? Return `Err(NetError::Transport("no bootstrap peers"))`?
    Coordinator with no nodes → error transport; better return empty vec if no bootstraps? CLI
    always adds self; tests always have. Returning `Err(Transport("no bootstrap peers"))` makes
    misconfig clear. Choose error.
  - Query all bootstraps concurrently (`FuturesUnordered`), each fetching
    manifests (`ManifestRequest` → response) with per-query timeout:
    `connect_timeout` for connect, `manifest_timeout` for stream request/response. Require
    response:
    * `ManifestResponse(list)`: verify count/structure/signature/validity at now; drop invalid
      entries; require at least one valid manifest with `node_id == bootstrap.id bytes`;
      if none → this bootstrap fails (`Protocol` error).
    * `Error(remote)` → bootstrap fails.
  - Collect successful bootstrap manifest lists via `FuturesUnordered`; after the first
    success, wait at most `straggler_grace` (default 1.5 s, WAN-safe so a fast local
    self-bootstrap does not cut off a slower remote peer) for remaining peers, and bound the
    whole query by `directory_timeout` (default 6 s), then stop waiting for stragglers
    (dropping their in-flight query futures). If none succeeded, return
    `NetError::Transport` summarizing errors; otherwise merge into `BTreeMap<NodeId,
    SignedNodeManifest>` (if same node appears multiple times, keep the one with the greatest
    `issued_unix_ms`; tie keep existing). Return values sorted by node id.
  - Invalid extra manifests are ignored, never returned; valid own manifest from bootstrap
    proves its identity. Does not trust manifests without signature/time verification.
- `NodeTransport::infer`:
  - Validate request against wire v2 before dialing? `WireFrame::new(Request).validate()` via
    encode? Use `encode_frame` check or rely on write_frame; write_frame validates and returns
    WireError; map to `NetError::Wire`? NodeTransport returns NetError; use `NetError::Wire`
    for local validation or `Transport`; let `write_frame` error map `NetError::Wire`.
  - Resolve target `EndpointId::from_bytes(node.as_bytes()).map_err(|_| NetError::Transport("invalid node id"))?`;
    addr = addresses.get(node).cloned().unwrap_or_else(|| EndpointAddr::new(endpoint_id)).
  - `connect_timeout` around `endpoint.connect(addr, ALPN_INFERENCE)`; on failure `NetError::Transport`.
  - `infer_timeout` wraps open_bi + `write_frame(Request)` + `send.finish()` + `read_frame`:
    expect `Response(resp)` with matching request_id (else `Transport("response request id mismatch")`),
    `Error(remote)` → `NetError::Remote(remote)`, `StreamChunk` or other → `NetError::Transport("unexpected frame")`,
    EOF before response → `NetError::Transport("connection closed before response")`.
    Wire decode errors → `NetError::Wire`; read errors → `NetError::Transport`.
  - Close connection with `conn.close(0u32.into(), b"done")` on all paths (best effort).
  - Timeouts map to `NetError::Transport("connect timed out")` / `"inference request timed out"`.
- `IrohClient::fetch_manifests_from(addr)` is an internal helper exercised through
  `Directory::manifests` (integration tests use raw directory servers for hostile peers); one
  connection per RPC.

### 4. CLI `serve --p2p`

Flags on `Serve`:

- `--p2p`: enable real iroh transport mode (default local loopback unchanged).
- `--p2p-offline`: direct-only mode (requires `--p2p`): `EndpointOptions::offline_direct()`
  with optional `--p2p-bind <addr>` override. Without it, online N0 discovery + default relays.
  `--p2p-bind <addr>` (requires `--p2p`) applies **only to the server endpoint**; in offline
  mode the client reuses the same IP with an ephemeral port (so a loopback bind confines both
  sockets; online mode keeps wildcard client sockets for relays). Localhost tests use
  `127.0.0.1:0` because binding all interfaces advertises LAN/IPv6 addresses that are not
  reliably reachable in a single-host sandbox; explicit binds call `clear_ip_transports()`.
- `--peer <TICKET>` (requires `--p2p`, repeatable): bootstrap peer ticket
  (`tensornet-peer-v1:...`). Parsed into `EndpointAddr`s; added as bootstraps/address book.

Behavior when `--p2p`:

1. Node key: `--identity-key <path>` → `load_or_create_node_key(path)`; otherwise
   `generate_node_key()` (ephemeral; note ephemeral id changes each run).
2. Build engine as before (mock or llama). Build `Worker` with identity = `Arc::new(node_key.identity)`,
   device, engine. Start `IrohNode` with `SecretKey::from_bytes(transport_secret.as_bytes())`,
   server config (offline/online), service `Arc<Worker>`, manifests `Arc<Worker>` (via
   `ManifestSource` impl). Start fails if identity/manifest does not match endpoint key.
3. Build `IrohClient` with fresh ephemeral `SecretKey::generate()` (or if no iroh generate? iroh
   re-export; client key not a TensorNet identity), config offline/online, bootstraps =
   `[own iroh_node.addr()] + peer addrs`. Client identity for ledger = `Identity::generate()`.
   Coordinator::new(client_identity, client.clone() as Directory, client.clone() as
   NodeTransport, Ledger::new(), AuditSelector::new(250)?, 100_000).
4. Banner prints model, worker id, transport `iroh (online|offline)`, `ticket
   <encode_peer_ticket(own addr)>` (so another process can `--peer`), and gateway URL. Peers
   listed count.
5. Gateway `serve` as before. Ctrl-C: shutdown gateway, `iroh_node.shutdown().await`,
   `client.close().await`, drop swarm/worker; print shutting down.
6. Error help for iroh errors (bind/connect/ticket invalid/online timeout) and identity
   errors. Online mode waits up to 15 s for `endpoint.online()` before printing the ticket;
   timeout suggests checking relay/network access or using `--p2p-offline`.

`demo` remains loopback (no `--p2p`); `serve` with `--p2p` is the real node.

### 5. Tests and verification

- `tensornet-identity`: NodeKey seed match/Debug redaction/generate uniqueness; existing tests.
- `tensornet-net`: `ManifestSource` for `Worker` (test in node crate).
- `tensornet-iroh` unit tests: directory frame codec/version/limits/hostile length/EOF;
  peer ticket roundtrip/errors; limiter global/per-peer/drop; config validation; key
  equivalence (`Identity::from_seed(seed).node_id().as_bytes() ==
  SecretKey::from_bytes(&seed).public().as_bytes()`); wrong identity node start rejected.
- `tensornet-iroh` integration tests (tokio, localhost, offline direct):
  1. `manifest_exchange_verifies_signature_and_binding`: two worker nodes A/B with MockEngine;
     client bootstraps [A.addr(), B.addr()]; Directory returns both signed manifests (node ids
     == endpoint ids, valid at now, model mock-tiny).
  2. `infer_end_to_end_verifies_receipt_and_settles`: server A Worker; client IrohClient
     directory+transport; Coordinator chat → output matches mock engine, receipt verified,
     worker balance earned, client balance reduced; directory queried over QUIC, request over
     QUIC.
  3. `tampered_output_is_rejected_over_wire`: TamperingService server → coordinator
     ReceiptMismatch, balances unchanged.
  4. `remote_handler_error_and_fallback`: failing server node (lower memory so picked first)
     + good node; coordinator falls back to good node; direct client sees
     `NetError::Remote(HandlerFailed)`.
  5. `overload_and_timeouts`: server `max_in_flight=1` with blocking service; first request
     in-flight, second gets `Remote(Overloaded)`; release completes first; client short
     `infer_timeout` against slow server → Transport timeout; server `request_timeout` with
     client longer timeout → Remote GenerationFailed timeout; server stays healthy after.
  6. `malformed_or_truncated_stream_does_not_kill_server`: raw iroh client sends truncated
     frame / wrong wire body / closes; subsequent normal infer succeeds.
  7. `manifest_tampering_ignored`: raw malicious directory server returns tampered extra
     manifest + valid own manifest → client returns only valid; only tampered → error; wrong
     bootstrap id → error; multiple healthy bootstraps yield both; one unreachable bootstrap
     does not block healthy (with short connect timeout).
  8. `wrong_endpoint_key_cannot_serve_worker_manifest`: `IrohNode::start` with secret B and
     worker A → Config error.
  9. `directory_straggler_and_deadline`: a bound-but-silent UDP blackhole is skipped within
     `straggler_grace` (1.5 s) when a healthy peer answers, a directory with only blackhole
     peers is bounded by `directory_timeout`, and a deliberately delayed (600 ms) healthy
     peer is still returned after a fast peer answers first.
  9. `real_llama_over_iroh` (`#[ignore]`, env `TENSORNET_TEST_GGUF` + server bin): Worker with
     `LlamaServerEngine`, IrohNode, coordinator over IrohClient; greedy output matches
     reference/expected; deterministic; receipt verified. (Optional if compile/disk allows;
     keep if feasible.)
- CLI: unit tests for `--p2p` flag clap validation/ticket decode error mapping; two-process
  smoke: start `serve --p2p --p2p-offline --p2p-bind 127.0.0.1:0` real model node A, start
  mock node B with `--p2p --p2p-offline --p2p-bind 127.0.0.1:0 --peer <ticket A>`, call B
  gateway requesting A's model → response from
  A's worker (x_tensornet.node == A node id, verified true); Ctrl-C cleans endpoints.
- Gates: fmt check, clippy `-D warnings`, workspace tests, rustdoc `-D warnings`, real llama
  ignored tests; docs updated (README, architecture, protocol, threat-model, roadmap M4-B
  done/M4-C next, M4-B spec/plan).

## Security analysis (summary)

- Transport authentication: QUIC/TLS endpoint identity is the same Ed25519 key as `NodeId`;
  `connection.remote_id()` == manifest/receipt signer; server start refuses manifest/endpoint
  mismatch. Receipts still verified by trust layer; transport never bypasses coordinator
  checks.
- Directory trust: every manifest verified (signature/validity/structure) at client; own
  manifest binding per bootstrap; invalid extras dropped; dedupe by latest issue; Coordinator
  filters and verifies again. No revocation/gossip yet (M4-D).
- DoS bounds: directory frame 256 KiB/count 64 checked before allocation; inference wire v2
  limits; connect/manifest/infer/io timeouts; global/per-peer in-flight limits with
  `Overloaded` error; one RPC per connection; close grace; malformed streams close connection
  without crashing service. Residual: no token-bucket rate limit per IP, no connection cap
  beyond iroh/UDP limits; M4-D/M6 hardening.
- Key handling: same seed used for signing + transport; `TransportSecret` zeroizes on drop,
  Debug redacted, no seed in logs/errors; CLI ephemeral unless `--identity-key`.
- No `unsafe` in our crates; iroh/noq dependency tree is third-party native Rust code (no C
  build expected). New dependencies justified by M4-B goal; minimal iroh features.

## Open questions / left to the builder

None blocking. Builder may refine exact error strings, internal module split, and test
helpers, provided public behavior, constants, protocols, timeouts/limits, and invariants above
are preserved.
