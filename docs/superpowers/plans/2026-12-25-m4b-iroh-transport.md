# M4-B iroh/QUIC P2P Transport Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make TensorNet peer-to-peer over iroh/QUIC: same Ed25519 key for `NodeId` and iroh endpoint, signed manifest exchange from bootstrap peers, wire v2 inference over QUIC with timeouts and global/per-peer concurrency limits, receipt verification/settlement across endpoints, and `tensornet serve --p2p` CLI mode.

**Architecture:** `tensornet-identity` adds `NodeKey`/`TransportSecret` (same TNID seed, opaque zeroizing secret). `tensornet-net` adds `ManifestSource`; `Worker` implements it and `LocalSwarm` exposes `worker`. New crate `tensornet-iroh` implements `IrohNode` (Router on `ALPN_INFERENCE` wire v2 + `ALPN_DIRECTORY` directory v1), `IrohClient` (`Directory + NodeTransport`), peer tickets, limiter, and offline/online endpoint options. CLI adds `serve --p2p [--p2p-offline] [--peer <ticket>]`.

**Tech Stack:** Rust 1.96.1 (workspace rust-version bumped to 1.91 for iroh 1.7.0), iroh 1.7.0 (`default-features = false, features = ["tls-ring"]`), tokio, async-trait, serde/postcard, futures-util, hex, thiserror, zeroize.

**Spec:** `docs/superpowers/specs/2026-12-25-m4b-iroh-transport-design.md`

## Global Constraints

- Rust edition 2024, `#![forbid(unsafe_code)]` in our crates; no panics on network input; no `unwrap`/`expect` in production paths.
- Existing M4-A APIs/tests remain compatible: `load`/`create`/`load_or_create` still return `Identity`; TNID v1 38-byte format unchanged; wire v2 unchanged (`WIRE_PROTOCOL_VERSION = 2`); inference frames stay v2.
- Constants (exact): `ALPN_INFERENCE = b"tensornet.infer.v2"`, `ALPN_DIRECTORY = b"tensornet.directory.v1"`, `DIRECTORY_VERSION = 1`, `MAX_DIRECTORY_FRAME_BYTES = 256 KiB`, `MAX_MANIFESTS_PER_RESPONSE = 64`, `DEFAULT_CONNECT_TIMEOUT = 10s`, `DEFAULT_MANIFEST_TIMEOUT = 15s`, `DEFAULT_INFER_TIMEOUT = 150s`, `DEFAULT_IO_TIMEOUT = 10s`, `DEFAULT_CLOSE_GRACE = 2s`, `DEFAULT_ONLINE_TIMEOUT = 15s`, `DEFAULT_MAX_IN_FLIGHT = 8`, `DEFAULT_MAX_IN_FLIGHT_PER_PEER = 2`, `PEER_TICKET_PREFIX = "tensornet-peer-v1:"`.
- Online mode (relay_mode != Disabled) awaits `endpoint.online()` with `online_timeout`; timeout closes endpoint and errors. Offline mode (`EndpointOptions::offline_direct()`) skips online wait, uses `presets::Minimal` + `RelayMode::Disabled`; tests never touch external relays/DNS.
- Directory frames: `[u32 BE len][u16 BE version=1][postcard(DirectoryMessage)]`, length checked before allocation, clean EOF `Ok(None)`, partial `UnexpectedEof`, trailing rejected.
- `IrohClient::add_peer` updates a single `RwLock<BTreeMap<NodeId, EndpointAddr>>` used for both directory bootstraps and dialing.
- Before every commit: subagent review; fix findings; gates clean: fmt check, clippy `-D warnings`, workspace tests, rustdoc `-D warnings`, real llama ignored tests.

## Review Focus

1. Endpoint identity binding: server start must reject a secret key whose endpoint id != any own signed manifest `node_id`; sealed test verifies `Identity::from_seed(seed).node_id()` bytes == `SecretKey::from_bytes(&seed).public()` bytes.
2. Hostile directory frames (huge length, truncated, wrong version, >64 manifests, tampered/expired manifests, 63-byte signature, control chars in RemoteError) must fail closed without large allocation/panic; one unreachable bootstrap must not block healthy ones.
3. Server concurrency/timeout: overload returns `Remote(Overloaded)`, permits released on every path (success/error/timeout/cancel), slow handler times out and server stays healthy, malformed/truncated stream closes connection without killing server.
4. Client address/peer logic: `add_peer` after `bind` is queried by Directory and dialable; unknown target uses `EndpointAddr::new(id)`; response request_id mismatch rejected; unexpected frame/EOF handled.
5. CLI `--p2p` lifecycle: identity key + endpoint key consistent; ticket roundtrip; Ctrl-C shuts down router/client cleanly; invalid ticket/online timeout produce actionable errors.

---

### Task 1: `tensornet-identity` NodeKey / TransportSecret

**Files:**
- Modify: `crates/tensornet-identity/src/lib.rs`
- Test: inline tests in same file

**Interfaces:**
- Produces:
  - `pub struct TransportSecret(Zeroizing<[u8; 32]>)` — private bytes zeroized by `zeroize::Zeroizing`, `Debug` prints `TransportSecret(..)`, `pub fn as_bytes(&self) -> &[u8; 32]`; no `Clone`/`Copy`. Read/encoded seed buffers also use `Zeroizing`.
  - `pub struct NodeKey { pub identity: Identity, pub transport_secret: TransportSecret }` — `Debug` prints only `node_id`.
  - `pub fn load_node_key(&Path) -> Result<NodeKey, IdentityStoreError>`
  - `pub fn create_node_key(&Path) -> Result<NodeKey, IdentityStoreError>`
  - `pub fn load_or_create_node_key(&Path) -> Result<NodeKey, IdentityStoreError>`
  - `pub fn generate_node_key() -> Result<NodeKey, IdentityStoreError>`
- Consumes: existing TNID encode/decode, `Identity::from_seed`, `getrandom::fill`.

- [ ] **Step 1: Write failing tests**: `node_key_exposes_same_seed_for_transport` (create_node_key writes TNID v1 38 bytes, `transport_secret.as_bytes() == file[6..]`, `identity.node_id()` matches load); `node_key_debug_redacts_secret` (Debug of NodeKey/TransportSecret contains node_id but not seed hex); `generate_node_key_is_random_and_valid` (two keys differ, identity Debug safe); existing `load`/`create`/`load_or_create` tests still pass unchanged.
- [ ] **Step 2: Implement** by moving existing load/create/load_or_create bodies into `load_node_key`/`create_node_key`/`load_or_create_node_key` (zeroize local seed copies after constructing `NodeKey` where possible), making existing functions return `.identity`. `generate_node_key` fills seed via `getrandom::fill`, returns `NodeKey` with `Identity::from_seed` and `TransportSecret(seed)`.
- [ ] **Step 3: Run `cargo test -p tensornet-identity`; clippy clean.**

### Task 2: `ManifestSource` trait + Worker impl + LocalSwarm.worker

**Files:**
- Modify: `crates/tensornet-net/src/lib.rs`, `crates/tensornet-node/src/lib.rs`, `crates/tensornet-node/src/local.rs`

**Interfaces:**
- Produces:
  - `tensornet_net::ManifestSource` async trait: `async fn manifests(&self) -> Result<Vec<SignedNodeManifest>, NetError>;`
  - `impl ManifestSource for Worker` returning `vec![self.signed_manifest()?]`
  - `LocalSwarm { ..., pub worker: Arc<Worker> }`
- Consumes: existing `Worker::signed_manifest`, `LocalSwarm` builders.

- [ ] **Step 1: Write failing tests** in node: `worker_manifest_source_returns_fresh_valid_manifest` (call `ManifestSource::manifests` on Worker, verify_at(now) and node_id match); local swarm `worker_id == swarm.worker.node_id()` (needs accessor or identity check; use `swarm.worker.signed_manifest().unwrap().manifest.node_id` equals worker_id).
- [ ] **Step 2: Implement** trait in net (re-export at root), impl in node, add `worker` field in `build_swarm_with_identities` and existing builders automatically.
- [ ] **Step 3: Run tests for net/node/cli; clippy clean.**

### Task 3: `tensornet-iroh` crate foundation

**Files:**
- Create: `crates/tensornet-iroh/Cargo.toml`, `src/lib.rs`, `src/directory.rs`, `src/ticket.rs`, `src/endpoint.rs`, `src/limiter.rs`, `src/error.rs`
- Modify: root `Cargo.toml` (member, `rust-version = "1.91"`, workspace deps if needed), `Cargo.lock`

**Interfaces:**
- Produces:
  - `IrohError` (thiserror): `Config(String)`, `Bind(String)`, `Connect(String)`, `Io(String)`, `Timeout(String)`, `Protocol(String)`, `InvalidPeer(String)` (plus `#[from]` where convenient).
  - constants listed in Global Constraints; re-exports `iroh::{EndpointAddr, EndpointId, RelayMap, RelayMode, SecretKey}`.
  - `directory::{DirectoryMessage, encode_directory_frame, decode_directory_frame, read_directory_frame, write_directory_frame}`; `DirectoryMessage` is `pub(crate)` unless tests need.
  - `ticket::{encode_peer_ticket, decode_peer_ticket}` (`PEER_TICKET_PREFIX`; max ticket 8 KiB; postcard + hex).
  - `EndpointOptions`, `IrohServerConfig`, `IrohClientConfig` (public fields as in spec, `Default` impls, `EndpointOptions::offline_direct()`), plus crate-private `bind_endpoint(secret_key, options, alpns) -> Result<Endpoint, IrohError>` with validation (timeouts nonzero, limits>=1 at server/client start), builder selection, `.secret_key`, `.alpns`, `.relay_mode`, optional bind_addr, online wait when `relay_mode != Disabled`.
  - `limiter::Limiter`/`Permit` (crate-private): `new(max_global, max_per_peer)`, `try_acquire(peer: NodeId) -> Option<Permit>`, Drop releases.
- Consumes: `tensornet-net`, `tensornet-crypto`, `tensornet-core`, `tensornet-identity`, iroh 1.7.0, tokio, postcard/hex/serde/thiserror/async-trait/futures-util.

- [ ] **Step 1: Prepare workspace**: bump `workspace.package.rust-version` to `"1.91"`; add `iroh = { version = "1.7.0", default-features = false, features = ["tls-ring"] }` in root `[workspace.dependencies]`; add member `crates/tensornet-iroh`. Run `cargo fetch` / minimal `cargo check -p tensornet-iroh` to confirm iroh builds with tls-ring only.
- [ ] **Step 2: Write failing unit tests**: directory frame roundtrip for ManifestRequest/Response/Error; wrong version, zero/oversize length, length mismatch/trailing, truncated prefix/body, clean async EOF, >64 manifests, 63-byte signature, invalid manifest structure, control-char RemoteError rejected; ticket roundtrip direct-only + relay/IP addr, wrong prefix/bad hex/trailing/huge rejected; limiter global cap, per-peer cap, independent peers, Drop release; key equivalence test (`Identity::from_seed([7;32]).node_id().as_bytes() == SecretKey::from_bytes(&[7;32]).public().as_bytes()`); config validation rejects zero timeouts/limits.
- [ ] **Step 3: Implement** error, directory frame, ticket, endpoint options/bind helper, limiter, and module exports. `DirectoryMessage::ManifestResponse` validates count/structure/64-byte signatures (time/signature verification happens in client/server handlers). Use `postcard` directly for DirectoryMessage body (or `tensornet_core::codec` for trailing rejection; directory codec helper `postcard::from_bytes` may allow trailing? use `tensornet_core::codec::decode` on body after version header, requiring error type mapping to IrohError::Protocol).
- [ ] **Step 4: Run `cargo test -p tensornet-iroh`; clippy clean; record build/disk.**

### Task 4: `IrohNode` server

**Files:**
- Create: `crates/tensornet-iroh/src/server.rs`
- Modify: `crates/tensornet-iroh/src/lib.rs`

**Interfaces:**
- Produces:
  - `pub struct IrohNode` with `start(secret_key: SecretKey, config: IrohServerConfig, service: Arc<dyn NodeService>, manifests: Arc<dyn ManifestSource>) -> Result<Self, IrohError>`, `node_id() -> NodeId`, `endpoint_id() -> EndpointId`, `addr() -> EndpointAddr`, `endpoint() -> &Endpoint`, `shutdown(self) -> Result<(), IrohError>`.
  - implements `ProtocolHandler` for inference and directory ALPNs sharing `Arc<NodeState>`.
- Consumes: `bind_endpoint`, directory frame codec, wire v2 `read_frame`/`write_frame`/`WireFrame`/`WireBody`/`RemoteError`, `Limiter`, `ManifestSource`, `NodeService`.

- [ ] **Step 1: Write failing tests** (in server.rs or integration test file with helper offline config): start with mismatched secret/manifest → `IrohError::Config`; start with matching Worker/MockEngine + offline direct config succeeds, `node_id == worker identity node_id`, endpoint id bytes == node_id bytes; `addr()` contains at least one IP transport addr; shutdown closes.
- [ ] **Step 2: Implement** start validation (list manifests; count<=64; all verify_at(now); own manifest with node_id==node_id present; on failure close endpoint), Router with two handlers. Inference handler: one bi stream, io_timeout on accept_bi/read, only `WireBody::Request`, limiter try_acquire(remote NodeId) else Overloaded Error; timeout(request_timeout, service.infer) mapping; write frame with io_timeout; finish; wait close_grace then close. Directory handler: one bi stream, io_timeout, only `ManifestRequest`; fetch manifests; validate count/signatures/validity at now + own manifest present; respond ManifestResponse or sanitized Internal Error; write/finish/close grace. Malformed/hostile frames close connection with app error code and return Ok(()) without panic. Helper `write_and_close(connection, send, recv, frame_or_dir)`.
- [ ] **Step 3: Run tests; clippy clean.**

### Task 5: `IrohClient` + integration tests

**Files:**
- Create: `crates/tensornet-iroh/src/client.rs`, `crates/tensornet-iroh/tests/transport.rs`
- Modify: `crates/tensornet-iroh/src/lib.rs`, `crates/tensornet-iroh/Cargo.toml` (dev-deps tensornet-node, tensornet-engine, tensornet-ledger, tensornet-trust, tensornet-llama optional ignored test)

**Interfaces:**
- Produces:
  - `pub struct IrohClient` with `bind(secret_key, config, bootstraps: Vec<EndpointAddr>) -> Result<Self, IrohError>`, `endpoint_id()`, `add_peer(&self, addr: EndpointAddr)`, `close(&self)`.
  - `impl Directory for IrohClient`, `impl NodeTransport for IrohClient`.
- Consumes: `bind_endpoint`, directory frames, wire v2 frames, `Directory`, `NodeTransport`, `InferRequest`, `InferResponse`, `NetError`.

- [ ] **Step 1: Write failing integration tests** (offline direct, localhost; helper starts server + client):
  1. manifest exchange two nodes A/B → Directory returns both verified manifests matching endpoint ids.
  2. end-to-end Coordinator chat over IrohClient with Worker/MockEngine → output, receipt verified, balances settled.
  3. tampered output service → ReceiptMismatch, no balance change.
  4. failing node (lower memory) + good node fallback; direct infer on failing returns `NetError::Remote(HandlerFailed)`.
  5. overload (max_in_flight=1 blocking service) → second gets `Remote(Overloaded)`, release completes first; client infer_timeout short → Transport timeout; server request_timeout with client longer → Remote(GenerationFailed timeout); server still healthy.
  6. malformed/truncated raw stream doesn't kill server; subsequent infer succeeds.
  7. malicious directory server returns valid own + tampered extra → only valid returned; only tampered → error; wrong bootstrap id → error; one unreachable bootstrap skipped when healthy present; `add_peer` after bind is picked up by Directory and dialable.
- [ ] **Step 2: Implement** client:
  - `peers: RwLock<BTreeMap<NodeId, EndpointAddr>>` seeded from bootstraps; `add_peer` inserts; directory snapshots.
  - RPC helpers: `fetch_manifests_from(addr)` (connect_timeout connect, manifest_timeout stream/frame, one connection/close), `infer_rpc` (connect_timeout connect, infer_timeout open/write/read, verify response request_id, map Remote/EOF/unexpected frame, close).
  - Directory: require non-empty peers else Transport("no bootstrap peers"); query peers concurrently with `FuturesUnordered`; after first success wait at most `straggler_grace` (1.5 s), whole query bounded by `directory_timeout` (6 s); per bootstrap verify manifests at now (drop invalid extras; require own manifest node_id == bootstrap id), merge by highest issued_unix_ms; if none succeeded error summarizing; return sorted.
  - NodeTransport: resolve EndpointId from NodeId bytes; lookup addr or EndpointAddr::new; send `WireFrame::new(WireBody::Request(request))`; read one frame within timeout; map response/error/wire errors; close conn.
- [ ] **Step 3: Run `cargo test -p tensornet-iroh`; fix flakiness/timeouts; clippy clean.**

### Task 6: CLI `serve --p2p`

**Files:**
- Modify: `crates/tensornet-cli/Cargo.toml`, `crates/tensornet-cli/src/main.rs`
- Test: CLI unit tests + manual two-process smoke

**Interfaces:**
- Produces: Serve flags `--p2p`, `--p2p-offline` (requires p2p), `--p2p-bind <ADDR>` (requires p2p), `--peer <TICKET>` (requires p2p, repeatable); `CliError::from_iroh`; p2p serve builder.
- Consumes: `tensornet_identity::{load_or_create_node_key, generate_node_key}`, `tensornet_iroh::{IrohNode, IrohClient, IrohServerConfig, IrohClientConfig, EndpointOptions, SecretKey, encode_peer_ticket, decode_peer_ticket, RELAY...}`, Worker/MockEngine/LlamaServerEngine, Coordinator, Ledger, AuditSelector.

- [ ] **Step 1: CLI tests**: clap debug_assert with new flags; `CliError::from_iroh` mapping for Config/Timeout/InvalidPeer/Bind/Connect produces actionable help; ticket error mapping.
- [ ] **Step 2: Implement** `run_serve` P2P branch:
  - Parse peer tickets early (before binding engine? validate all).
  - NodeKey from identity-key or generate_node_key; worker identity Arc; engine built; Worker Arc; IrohNode::start(secret from transport_secret, server config online/offline, worker service + manifest source); client key `SecretKey::generate()`; bootstraps = own addr + peer addrs; IrohClient::bind; Coordinator with Directory/Transport = client clones, client identity ephemeral, ledger, audit 250, starter 100_000.
  - Banner: model/worker/transport `iroh (online|offline)`, `ticket <own ticket>`, peer count, gateway URL, usage. Ctrl-C: abort/wait gateway, iroh_node.shutdown().await, client.close().await, print stopping; errors mapped.
  - Non-P2P branch unchanged (existing local swarm); `--peer`/`--p2p-offline` rejected without `--p2p` via clap requires.
- [ ] **Step 3: Run CLI unit tests; manual two-process smoke**:
  - A: `serve --p2p --p2p-offline --p2p-bind 127.0.0.1:0 --model SmolLM2 --llama-server ... --identity-key keyA` (capture ticket).
  - B: `serve --p2p --p2p-offline --p2p-bind 127.0.0.1:0 --identity-key keyB --peer <ticketA>` (mock engine); POST B gateway `/v1/chat/completions` with model `smollm2-...` → verified reply from A, `x_tensornet.node` == A worker id (decode from A banner/ticket); Ctrl-C both; no leftover llama-server/runtime dirs.
  - Also test invalid ticket error and `--p2p` online timeout not run (would touch network); error mapping unit test only.
- [ ] **Step 4: Real llama ignored test over iroh** (env-gated, optional if compile time acceptable): `crates/tensornet-iroh/tests/real_llama.rs` `#[ignore]` starts LlamaServerEngine Worker + IrohNode offline, coordinator over IrohClient; expect `"The capital of France is Paris."`; run with `TENSORNET_TEST_GGUF`.

### Task 7: Docs, gates, reviewed commits

**Files:**
- Modify: `README.md`, `docs/architecture.md`, `docs/protocol.md`, `docs/threat-model.md`, `docs/roadmap.md`
- Add: M4-B spec/plan (this + design)

- [ ] **Step 1: Update docs** per spec: iroh transport architecture, ALPNs, directory frame format, peer ticket, online/offline config, timeouts/limits, identity same-key binding/TransportSecret, CLI P2P flags/quickstart, threat-model rows (transport auth, directory tamper, DoS bounds, residual: no gossip/revocation/rate-limit/artifact fetch), roadmap M4-B done & M4-C next, README status M4-B.
- [ ] **Step 2: Run full gates**: fmt check, clippy `-D warnings`, cargo test --workspace, rustdoc `-D warnings`, real llama ignored tests (M3 + M4-B), CLI two-process smoke, bench.
- [ ] **Step 3: Subagent review before each commit** (identity/net/node commit; iroh crate commit; CLI commit; docs commit — combine where coherent, e.g. 1) identity+net/node, 2) tensornet-iroh, 3) CLI p2p, 4) docs). Fix all findings, rerun gates.
- [ ] **Step 4: Commit** with coherent messages; final `git status` clean.

## Self-review notes

- Spec coverage: identity binding, directory protocol/tickets, endpoint online wait, client peers/add_peer, server handlers/limits/timeouts, CLI P2P, tests, docs all mapped.
- Type consistency: `NodeKey`, `TransportSecret`, `ManifestSource`, `IrohNode`, `IrohClient`, `EndpointOptions`, configs, `encode_peer_ticket/decode_peer_ticket` names match across tasks.
- Review focus tests assigned: identity binding (Task 3/4), hostile directory frames & bootstrap validation (Task 3/5), overload/timeouts/malformed server (Task 5), add_peer/unknown target/request-id mismatch (Task 5), CLI lifecycle/ticket errors (Task 6).

## Delivered record (2026-12-25)

All tasks implemented and verified. Actual commit layout (see `git log`): feature commits cover
Tasks 1-5 (identity/net/node/iroh) and Task 6 (CLI P2P), followed by the M4-B docs commit
(Task 7). Additional review-driven hardening: `zeroize`-backed `TransportSecret`/seed buffers,
`--p2p-bind` flag, loopback bind in tests. Saved test totals at delivery: 155 workspace tests
passing + 5 env-gated ignored (4 llama.cpp + 1 real llama over iroh, all run and passing),
plus the two-process CLI P2P smoke. Post-review hardening: `--p2p-bind` server-only (offline
client uses same IP with ephemeral port), directory straggler grace (1.5 s after first
success) + 6 s overall directory timeout + delayed-peer/blackhole tests, `clear_ip_transports`
for loopback binds,
reader/writer IO error mapping, `IrohClient::close(&self)`, dependency cleanup.
