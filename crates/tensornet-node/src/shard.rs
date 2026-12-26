//! Worker shard sessions: ownership, quotas, TTL pruning, transcript binding
//! and signed stage receipts.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tensornet_core::{
    DeviceProfile, Digest, ModelProfile, NodeId, RECEIPT_SCHEMA_V1, ReceiptBody, RequestId,
    ShardForwardInput, ShardForwardOutput,
};
use tensornet_crypto::{Identity, ShardTranscript, digest, messages_digest, sign_receipt};
use tensornet_engine::Engine;
use tensornet_engine::shard::{
    ShardCloseRequest, ShardEngine, ShardEngineError, ShardForwardRequest, ShardOpenConfig,
    ShardRollbackRequest,
};
use tensornet_net::shard::{
    MAX_SHARD_OUTPUT_BYTES, ShardClose, ShardFinalize, ShardForward, ShardOpen, ShardRequest,
    ShardResponse, ShardRollback,
};
use tensornet_net::{MAX_REQUEST_TOKENS, NetError, unix_ms_now};

use crate::{NodeError, Worker};

/// Maximum concurrent shard sessions per worker.
pub const MAX_SHARD_SESSIONS: usize = 128;
/// Maximum concurrent shard sessions owned by one remote peer.
pub const MAX_SHARD_SESSIONS_PER_PEER: usize = 16;
/// Idle TTL for worker shard sessions (pruned call-driven).
pub const SHARD_SESSION_TTL: Duration = Duration::from_secs(120);

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ShardSessionKey {
    pub(crate) request_id: RequestId,
    pub(crate) chunk: u32,
}

pub(crate) struct ShardWorkerSession {
    owner: Option<NodeId>,
    last_used: Mutex<Instant>,
    phase: tokio::sync::Mutex<SessionPhase>,
    #[cfg(test)]
    forced_expired: std::sync::atomic::AtomicBool,
}

enum SessionPhase {
    Opening,
    Active(Box<ShardSessionState>),
    Closed,
}

struct ShardSessionState {
    model: ModelProfile,
    layer_lo: u32,
    layer_hi: u32,
    input_transcript: Option<ShardTranscript>,
    output_transcript: ShardTranscript,
    input_digest: Option<Digest>,
    prompt_tokens: Option<u32>,
    saw_prompt: bool,
    saw_forward: bool,
    saw_output: bool,
}

fn lock_sessions(
    worker: &Worker,
) -> std::sync::MutexGuard<'_, BTreeMap<ShardSessionKey, Arc<ShardWorkerSession>>> {
    worker
        .shard_sessions
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lock_instant(mutex: &Mutex<Instant>) -> std::sync::MutexGuard<'_, Instant> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn session_expired(session: &ShardWorkerSession) -> bool {
    #[cfg(test)]
    if session
        .forced_expired
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        return true;
    }
    lock_instant(&session.last_used).elapsed() > SHARD_SESSION_TTL
}

fn new_session(owner: Option<NodeId>, phase: SessionPhase) -> ShardWorkerSession {
    ShardWorkerSession {
        owner,
        last_used: Mutex::new(Instant::now()),
        phase: tokio::sync::Mutex::new(phase),
        #[cfg(test)]
        forced_expired: std::sync::atomic::AtomicBool::new(false),
    }
}

struct SessionMapGuard<'a> {
    worker: &'a Worker,
    key: ShardSessionKey,
    session: Arc<ShardWorkerSession>,
    armed: bool,
}

impl SessionMapGuard<'_> {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for SessionMapGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.worker.remove_if_same(&self.key, &self.session);
        }
    }
}

impl Worker {
    /// Builds a worker with both a whole-model engine and a shard engine.
    ///
    /// The two engines must agree on engine digest and offered model profiles
    /// so manifests and stage receipts are consistent.
    ///
    /// # Errors
    ///
    /// Returns [`NodeError::ShardConfig`] when digests or model lists differ.
    pub fn with_shard_engine(
        identity: Arc<Identity>,
        engine: Arc<dyn Engine>,
        shard_engine: Arc<dyn ShardEngine>,
        device: DeviceProfile,
    ) -> Result<Self, NodeError> {
        if engine.engine_digest() != shard_engine.engine_digest() {
            return Err(NodeError::ShardConfig(
                "shard engine digest does not match engine digest".to_owned(),
            ));
        }
        if engine.models() != shard_engine.models() {
            return Err(NodeError::ShardConfig(
                "shard engine models do not match engine models".to_owned(),
            ));
        }
        Ok(Self {
            identity,
            engine,
            device,
            shard_engine: Some(shard_engine),
            shard_sessions: Mutex::new(BTreeMap::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn force_expire_sessions(&self) {
        let map = lock_sessions(self);
        for session in map.values() {
            session
                .forced_expired
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn touch_session(session: &ShardWorkerSession) {
        *lock_instant(&session.last_used) = Instant::now();
    }

    fn remove_if_same(&self, key: &ShardSessionKey, session: &Arc<ShardWorkerSession>) {
        let mut map = lock_sessions(self);
        if map
            .get(key)
            .is_some_and(|current| Arc::ptr_eq(current, session))
        {
            map.remove(key);
        }
    }

    fn lookup_session(
        &self,
        request_id: &RequestId,
        chunk: u32,
    ) -> Result<Arc<ShardWorkerSession>, NetError> {
        let key = ShardSessionKey {
            request_id: request_id.clone(),
            chunk,
        };
        let map = lock_sessions(self);
        map.get(&key)
            .cloned()
            .ok_or_else(|| NetError::Handler("unknown shard session".to_owned()))
    }

    async fn prune_expired_sessions(&self, engine: &Arc<dyn ShardEngine>) {
        let candidates: Vec<(ShardSessionKey, Arc<ShardWorkerSession>)> = {
            let map = lock_sessions(self);
            map.iter()
                .filter(|(_, session)| session_expired(session))
                .map(|(key, session)| (key.clone(), Arc::clone(session)))
                .collect()
        };
        for (key, session) in candidates {
            let Ok(mut phase) = session.phase.try_lock() else {
                continue;
            };
            if matches!(*phase, SessionPhase::Closed) {
                continue;
            }
            let still_mapped = {
                let map = lock_sessions(self);
                map.get(&key)
                    .is_some_and(|current| Arc::ptr_eq(current, &session))
            };
            if !still_mapped || !session_expired(&session) {
                continue;
            }
            // Keep the Closed map entry until engine.close_shard completes so a
            // concurrent Open cannot create a new engine session that this
            // trailing close would delete. The guard removes it on drop.
            *phase = SessionPhase::Closed;
            let _cleanup = SessionMapGuard {
                worker: self,
                key: key.clone(),
                session: Arc::clone(&session),
                armed: true,
            };
            let _ = engine
                .close_shard(ShardCloseRequest {
                    request_id: key.request_id,
                    chunk: key.chunk,
                })
                .await;
        }
    }

    async fn fail_closed_session(
        &self,
        engine: &Arc<dyn ShardEngine>,
        key: &ShardSessionKey,
        session: &Arc<ShardWorkerSession>,
        phase: &mut SessionPhase,
        message: String,
    ) -> NetError {
        *phase = SessionPhase::Closed;
        let _cleanup = SessionMapGuard {
            worker: self,
            key: key.clone(),
            session: Arc::clone(session),
            armed: true,
        };
        let _ = engine
            .close_shard(ShardCloseRequest {
                request_id: key.request_id.clone(),
                chunk: key.chunk,
            })
            .await;
        NetError::Handler(message)
    }

    /// Handles one shard RPC for an authentic caller (`Some` remote peer id)
    /// or trusted local caller (`None`).
    ///
    /// # Errors
    ///
    /// Returns handler errors for unsupported workers, invalid requests,
    /// ownership/quota violations, session state errors, and engine failures.
    pub async fn handle_shard(
        &self,
        caller: Option<NodeId>,
        request: ShardRequest,
    ) -> Result<ShardResponse, NetError> {
        let Some(engine) = self.shard_engine.as_ref().cloned() else {
            return Err(NetError::Handler("shard RPC is not supported".to_owned()));
        };
        request
            .validate()
            .map_err(|err| NetError::Handler(err.to_string()))?;
        self.prune_expired_sessions(&engine).await;
        match request {
            ShardRequest::Open(open) => self.open_shard_session(&engine, caller, open).await,
            ShardRequest::Forward(forward) => {
                self.forward_shard_request(&engine, caller, forward).await
            }
            ShardRequest::Rollback(rollback) => {
                self.rollback_shard_request(&engine, caller, rollback).await
            }
            ShardRequest::Finalize(finalize) => {
                self.finalize_shard_request(&engine, caller, finalize).await
            }
            ShardRequest::Close(close) => self.close_shard_request(&engine, caller, close).await,
        }
    }

    async fn open_shard_session(
        &self,
        engine: &Arc<dyn ShardEngine>,
        caller: Option<NodeId>,
        open: ShardOpen,
    ) -> Result<ShardResponse, NetError> {
        let mut matches: Vec<ModelProfile> = engine
            .models()
            .into_iter()
            .filter(|model| model.id == open.model)
            .collect();
        let model = if matches.len() == 1 {
            matches.remove(0)
        } else if matches.is_empty() {
            return Err(NetError::Handler(format!(
                "model is not offered by this shard engine: {}",
                open.model
            )));
        } else {
            return Err(NetError::Handler(format!(
                "shard engine offers multiple profiles for model {}",
                open.model
            )));
        };
        let key = ShardSessionKey {
            request_id: open.request_id.clone(),
            chunk: open.chunk,
        };
        let session = {
            let mut map = lock_sessions(self);
            if map.contains_key(&key) {
                return Err(NetError::Handler("shard session already exists".to_owned()));
            }
            if map.len() >= MAX_SHARD_SESSIONS {
                return Err(NetError::Handler(
                    "too many active shard sessions".to_owned(),
                ));
            }
            if let Some(owner) = caller {
                let owned = map
                    .values()
                    .filter(|session| session.owner == Some(owner))
                    .count();
                if owned >= MAX_SHARD_SESSIONS_PER_PEER {
                    return Err(NetError::Handler(
                        "too many shard sessions for peer".to_owned(),
                    ));
                }
            }
            let session = Arc::new(new_session(caller, SessionPhase::Opening));
            map.insert(key.clone(), Arc::clone(&session));
            session
        };
        // Keep the Opening entry covered from reservation until it becomes
        // Active: cancellation while waiting for the phase lock or while the
        // engine opens removes the placeholder for retry/recovery.
        let open_guard = SessionMapGuard {
            worker: self,
            key: key.clone(),
            session: Arc::clone(&session),
            armed: true,
        };
        let mut phase = session.phase.lock().await;
        if matches!(*phase, SessionPhase::Closed) {
            return Err(NetError::Handler("shard session is not active".to_owned()));
        }
        let config = ShardOpenConfig {
            request_id: open.request_id,
            chunk: open.chunk,
            model,
            layer_lo: open.layer_lo,
            layer_hi: open.layer_hi,
            context_tokens: open.context_tokens,
        };
        let opened = match engine.open_shard(config.clone()).await {
            Err(ShardEngineError::SessionExists) => {
                let _ = engine
                    .close_shard(ShardCloseRequest {
                        request_id: config.request_id.clone(),
                        chunk: config.chunk,
                    })
                    .await;
                engine.open_shard(config.clone()).await
            }
            other => other,
        };
        match opened {
            Ok(()) => {
                *phase = SessionPhase::Active(Box::new(ShardSessionState {
                    model: config.model,
                    layer_lo: config.layer_lo,
                    layer_hi: config.layer_hi,
                    input_transcript: if config.layer_lo == 0 {
                        None
                    } else {
                        Some(ShardTranscript::new())
                    },
                    output_transcript: ShardTranscript::new(),
                    input_digest: None,
                    prompt_tokens: None,
                    saw_prompt: false,
                    saw_forward: false,
                    saw_output: false,
                }));
                Self::touch_session(&session);
                drop(phase);
                open_guard.disarm();
                Ok(ShardResponse::Opened)
            }
            Err(err) => {
                *phase = SessionPhase::Closed;
                let _ = engine
                    .close_shard(ShardCloseRequest {
                        request_id: config.request_id.clone(),
                        chunk: config.chunk,
                    })
                    .await;
                drop(phase);
                // open_guard drops here and removes the failed entry.
                Err(NetError::Handler(err.to_string()))
            }
        }
    }

    async fn forward_shard_request(
        &self,
        engine: &Arc<dyn ShardEngine>,
        caller: Option<NodeId>,
        forward: ShardForward,
    ) -> Result<ShardResponse, NetError> {
        let key = ShardSessionKey {
            request_id: forward.request_id.clone(),
            chunk: forward.chunk,
        };
        let session = self.lookup_session(&forward.request_id, forward.chunk)?;
        let mut phase = session.phase.lock().await;
        let (layer_lo, layer_hi, total_layers, saw_prompt) = match &*phase {
            SessionPhase::Active(state) => (
                state.layer_lo,
                state.layer_hi,
                state.model.layers,
                state.saw_prompt,
            ),
            SessionPhase::Opening | SessionPhase::Closed => {
                return Err(NetError::Handler("shard session is not active".to_owned()));
            }
        };
        if session.owner != caller {
            return Err(NetError::Handler("shard session owner mismatch".to_owned()));
        }
        Self::touch_session(&session);

        let prompt_input = matches!(forward.input, ShardForwardInput::Prompt { .. });
        let prompt_digest = match &forward.input {
            ShardForwardInput::Prompt { messages } => {
                if layer_lo != 0 || saw_prompt {
                    return Err(NetError::Handler(
                        "invalid shard input for stage".to_owned(),
                    ));
                }
                match messages_digest(messages) {
                    Ok(digest) => digest,
                    Err(err) => {
                        return Err(self
                            .fail_closed_session(
                                engine,
                                &key,
                                &session,
                                &mut phase,
                                format!("messages digest failed: {err}"),
                            )
                            .await);
                    }
                }
            }
            ShardForwardInput::Tokens { ids } => {
                if layer_lo != 0 || !saw_prompt {
                    return Err(NetError::Handler(
                        "invalid shard input for stage".to_owned(),
                    ));
                }
                let _ = ids;
                // No prompt digest for token inputs.
                Digest::default()
            }
            ShardForwardInput::Hidden(_) => {
                if layer_lo == 0 {
                    return Err(NetError::Handler(
                        "invalid shard input for stage".to_owned(),
                    ));
                }
                Digest::default()
            }
        };
        let expected_rows = match &forward.input {
            ShardForwardInput::Prompt { .. } => None,
            ShardForwardInput::Tokens { ids } => Some(
                u32::try_from(ids.len())
                    .map_err(|_| NetError::Handler("too many forward tokens".to_owned()))?,
            ),
            ShardForwardInput::Hidden(tensor) => Some(tensor.rows()),
        };
        let input_transcript = match &forward.input {
            ShardForwardInput::Hidden(tensor) => {
                let Some(base) = ({
                    match &*phase {
                        SessionPhase::Active(state) => state.input_transcript.clone(),
                        _ => None,
                    }
                }) else {
                    return Err(NetError::Handler("shard session is not active".to_owned()));
                };
                let mut updated = base;
                if let Err(err) = updated.update_tensor(tensor) {
                    return Err(self
                        .fail_closed_session(
                            engine,
                            &key,
                            &session,
                            &mut phase,
                            format!("input transcript update failed: {err}"),
                        )
                        .await);
                }
                Some(updated)
            }
            _ => None,
        };

        let output = match engine
            .forward_shard(ShardForwardRequest {
                request_id: forward.request_id,
                chunk: forward.chunk,
                input: forward.input,
            })
            .await
        {
            Ok(output) => output,
            Err(err) => {
                return Err(self
                    .fail_closed_session(engine, &key, &session, &mut phase, err.to_string())
                    .await);
            }
        };
        let is_final = layer_hi == total_layers;
        let validated = validate_forward_output(
            &output,
            is_final,
            prompt_input,
            expected_rows,
            if is_final {
                None
            } else {
                match &*phase {
                    SessionPhase::Active(state) => Some(state.output_transcript.clone()),
                    _ => None,
                }
            },
        );
        let (output_transcript, stored_prompt_tokens) = match validated {
            Ok(value) => value,
            Err(message) => {
                return Err(self
                    .fail_closed_session(engine, &key, &session, &mut phase, message)
                    .await);
            }
        };
        let SessionPhase::Active(state) = &mut *phase else {
            return Err(NetError::Handler("shard session is not active".to_owned()));
        };
        if prompt_input {
            state.input_digest = Some(prompt_digest);
            state.saw_prompt = true;
            state.prompt_tokens = stored_prompt_tokens;
        }
        if let Some(transcript) = input_transcript {
            state.input_transcript = Some(transcript);
        }
        if let Some(transcript) = output_transcript {
            state.output_transcript = transcript;
            state.saw_output = true;
        }
        state.saw_forward = true;
        Self::touch_session(&session);
        drop(phase);
        Ok(ShardResponse::Forward(output))
    }

    async fn rollback_shard_request(
        &self,
        engine: &Arc<dyn ShardEngine>,
        caller: Option<NodeId>,
        rollback: ShardRollback,
    ) -> Result<ShardResponse, NetError> {
        let key = ShardSessionKey {
            request_id: rollback.request_id.clone(),
            chunk: rollback.chunk,
        };
        let session = self.lookup_session(&rollback.request_id, rollback.chunk)?;
        let mut phase = session.phase.lock().await;
        if !matches!(*phase, SessionPhase::Active(_)) {
            return Err(NetError::Handler("shard session is not active".to_owned()));
        }
        if session.owner != caller {
            return Err(NetError::Handler("shard session owner mismatch".to_owned()));
        }
        Self::touch_session(&session);
        if let Err(err) = engine
            .rollback_shard(ShardRollbackRequest {
                request_id: rollback.request_id,
                chunk: rollback.chunk,
                tokens: rollback.tokens,
            })
            .await
        {
            return Err(self
                .fail_closed_session(engine, &key, &session, &mut phase, err.to_string())
                .await);
        }
        Self::touch_session(&session);
        drop(phase);
        Ok(ShardResponse::RolledBack)
    }

    async fn finalize_shard_request(
        &self,
        engine: &Arc<dyn ShardEngine>,
        caller: Option<NodeId>,
        finalize: ShardFinalize,
    ) -> Result<ShardResponse, NetError> {
        let key = ShardSessionKey {
            request_id: finalize.request_id.clone(),
            chunk: finalize.chunk,
        };
        let session = self.lookup_session(&finalize.request_id, finalize.chunk)?;
        let mut phase = session.phase.lock().await;
        match &*phase {
            SessionPhase::Active(_) => {}
            SessionPhase::Opening | SessionPhase::Closed => {
                return Err(NetError::Handler("shard session is not active".to_owned()));
            }
        }
        if session.owner != caller {
            return Err(NetError::Handler("shard session owner mismatch".to_owned()));
        }
        let receipt_result: Result<tensornet_crypto::SignedReceipt, NetError> = (|| {
            let SessionPhase::Active(state) = &*phase else {
                return Err(NetError::Handler("shard session is not active".to_owned()));
            };
            let final_stage = state.layer_hi == state.model.layers;
            let complete = state.saw_forward
                && (state.layer_lo != 0
                    || (state.saw_prompt
                        && state.input_digest.is_some()
                        && state.prompt_tokens.is_some()))
                && (final_stage || state.saw_output);
            if !complete {
                return Err(NetError::Handler("shard session is incomplete".to_owned()));
            }
            if finalize.accepted_tokens == 0 || finalize.accepted_tokens > MAX_REQUEST_TOKENS {
                return Err(NetError::Handler(format!(
                    "accepted_tokens must be 1..={MAX_REQUEST_TOKENS}"
                )));
            }
            let output_digest = if final_stage {
                let Some(text) = &finalize.output_text else {
                    return Err(NetError::Handler(
                        "final stage requires output_text".to_owned(),
                    ));
                };
                if text.len() > MAX_SHARD_OUTPUT_BYTES {
                    return Err(NetError::Handler(
                        "output_text exceeds maximum size".to_owned(),
                    ));
                }
                digest(text.as_bytes())
            } else {
                if finalize.output_text.is_some() {
                    return Err(NetError::Handler(
                        "non-final stage must not provide output_text".to_owned(),
                    ));
                }
                state.output_transcript.finalize()
            };
            let input_digest = if state.layer_lo == 0 {
                state
                    .input_digest
                    .ok_or_else(|| NetError::Handler("shard session is incomplete".to_owned()))?
            } else {
                state
                    .input_transcript
                    .as_ref()
                    .ok_or_else(|| NetError::Handler("shard session is incomplete".to_owned()))?
                    .finalize()
            };
            let mut nonce = [0u8; 16];
            getrandom::fill(&mut nonce)
                .map_err(|err| NetError::Handler(format!("OS random unavailable: {err}")))?;
            let issued_unix_ms = unix_ms_now().map_err(|err| NetError::Handler(err.to_string()))?;
            sign_receipt(
                &self.identity,
                ReceiptBody {
                    schema: RECEIPT_SCHEMA_V1,
                    request_id: finalize.request_id.clone(),
                    chunk: finalize.chunk,
                    layer_lo: state.layer_lo,
                    layer_hi: state.layer_hi,
                    model_digest: state.model.digest,
                    engine_digest: engine.engine_digest(),
                    input_digest,
                    output_digest,
                    accepted_tokens: finalize.accepted_tokens,
                    nonce,
                    issued_unix_ms,
                },
            )
            .map_err(|err| NetError::Handler(err.to_string()))
        })();
        *phase = SessionPhase::Closed;
        let cleanup = SessionMapGuard {
            worker: self,
            key: key.clone(),
            session: Arc::clone(&session),
            armed: true,
        };
        let close_result = engine
            .close_shard(ShardCloseRequest {
                request_id: finalize.request_id,
                chunk: finalize.chunk,
            })
            .await;
        drop(cleanup);
        drop(phase);
        match (receipt_result, close_result) {
            (Ok(receipt), Ok(())) => Ok(ShardResponse::Finalized(receipt)),
            (Ok(_), Err(err)) => Err(NetError::Handler(err.to_string())),
            (Err(err), _) => Err(err),
        }
    }

    async fn close_shard_request(
        &self,
        engine: &Arc<dyn ShardEngine>,
        caller: Option<NodeId>,
        close: ShardClose,
    ) -> Result<ShardResponse, NetError> {
        let key = ShardSessionKey {
            request_id: close.request_id.clone(),
            chunk: close.chunk,
        };
        loop {
            // Re-resolve under the map lock. If the key is absent, insert a
            // Closed tombstone owned by this caller so a concurrent Open is
            // blocked until the unconditional engine close completes; the
            // guard removes the tombstone on every exit (including cancel).
            let (session, tombstone_guard) = {
                let mut map = lock_sessions(self);
                match map.get(&key) {
                    Some(existing) => (Arc::clone(existing), None),
                    None => {
                        let tombstone = Arc::new(new_session(caller, SessionPhase::Closed));
                        let guard = SessionMapGuard {
                            worker: self,
                            key: key.clone(),
                            session: Arc::clone(&tombstone),
                            armed: true,
                        };
                        map.insert(key.clone(), Arc::clone(&tombstone));
                        (tombstone, Some(guard))
                    }
                }
            };
            let mut phase = session.phase.lock().await;
            let still_mapped = {
                let map = lock_sessions(self);
                map.get(&key)
                    .is_some_and(|current| Arc::ptr_eq(current, &session))
            };
            if !still_mapped {
                continue;
            }
            if session.owner != caller {
                return Err(NetError::Handler("shard session owner mismatch".to_owned()));
            }
            match &*phase {
                SessionPhase::Opening | SessionPhase::Active(_) => {
                    *phase = SessionPhase::Closed;
                }
                SessionPhase::Closed => {}
            }
            let cleanup = SessionMapGuard {
                worker: self,
                key: key.clone(),
                session: Arc::clone(&session),
                armed: true,
            };
            let close_result = engine
                .close_shard(ShardCloseRequest {
                    request_id: close.request_id,
                    chunk: close.chunk,
                })
                .await;
            drop(cleanup);
            drop(tombstone_guard);
            drop(phase);
            close_result.map_err(|err| NetError::Handler(err.to_string()))?;
            return Ok(ShardResponse::Closed);
        }
    }
}

fn validate_forward_output(
    output: &ShardForwardOutput,
    is_final: bool,
    prompt_input: bool,
    expected_rows: Option<u32>,
    output_transcript: Option<ShardTranscript>,
) -> Result<(Option<ShardTranscript>, Option<u32>), String> {
    output
        .validate_wire()
        .map_err(|err| format!("shard engine returned invalid output: {err}"))?;
    let (tensor, rows) = match (is_final, &output.hidden, &output.logits) {
        (false, Some(hidden), None) => (hidden, hidden.rows()),
        (true, None, Some(logits)) => (logits, logits.rows()),
        _ => {
            return Err("shard engine returned invalid output".to_owned());
        }
    };
    let prompt_tokens = if prompt_input {
        let Some(count) = output.prompt_tokens else {
            return Err("shard engine returned invalid output".to_owned());
        };
        if count == 0 || count > MAX_REQUEST_TOKENS || count != rows {
            return Err("shard engine returned invalid output".to_owned());
        }
        Some(count)
    } else {
        if output.prompt_tokens.is_some() {
            return Err("shard engine returned invalid output".to_owned());
        }
        let Some(expected) = expected_rows else {
            return Err("shard engine returned invalid output".to_owned());
        };
        if rows != expected {
            return Err("shard engine returned invalid output".to_owned());
        }
        None
    };
    if is_final {
        return Ok((None, prompt_tokens));
    }
    let Some(mut transcript) = output_transcript else {
        return Err("shard engine returned invalid output".to_owned());
    };
    let Some(hidden) = output.hidden.as_ref() else {
        return Err("shard engine returned invalid output".to_owned());
    };
    transcript
        .update_tensor(hidden)
        .map_err(|err| format!("output transcript update failed: {err}"))?;
    let _ = tensor;
    Ok((Some(transcript), prompt_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use tensornet_core::{
        ActivationEncoding, ActivationTensor, ChatMessage, DeviceKind, DeviceProfile,
        GenerateRequest, NodeId, RequestId, ShardForwardInput,
    };
    use tensornet_crypto::{Identity, digest, messages_digest, verify_receipt};
    use tensornet_engine::shard::{
        REFERENCE_MODEL_ID, ReferenceShardEngine, ShardCloseRequest, ShardEngine,
        ShardForwardRequest, ShardOpenConfig, ShardRollbackRequest,
    };
    use tensornet_engine::{Engine, EngineError, Generation};
    use tensornet_net::NetError;
    use tensornet_net::shard::{
        ShardClose, ShardFinalize, ShardForward, ShardForwardOutput, ShardOpen, ShardRequest,
        ShardResponse, ShardRollback,
    };
    use tensornet_trust::verify_chain;

    use crate::{NodeError, Worker};

    fn rid() -> RequestId {
        RequestId::parse("req-worker-shard").expect("id")
    }

    fn caller(byte: u8) -> NodeId {
        NodeId::new([byte; 32])
    }

    fn messages() -> Vec<ChatMessage> {
        vec![ChatMessage::new("user", "hello tensornet")]
    }

    fn device() -> DeviceProfile {
        DeviceProfile {
            kind: DeviceKind::Cpu,
            memory_mb: 4_096,
            reserve_mb: 1_024,
        }
    }

    fn worker() -> (Arc<Worker>, ReferenceShardEngine, NodeId) {
        let shard_engine = ReferenceShardEngine::new();
        let whole: Arc<dyn Engine> = Arc::new(shard_engine.clone());
        let shard: Arc<dyn ShardEngine> = Arc::new(shard_engine.clone());
        let identity = Arc::new(Identity::from_seed([42u8; 32]));
        let node_id = identity.node_id();
        let worker = Worker::with_shard_engine(identity, whole, shard, device()).expect("worker");
        (Arc::new(worker), shard_engine, node_id)
    }

    fn open_req(request_id: &RequestId, chunk: u32, lo: u32, hi: u32) -> ShardRequest {
        ShardRequest::Open(ShardOpen {
            request_id: request_id.clone(),
            chunk,
            model: REFERENCE_MODEL_ID.to_owned(),
            layer_lo: lo,
            layer_hi: hi,
            context_tokens: 8,
        })
    }

    fn prompt_req(request_id: &RequestId, chunk: u32) -> ShardRequest {
        ShardRequest::Forward(ShardForward {
            request_id: request_id.clone(),
            chunk,
            input: ShardForwardInput::Prompt {
                messages: messages(),
            },
        })
    }

    fn tokens_req(request_id: &RequestId, chunk: u32, ids: &[u32]) -> ShardRequest {
        ShardRequest::Forward(ShardForward {
            request_id: request_id.clone(),
            chunk,
            input: ShardForwardInput::Tokens { ids: ids.to_vec() },
        })
    }

    fn hidden_req(request_id: &RequestId, chunk: u32, tensor: ActivationTensor) -> ShardRequest {
        ShardRequest::Forward(ShardForward {
            request_id: request_id.clone(),
            chunk,
            input: ShardForwardInput::Hidden(tensor),
        })
    }

    fn rollback_req(request_id: &RequestId, chunk: u32, tokens: u32) -> ShardRequest {
        ShardRequest::Rollback(ShardRollback {
            request_id: request_id.clone(),
            chunk,
            tokens,
        })
    }

    fn finalize_req(
        request_id: &RequestId,
        chunk: u32,
        accepted_tokens: u32,
        output_text: Option<&str>,
    ) -> ShardRequest {
        ShardRequest::Finalize(ShardFinalize {
            request_id: request_id.clone(),
            chunk,
            accepted_tokens,
            output_text: output_text.map(str::to_owned),
        })
    }

    fn close_req(request_id: &RequestId, chunk: u32) -> ShardRequest {
        ShardRequest::Close(ShardClose {
            request_id: request_id.clone(),
            chunk,
        })
    }

    fn zeros(rows: u32) -> ActivationTensor {
        ActivationTensor::from_f32(
            rows,
            8,
            ActivationEncoding::F32Le,
            &vec![0.0f32; (rows * 8) as usize],
        )
        .expect("tensor")
    }

    fn forward_output(response: ShardResponse) -> ShardForwardOutput {
        match response {
            ShardResponse::Forward(output) => output,
            other => panic!("expected forward, got {other:?}"),
        }
    }

    fn handler_message(error: NetError) -> String {
        match error {
            NetError::Handler(message) => message,
            other => panic!("expected handler error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn open_forward_rollback_finalize_signs_stage_receipt_and_closes_engine() {
        let (worker, engine, node_id) = worker();
        let owner = caller(1);
        let request_id = rid();
        for (chunk, lo, hi) in [(0u32, 0u32, 4u32), (1, 4, 8)] {
            assert_eq!(
                worker
                    .handle_shard(Some(owner), open_req(&request_id, chunk, lo, hi))
                    .await
                    .expect("open"),
                ShardResponse::Opened
            );
        }
        let prompt_out = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt"),
        );
        assert_eq!(prompt_out.prompt_tokens, Some(2));
        let hidden = prompt_out.hidden.expect("hidden");
        assert_eq!((hidden.rows(), hidden.cols()), (2, 8));
        let final_out = forward_output(
            worker
                .handle_shard(Some(owner), hidden_req(&request_id, 1, hidden))
                .await
                .expect("hidden chain"),
        );
        assert_eq!(final_out.prompt_tokens, None);
        let logits = final_out.logits.expect("logits");
        assert_eq!((logits.rows(), logits.cols()), (2, 16));

        // One token forward and rollback, then another token forward.
        let step = forward_output(
            worker
                .handle_shard(Some(owner), tokens_req(&request_id, 0, &[1]))
                .await
                .expect("token step"),
        );
        let hidden1 = step.hidden.expect("hidden1");
        let final_step = forward_output(
            worker
                .handle_shard(Some(owner), hidden_req(&request_id, 1, hidden1))
                .await
                .expect("final step"),
        );
        assert_eq!(final_step.logits.expect("logits").rows(), 1);
        assert_eq!(
            worker
                .handle_shard(Some(owner), rollback_req(&request_id, 0, 1))
                .await
                .expect("rollback 0"),
            ShardResponse::RolledBack
        );
        assert_eq!(
            worker
                .handle_shard(Some(owner), rollback_req(&request_id, 1, 1))
                .await
                .expect("rollback 1"),
            ShardResponse::RolledBack
        );
        let step2 = forward_output(
            worker
                .handle_shard(Some(owner), tokens_req(&request_id, 0, &[2, 3]))
                .await
                .expect("token step 2"),
        );
        let final_step2 = forward_output(
            worker
                .handle_shard(
                    Some(owner),
                    hidden_req(&request_id, 1, step2.hidden.expect("h")),
                )
                .await
                .expect("final step 2"),
        );
        assert_eq!(final_step2.logits.expect("logits").rows(), 2);

        let response0 = worker
            .handle_shard(Some(owner), finalize_req(&request_id, 0, 2, None))
            .await
            .expect("finalize 0");
        let receipt0 = match response0 {
            ShardResponse::Finalized(receipt) => receipt,
            other => panic!("expected receipt, got {other:?}"),
        };
        let response1 = worker
            .handle_shard(
                Some(owner),
                finalize_req(&request_id, 1, 2, Some("honest peer")),
            )
            .await
            .expect("finalize 1");
        let receipt1 = match response1 {
            ShardResponse::Finalized(receipt) => receipt,
            other => panic!("expected receipt, got {other:?}"),
        };
        let model = tensornet_engine::shard::reference_model();
        let engine_digest = ShardEngine::engine_digest(&engine);
        for (receipt, lo, hi, chunk_index) in [(&receipt0, 0u32, 4u32, 0u32), (&receipt1, 4, 8, 1)]
        {
            let body = &receipt.body;
            assert_eq!(receipt.signer, node_id);
            assert_eq!(body.schema, tensornet_core::RECEIPT_SCHEMA_V1);
            assert_eq!(body.request_id, request_id);
            assert_eq!(body.chunk, chunk_index);
            assert_eq!((body.layer_lo, body.layer_hi), (lo, hi));
            assert_eq!(body.model_digest, model.digest);
            assert_eq!(body.engine_digest, engine_digest);
            assert_eq!(body.accepted_tokens, 2);
            assert_ne!(body.nonce, [0u8; 16]);
            verify_receipt(receipt).expect("signature verifies");
        }
        assert_eq!(
            receipt0.body.input_digest,
            messages_digest(&messages()).expect("messages digest")
        );
        assert_eq!(receipt0.body.output_digest, receipt1.body.input_digest);
        assert_eq!(receipt1.body.output_digest, digest(b"honest peer"));
        verify_chain(&request_id, &[receipt0.clone(), receipt1.clone()], Some(8))
            .expect("chain verifies");
        assert_eq!(engine.session_count(), 0);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 0, 2, None))
                    .await
                    .expect_err("repeat finalize")
            ),
            "unknown shard session"
        );
        assert_eq!(
            worker
                .handle_shard(Some(owner), close_req(&request_id, 0))
                .await
                .expect("close after finalize"),
            ShardResponse::Closed
        );
    }

    #[tokio::test]
    async fn input_role_validation_leaves_session_active() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open 0");
        worker
            .handle_shard(Some(owner), open_req(&request_id, 1, 4, 8))
            .await
            .expect("open 1");
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), hidden_req(&request_id, 0, zeros(1)))
                    .await
                    .expect_err("hidden on stage 0")
            ),
            "invalid shard input for stage"
        );
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), tokens_req(&request_id, 1, &[1]))
                    .await
                    .expect_err("tokens on stage 1")
            ),
            "invalid shard input for stage"
        );
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), prompt_req(&request_id, 1))
                    .await
                    .expect_err("prompt on stage 1")
            ),
            "invalid shard input for stage"
        );
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), tokens_req(&request_id, 0, &[1]))
                    .await
                    .expect_err("tokens before prompt")
            ),
            "invalid shard input for stage"
        );
        // Session 0 is still active and accepts its prompt, then rejects a
        // duplicate prompt but accepts tokens afterwards.
        let prompt = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt"),
        );
        assert!(prompt.hidden.is_some());
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), prompt_req(&request_id, 0))
                    .await
                    .expect_err("duplicate prompt")
            ),
            "invalid shard input for stage"
        );
        let tokens = forward_output(
            worker
                .handle_shard(Some(owner), tokens_req(&request_id, 0, &[1, 2]))
                .await
                .expect("tokens after prompt"),
        );
        assert_eq!(tokens.hidden.expect("hidden").rows(), 2);
        // Session 1 remains active and accepts hidden input.
        let hidden = forward_output(
            worker
                .handle_shard(Some(owner), hidden_req(&request_id, 1, zeros(2)))
                .await
                .expect("hidden stage 1"),
        );
        assert_eq!(hidden.logits.expect("logits").rows(), 2);
        assert_eq!(engine.session_count(), 2);
    }

    #[tokio::test]
    async fn owner_hijack_rejected_for_all_ops() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let attacker = caller(2);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 8))
            .await
            .expect("open");
        for request in [
            prompt_req(&request_id, 0),
            tokens_req(&request_id, 0, &[1]),
            rollback_req(&request_id, 0, 1),
            finalize_req(&request_id, 0, 1, Some("x")),
            close_req(&request_id, 0),
        ] {
            assert_eq!(
                handler_message(
                    worker
                        .handle_shard(Some(attacker), request)
                        .await
                        .expect_err("hijack rejected")
                ),
                "shard session owner mismatch"
            );
        }
        // Local/unknown caller also cannot touch a peer-owned session.
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(None, prompt_req(&request_id, 0))
                    .await
                    .expect_err("none caller rejected")
            ),
            "shard session owner mismatch"
        );
        assert_eq!(engine.session_count(), 1);
        let out = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("owner still works"),
        );
        assert!(out.logits.is_some());
        assert_eq!(
            worker
                .handle_shard(Some(owner), close_req(&request_id, 0))
                .await
                .expect("owner close"),
            ShardResponse::Closed
        );
        assert_eq!(engine.session_count(), 0);
    }

    #[tokio::test]
    async fn duplicate_open_and_per_peer_global_quota() {
        let (worker, engine, _) = worker();
        let alice = caller(1);
        let bob = caller(2);
        let request_id = rid();
        worker
            .handle_shard(Some(alice), open_req(&request_id, 0, 0, 1))
            .await
            .expect("open");
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(alice), open_req(&request_id, 0, 0, 1))
                    .await
                    .expect_err("duplicate")
            ),
            "shard session already exists"
        );
        worker
            .handle_shard(Some(alice), close_req(&request_id, 0))
            .await
            .expect("close");
        for chunk in 0..16u32 {
            worker
                .handle_shard(Some(alice), open_req(&request_id, chunk + 10, 0, 1))
                .await
                .expect("alice quota");
        }
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(alice), open_req(&request_id, 100, 0, 1))
                    .await
                    .expect_err("per-peer quota")
            ),
            "too many shard sessions for peer"
        );
        // Bob has his own per-peer quota.
        worker
            .handle_shard(Some(bob), open_req(&request_id, 200, 0, 1))
            .await
            .expect("bob open");
        // Fill global cap 128: alice 16 + bob 1 + peers 3..=8 x16 (96)
        // + peer 9 x15 = 128, then one more owner fails globally.
        let mut next_chunk = 300u32;
        for peer in 3u8..=8 {
            let owner = caller(peer);
            for _ in 0..16 {
                worker
                    .handle_shard(Some(owner), open_req(&request_id, next_chunk, 0, 1))
                    .await
                    .expect("fill global");
                next_chunk += 1;
            }
        }
        for _ in 0..15 {
            worker
                .handle_shard(Some(caller(9)), open_req(&request_id, next_chunk, 0, 1))
                .await
                .expect("fill last global slots");
            next_chunk += 1;
        }
        assert_eq!(engine.session_count(), MAX_SHARD_SESSIONS);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(caller(10)), open_req(&request_id, next_chunk, 0, 1))
                    .await
                    .expect_err("global cap")
            ),
            "too many active shard sessions"
        );
        assert_eq!(engine.session_count(), MAX_SHARD_SESSIONS);
    }

    #[tokio::test]
    async fn ttl_prune_closes_engine_session_and_reopens() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 1))
            .await
            .expect("open");
        assert_eq!(engine.session_count(), 1);
        worker.force_expire_sessions();
        // Any shard call prunes; use Open of a second key.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 1, 0, 1))
            .await
            .expect("open second");
        assert_eq!(engine.session_count(), 1);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), prompt_req(&request_id, 0))
                    .await
                    .expect_err("pruned")
            ),
            "unknown shard session"
        );
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 1))
            .await
            .expect("reopen");
        assert_eq!(engine.session_count(), 2);
    }

    #[tokio::test]
    async fn finalize_terminal_contract() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        // Non-final finalize succeeds only with output_text None.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open 0");
        worker
            .handle_shard(Some(owner), open_req(&request_id, 1, 4, 8))
            .await
            .expect("open 1");
        let step = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt"),
        );
        let final_step = forward_output(
            worker
                .handle_shard(
                    Some(owner),
                    hidden_req(&request_id, 1, step.hidden.expect("h")),
                )
                .await
                .expect("stage1"),
        );
        assert!(final_step.logits.is_some());
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 0, 1, Some("x")))
                    .await
                    .expect_err("non-final output_text")
            ),
            "non-final stage must not provide output_text"
        );
        assert_eq!(engine.session_count(), 1);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 0, 1, None))
                    .await
                    .expect_err("closed by failed finalize")
            ),
            "unknown shard session"
        );
        // Final stage requires output_text.
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 1, 1, None))
                    .await
                    .expect_err("final needs output")
            ),
            "final stage requires output_text"
        );
        assert_eq!(engine.session_count(), 0);
        // Incomplete sessions are terminal too.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 2, 0, 4))
            .await
            .expect("open 2");
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 2, 1, None))
                    .await
                    .expect_err("incomplete")
            ),
            "shard session is incomplete"
        );
        assert_eq!(engine.session_count(), 0);
        // Invalid accepted_tokens is rejected before session lookup.
        assert!(
            worker
                .handle_shard(Some(owner), finalize_req(&request_id, 2, 0, None))
                .await
                .is_err()
        );
        // Successful finalize then repeat finalize + close.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 3, 4, 8))
            .await
            .expect("open 3");
        let hidden = zeros(1);
        worker
            .handle_shard(Some(owner), hidden_req(&request_id, 3, hidden))
            .await
            .expect("hidden");
        let receipt = worker
            .handle_shard(Some(owner), finalize_req(&request_id, 3, 1, Some("ok")))
            .await
            .expect("finalize");
        assert!(matches!(receipt, ShardResponse::Finalized(_)));
        assert_eq!(engine.session_count(), 0);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), finalize_req(&request_id, 3, 1, Some("ok")))
                    .await
                    .expect_err("repeat")
            ),
            "unknown shard session"
        );
        assert_eq!(
            worker
                .handle_shard(Some(owner), close_req(&request_id, 3))
                .await
                .expect("close after finalize"),
            ShardResponse::Closed
        );
    }

    #[tokio::test]
    async fn close_idempotent_and_unconditional_engine_cleanup() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open");
        worker
            .handle_shard(Some(owner), close_req(&request_id, 0))
            .await
            .expect("close");
        assert_eq!(engine.session_count(), 0);
        assert_eq!(
            worker
                .handle_shard(Some(owner), close_req(&request_id, 0))
                .await
                .expect("close idempotent"),
            ShardResponse::Closed
        );
        // Orphan engine session with no worker map entry is cleaned by Close.
        let model = tensornet_engine::shard::reference_model();
        engine
            .open_shard(ShardOpenConfig {
                request_id: request_id.clone(),
                chunk: 9,
                model,
                layer_lo: 0,
                layer_hi: 4,
                context_tokens: 8,
            })
            .await
            .expect("orphan engine session");
        assert_eq!(engine.session_count(), 1);
        assert_eq!(
            worker
                .handle_shard(Some(caller(9)), close_req(&request_id, 9))
                .await
                .expect("absent close cleans engine"),
            ShardResponse::Closed
        );
        assert_eq!(engine.session_count(), 0);
    }

    #[tokio::test]
    async fn engine_errors_fail_closed() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open");
        worker
            .handle_shard(Some(owner), prompt_req(&request_id, 0))
            .await
            .expect("prompt");
        // Rollback beyond KV length is an engine error: session fail-closed.
        assert!(matches!(
            worker
                .handle_shard(Some(owner), rollback_req(&request_id, 0, 100))
                .await,
            Err(NetError::Handler(message)) if message.contains("rollback")
        ));
        assert_eq!(engine.session_count(), 0);
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(owner), prompt_req(&request_id, 0))
                    .await
                    .expect_err("closed")
            ),
            "unknown shard session"
        );
        // Invalid token id passes wire bounds but engine rejects it.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 1, 0, 4))
            .await
            .expect("open 1");
        worker
            .handle_shard(Some(owner), prompt_req(&request_id, 1))
            .await
            .expect("prompt 1");
        assert!(
            worker
                .handle_shard(Some(owner), tokens_req(&request_id, 1, &[16]))
                .await
                .is_err()
        );
        assert_eq!(engine.session_count(), 0);
    }

    #[tokio::test]
    async fn concurrent_open_forward_close_serialized_no_after_close() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        for iteration in 0..20u32 {
            let request_id = RequestId::parse(format!("req-conc-{iteration}")).expect("id");
            let left = worker.handle_shard(Some(owner), open_req(&request_id, 0, 0, 8));
            let right = worker.handle_shard(Some(owner), open_req(&request_id, 0, 0, 8));
            let (a, b) = tokio::join!(left, right);
            let successes = usize::from(a.is_ok()) + usize::from(b.is_ok());
            assert_eq!(successes, 1, "exactly one concurrent open wins");
            assert_eq!(engine.session_count(), 1);
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt");
            let forward = worker.handle_shard(Some(owner), tokens_req(&request_id, 0, &[1]));
            let close = worker.handle_shard(Some(owner), close_req(&request_id, 0));
            let (forward_result, close_result) = tokio::join!(forward, close);
            close_result.expect("close");
            assert!(
                forward_result.is_ok()
                    || matches!(forward_result, Err(NetError::Handler(ref m)) if m == "unknown shard session" || m == "shard session is not active")
            );
            assert_eq!(engine.session_count(), 0);
            // No operation may use the session after close completed.
            assert!(
                worker
                    .handle_shard(Some(owner), tokens_req(&request_id, 0, &[2]))
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn orphan_engine_session_recovered_on_open() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        let model = tensornet_engine::shard::reference_model();
        engine
            .open_shard(ShardOpenConfig {
                request_id: request_id.clone(),
                chunk: 0,
                model,
                layer_lo: 0,
                layer_hi: 4,
                context_tokens: 8,
            })
            .await
            .expect("orphan");
        assert_eq!(engine.session_count(), 1);
        assert_eq!(
            worker
                .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
                .await
                .expect("recovered open"),
            ShardResponse::Opened
        );
        assert_eq!(engine.session_count(), 1);
        let out = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt after recovery"),
        );
        assert!(out.hidden.is_some());
    }

    struct FakeWhole {
        digest: [u8; 32],
        models: Vec<tensornet_core::ModelProfile>,
    }

    #[async_trait::async_trait]
    impl Engine for FakeWhole {
        fn engine_digest(&self) -> [u8; 32] {
            self.digest
        }

        fn models(&self) -> Vec<tensornet_core::ModelProfile> {
            self.models.clone()
        }

        async fn generate(&self, _request: &GenerateRequest) -> Result<Generation, EngineError> {
            Err(EngineError::GenerationFailed("unused".to_owned()))
        }
    }

    #[tokio::test]
    async fn plain_worker_reports_shard_unsupported() {
        let identity = Arc::new(Identity::from_seed([5u8; 32]));
        let whole: Arc<dyn Engine> = Arc::new(tensornet_engine::MockEngine::new());
        let worker = Worker::new(identity, whole, device());
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(caller(1)), open_req(&rid(), 0, 0, 1))
                    .await
                    .expect_err("unsupported")
            ),
            "shard RPC is not supported"
        );
    }

    #[tokio::test]
    async fn non_owner_cannot_close_opening_session() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let attacker = caller(2);
        let key = ShardSessionKey {
            request_id: rid(),
            chunk: 0,
        };
        worker.shard_sessions.lock().expect("map").insert(
            key.clone(),
            Arc::new(new_session(Some(owner), SessionPhase::Opening)),
        );
        assert_eq!(
            handler_message(
                worker
                    .handle_shard(Some(attacker), close_req(&rid(), 0))
                    .await
                    .expect_err("non-owner close")
            ),
            "shard session owner mismatch"
        );
        assert_eq!(worker.shard_sessions.lock().expect("map").len(), 1);
        assert_eq!(
            worker
                .handle_shard(Some(owner), close_req(&rid(), 0))
                .await
                .expect("owner close"),
            ShardResponse::Closed
        );
        assert!(worker.shard_sessions.lock().expect("map").is_empty());
        assert_eq!(engine.session_count(), 0);
    }

    struct Gate {
        enabled: std::sync::atomic::AtomicBool,
        started: tokio::sync::Notify,
        release: tokio::sync::Semaphore,
    }

    impl Gate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                enabled: std::sync::atomic::AtomicBool::new(false),
                started: tokio::sync::Notify::new(),
                release: tokio::sync::Semaphore::new(0),
            })
        }

        fn enable(&self) {
            self.enabled
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }

        fn disable(&self) {
            self.enabled
                .store(false, std::sync::atomic::Ordering::SeqCst);
        }

        async fn block(&self) {
            if self.enabled.load(std::sync::atomic::Ordering::SeqCst) {
                self.started.notify_one();
                let _ = self.release.acquire().await;
            }
        }
    }

    #[derive(Clone)]
    struct GatedShardEngine {
        inner: ReferenceShardEngine,
        open_gate: Arc<Gate>,
        close_gate: Arc<Gate>,
    }

    #[async_trait::async_trait]
    impl ShardEngine for GatedShardEngine {
        fn engine_digest(&self) -> [u8; 32] {
            ShardEngine::engine_digest(&self.inner)
        }

        fn models(&self) -> Vec<tensornet_core::ModelProfile> {
            ShardEngine::models(&self.inner)
        }

        async fn open_shard(
            &self,
            config: ShardOpenConfig,
        ) -> Result<(), tensornet_engine::shard::ShardEngineError> {
            self.open_gate.block().await;
            self.inner.open_shard(config).await
        }

        async fn forward_shard(
            &self,
            request: ShardForwardRequest,
        ) -> Result<ShardForwardOutput, tensornet_engine::shard::ShardEngineError> {
            self.inner.forward_shard(request).await
        }

        async fn rollback_shard(
            &self,
            request: ShardRollbackRequest,
        ) -> Result<(), tensornet_engine::shard::ShardEngineError> {
            self.inner.rollback_shard(request).await
        }

        async fn close_shard(
            &self,
            request: ShardCloseRequest,
        ) -> Result<(), tensornet_engine::shard::ShardEngineError> {
            self.close_gate.block().await;
            self.inner.close_shard(request).await
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn close_retains_map_entry_until_engine_close_finishes() {
        let inner = ReferenceShardEngine::new();
        let open_gate = Gate::new();
        let close_gate = Gate::new();
        let gated = GatedShardEngine {
            inner: inner.clone(),
            open_gate,
            close_gate: Arc::clone(&close_gate),
        };
        let whole: Arc<dyn Engine> = Arc::new(inner.clone());
        let identity = Arc::new(Identity::from_seed([42u8; 32]));
        let worker = Arc::new(
            Worker::with_shard_engine(identity, whole, Arc::new(gated), device()).expect("worker"),
        );
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open");
        close_gate.enable();
        let close_worker = Arc::clone(&worker);
        let close_id = request_id.clone();
        let close_task = tokio::spawn(async move {
            close_worker
                .handle_shard(Some(owner), close_req(&close_id, 0))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), close_gate.started.notified())
            .await
            .expect("close started");
        // While engine close is blocked, a concurrent Open must see the
        // retained Closed map entry instead of creating a new session.
        let duplicate = tokio::time::timeout(
            Duration::from_secs(2),
            worker.handle_shard(Some(owner), open_req(&request_id, 0, 0, 4)),
        )
        .await
        .expect("open does not block")
        .expect_err("open blocked by retained entry");
        assert_eq!(handler_message(duplicate), "shard session already exists");
        close_gate.release.add_permits(1);
        assert_eq!(
            close_task.await.expect("join").expect("close"),
            ShardResponse::Closed
        );
        close_gate.disable();
        // Once close completed, the key can be reopened and works.
        assert_eq!(
            worker
                .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
                .await
                .expect("reopen"),
            ShardResponse::Opened
        );
        let out = forward_output(
            worker
                .handle_shard(Some(owner), prompt_req(&request_id, 0))
                .await
                .expect("prompt after reopen"),
        );
        assert!(out.hidden.is_some());
        assert_eq!(inner.session_count(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancelled_open_and_tombstone_close_release_map_entries() {
        let inner = ReferenceShardEngine::new();
        let open_gate = Gate::new();
        let close_gate = Gate::new();
        let gated = GatedShardEngine {
            inner: inner.clone(),
            open_gate: Arc::clone(&open_gate),
            close_gate: Arc::clone(&close_gate),
        };
        let whole: Arc<dyn Engine> = Arc::new(inner.clone());
        let identity = Arc::new(Identity::from_seed([42u8; 32]));
        let worker = Arc::new(
            Worker::with_shard_engine(identity, whole, Arc::new(gated), device()).expect("worker"),
        );
        let owner = caller(1);
        let request_id = rid();

        // Cancel an Open while the engine open is pending: the Opening entry
        // is removed immediately instead of waiting for TTL.
        open_gate.enable();
        let open_worker = Arc::clone(&worker);
        let open_id = request_id.clone();
        let open_task = tokio::spawn(async move {
            open_worker
                .handle_shard(Some(owner), open_req(&open_id, 0, 0, 4))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), open_gate.started.notified())
            .await
            .expect("open started");
        open_task.abort();
        assert!(open_task.await.expect_err("aborted").is_cancelled());
        assert!(worker.shard_sessions.lock().expect("map").is_empty());
        assert_eq!(inner.session_count(), 0);
        open_gate.disable();
        open_gate.release.add_permits(1);

        // Cancel an absent-key Close while engine close is pending: the
        // tombstone is removed, so the key can be reopened immediately.
        close_gate.enable();
        let close_worker = Arc::clone(&worker);
        let close_id = request_id.clone();
        let close_task = tokio::spawn(async move {
            close_worker
                .handle_shard(Some(owner), close_req(&close_id, 0))
                .await
        });
        tokio::time::timeout(Duration::from_secs(2), close_gate.started.notified())
            .await
            .expect("close started");
        close_task.abort();
        assert!(close_task.await.expect_err("aborted").is_cancelled());
        assert!(worker.shard_sessions.lock().expect("map").is_empty());
        close_gate.disable();
        close_gate.release.add_permits(1);

        assert_eq!(
            worker
                .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
                .await
                .expect("reopen after cancellation"),
            ShardResponse::Opened
        );
        assert_eq!(inner.session_count(), 1);
    }

    #[test]
    fn validate_forward_output_rejects_wrong_role_rows_and_prompt_tokens() {
        let hidden = zeros(2);
        let logits = ActivationTensor::from_f32(2, 16, ActivationEncoding::F32Le, &[0.0f32; 32])
            .expect("logits");
        let ok_nonfinal = ShardForwardOutput {
            hidden: Some(hidden.clone()),
            logits: None,
            prompt_tokens: Some(2),
        };
        assert!(
            validate_forward_output(
                &ok_nonfinal,
                false,
                true,
                None,
                Some(ShardTranscript::new())
            )
            .is_ok()
        );
        let missing_prompt_tokens = ShardForwardOutput {
            hidden: Some(hidden.clone()),
            logits: None,
            prompt_tokens: None,
        };
        assert!(
            validate_forward_output(
                &missing_prompt_tokens,
                false,
                true,
                None,
                Some(ShardTranscript::new())
            )
            .is_err()
        );
        let wrong_rows = ShardForwardOutput {
            hidden: Some(hidden.clone()),
            logits: None,
            prompt_tokens: None,
        };
        assert!(
            validate_forward_output(
                &wrong_rows,
                false,
                false,
                Some(1),
                Some(ShardTranscript::new())
            )
            .is_err()
        );
        let unexpected_prompt_tokens = ShardForwardOutput {
            hidden: Some(hidden.clone()),
            logits: None,
            prompt_tokens: Some(2),
        };
        assert!(
            validate_forward_output(
                &unexpected_prompt_tokens,
                false,
                false,
                Some(2),
                Some(ShardTranscript::new())
            )
            .is_err()
        );
        let final_with_hidden = ShardForwardOutput {
            hidden: Some(hidden),
            logits: None,
            prompt_tokens: None,
        };
        assert!(validate_forward_output(&final_with_hidden, true, false, Some(2), None).is_err());
        let final_logits = ShardForwardOutput {
            hidden: None,
            logits: Some(logits),
            prompt_tokens: None,
        };
        assert!(validate_forward_output(&final_logits, true, false, Some(2), None).is_ok());
    }

    #[tokio::test]
    async fn reopen_after_finalize_and_failed_finalize() {
        let (worker, engine, _) = worker();
        let owner = caller(1);
        let request_id = rid();
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("open");
        worker
            .handle_shard(Some(owner), prompt_req(&request_id, 0))
            .await
            .expect("prompt");
        let receipt = worker
            .handle_shard(Some(owner), finalize_req(&request_id, 0, 2, None))
            .await
            .expect("finalize");
        assert!(matches!(receipt, ShardResponse::Finalized(_)));
        assert_eq!(engine.session_count(), 0);
        // Reopen after successful finalize.
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("reopen after finalize");
        worker
            .handle_shard(Some(owner), prompt_req(&request_id, 0))
            .await
            .expect("prompt again");
        // Failed finalize (non-final with output_text) also releases the key.
        assert!(
            worker
                .handle_shard(Some(owner), finalize_req(&request_id, 0, 2, Some("bad")))
                .await
                .is_err()
        );
        assert_eq!(engine.session_count(), 0);
        worker
            .handle_shard(Some(owner), open_req(&request_id, 0, 0, 4))
            .await
            .expect("reopen after failed finalize");
        worker
            .handle_shard(Some(owner), prompt_req(&request_id, 0))
            .await
            .expect("prompt after failed finalize");
        assert_eq!(engine.session_count(), 1);
    }

    #[test]
    fn constructor_mismatch_digest_or_models_rejected() {
        let identity = Arc::new(Identity::from_seed([1u8; 32]));
        let shard_engine = ReferenceShardEngine::new();
        let shard: Arc<dyn ShardEngine> = Arc::new(shard_engine.clone());
        // Digest mismatch: MockEngine vs reference shard engine.
        let mock: Arc<dyn Engine> = Arc::new(tensornet_engine::MockEngine::new());
        assert!(matches!(
            Worker::with_shard_engine(Arc::clone(&identity), mock, Arc::clone(&shard), device()),
            Err(NodeError::ShardConfig(message)) if message.contains("digest")
        ));
        // Model list mismatch with matching digest.
        let reference_digest = ShardEngine::engine_digest(&shard_engine);
        let fake: Arc<dyn Engine> = Arc::new(FakeWhole {
            digest: reference_digest,
            models: vec![],
        });
        assert!(matches!(
            Worker::with_shard_engine(identity, fake, shard, device()),
            Err(NodeError::ShardConfig(message)) if message.contains("models")
        ));
    }
}
