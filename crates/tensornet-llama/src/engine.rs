//! Supervised `llama-server` child process behind the shared `Engine` trait.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tensornet_core::{Digest, GenerateRequest, ModelProfile, validate_messages};
use tensornet_crypto::digest_domain;
use tensornet_engine::{DeltaSender, Engine, EngineError, Generation};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::http::{StreamingBody, UnixHttpClient};
use crate::manifest::{ModelManifest, derive_model_id, validate_model_id};
use crate::{LlamaError, gguf};

/// Default context window passed to llama-server.
pub const DEFAULT_CTX_SIZE: u32 = 2048;
/// Default time allowed for model load + health check.
pub const DEFAULT_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
/// Default time allowed for one chat completion request.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(120);

const MIN_CTX_SIZE: u32 = 256;
const MAX_CTX_SIZE: u32 = 1_048_576;
const MAX_THREADS: u32 = 256;
const HEALTH_TIMEOUT: Duration = Duration::from_millis(800);
const READY_POLL_INTERVAL: Duration = Duration::from_millis(100);
const LOG_TAIL_LINES: usize = 20;
const LOG_TAIL_MAX_CHARS: usize = 4_000;
/// Maximum length of one SSE line read from llama-server (1 MiB).
const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
/// Maximum accumulated streamed output text (2 MiB, matching wire v2).
const MAX_STREAM_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
/// Length of `tensornet-llama-<uuid>/llama.sock` (including the leading `/`).
const RUNTIME_DIR_AND_SOCKET_BYTES: usize = "tensornet-llama-".len() + 36 + "/llama.sock".len();
/// Conservative budget below the `SUN_LEN` limit (104 on macOS, 108 on Linux).
const SOCKET_PATH_BUDGET: usize = 100;

/// Configuration for a [`LlamaServerEngine`].
#[derive(Clone, Debug)]
pub struct LlamaConfig {
    pub llama_server_bin: PathBuf,
    pub model_path: PathBuf,
    /// Overrides the model id derived from the file name.
    pub model_id: Option<String>,
    pub ctx_size: u32,
    pub threads: u32,
    pub startup_timeout: Duration,
    pub request_timeout: Duration,
    /// Parent directory for private runtime dirs (defaults to the OS temp dir).
    pub runtime_root: Option<PathBuf>,
}

impl LlamaConfig {
    /// Creates a configuration with defaults (`ctx 2048`, up to 8 threads,
    /// 120 s startup and request timeouts) for `llama_server_bin` and `model_path`.
    #[must_use]
    pub fn new(llama_server_bin: impl Into<PathBuf>, model_path: impl Into<PathBuf>) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|parallelism| u32::try_from(parallelism.get()).unwrap_or(4).clamp(2, 8))
            .unwrap_or(4);
        Self {
            llama_server_bin: llama_server_bin.into(),
            model_path: model_path.into(),
            model_id: None,
            ctx_size: DEFAULT_CTX_SIZE,
            threads,
            startup_timeout: DEFAULT_STARTUP_TIMEOUT,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            runtime_root: None,
        }
    }

    #[must_use]
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    #[must_use]
    pub fn with_ctx_size(mut self, ctx_size: u32) -> Self {
        self.ctx_size = ctx_size;
        self
    }

    #[must_use]
    pub fn with_threads(mut self, threads: u32) -> Self {
        self.threads = threads;
        self
    }

    #[must_use]
    pub fn with_startup_timeout(mut self, timeout: Duration) -> Self {
        self.startup_timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    #[must_use]
    pub fn with_runtime_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.runtime_root = Some(root.into());
        self
    }
}

#[derive(Clone, Debug)]
struct ResolvedConfig {
    binary: PathBuf,
    model_path: PathBuf,
    ctx_size: u32,
    threads: u32,
    startup_timeout: Duration,
    request_timeout: Duration,
    runtime_root: PathBuf,
}

struct RunningServer {
    child: Child,
    watchdog: Watchdog,
    runtime_dir: PathBuf,
    log_path: PathBuf,
    client: UnixHttpClient,
}

impl RunningServer {
    fn log_tail(&self) -> String {
        read_log_tail(&self.log_path)
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        self.watchdog.stop();
        let _ = std::fs::remove_dir_all(&self.runtime_dir);
    }
}

/// Shell watchdog that kills `target_pid` if our process dies (even SIGKILL).
///
/// The write end of the pipe is held here; closing it (or process death)
/// triggers the watchdog script. `stop` kills and reaps the watchdog while the
/// pipe is still open, so normal shutdown never signals by pid.
struct Watchdog {
    child: std::process::Child,
    pipe: Option<std::io::PipeWriter>,
}

impl Watchdog {
    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.pipe.take();
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.stop();
    }
}

fn shell_single_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// Spawns a shell watchdog that SIGKILLs `target_pid` and removes
/// `cleanup_dir` when the write end of its stdin pipe closes.
///
/// `Watchdog` holds the write end, so if our process dies without running
/// destructors (SIGKILL/crash), the kernel closes the pipe and the watchdog
/// reaps the orphaned llama-server. Before signalling, the watchdog checks
/// that the pid still belongs to `expected_name` so a recycled pid is never
/// killed by mistake.
fn spawn_watchdog(
    target_pid: u32,
    expected_name: &str,
    cleanup_dir: &Path,
) -> Result<Watchdog, LlamaError> {
    if expected_name.is_empty()
        || !expected_name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(LlamaError::Config(format!(
            "unsafe executable name for watchdog: {expected_name:?}"
        )));
    }
    let (reader, writer) =
        std::io::pipe().map_err(|err| LlamaError::Io(format!("watchdog pipe failed: {err}")))?;
    let dir = cleanup_dir.to_string_lossy();
    let script = format!(
        "while IFS= read -r _; do :; done; \
         if ps -p {target_pid} -o comm= 2>/dev/null | grep -qF -- {expected}; then \
         kill -9 {target_pid} 2>/dev/null; fi; \
         rm -rf -- {dir} 2>/dev/null",
        expected = shell_single_quote(expected_name),
        dir = shell_single_quote(&dir),
    );
    let child = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .stdin(Stdio::from(reader))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| LlamaError::Io(format!("watchdog spawn failed: {err}")))?;
    Ok(Watchdog {
        child,
        pipe: Some(writer),
    })
}

struct Inner {
    manifest: ModelManifest,
    profile: ModelProfile,
    engine_digest: Digest,
    config: ResolvedConfig,
    supervisor: Mutex<Option<RunningServer>>,
}

impl Inner {
    async fn start(config: LlamaConfig) -> Result<Arc<Self>, LlamaError> {
        if !(MIN_CTX_SIZE..=MAX_CTX_SIZE).contains(&config.ctx_size) {
            return Err(LlamaError::Config(format!(
                "ctx_size {} outside {MIN_CTX_SIZE}..={MAX_CTX_SIZE}",
                config.ctx_size
            )));
        }
        if config.threads == 0 || config.threads > MAX_THREADS {
            return Err(LlamaError::Config(format!(
                "threads {} outside 1..={MAX_THREADS}",
                config.threads
            )));
        }
        if config.startup_timeout.is_zero() || config.request_timeout.is_zero() {
            return Err(LlamaError::Config(
                "startup_timeout and request_timeout must be positive".to_owned(),
            ));
        }
        let runtime_root = config
            .runtime_root
            .clone()
            .unwrap_or_else(default_runtime_root);
        if runtime_root.as_os_str().len() + 1 + RUNTIME_DIR_AND_SOCKET_BYTES > SOCKET_PATH_BUDGET {
            return Err(LlamaError::Config(format!(
                "runtime_root {} is too long for a Unix socket path ({} bytes; must leave room for {RUNTIME_DIR_AND_SOCKET_BYTES} bytes within {SOCKET_PATH_BUDGET})",
                runtime_root.display(),
                runtime_root.as_os_str().len()
            )));
        }
        let binary = resolve_executable(&config.llama_server_bin)?;
        let file_name = config
            .model_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                LlamaError::Manifest(format!(
                    "model path has no valid UTF-8 file name: {}",
                    config.model_path.display()
                ))
            })?
            .to_owned();
        let model_id = match &config.model_id {
            Some(id) => {
                validate_model_id(id)?;
                id.clone()
            }
            None => derive_model_id(&file_name),
        };
        let scan = gguf::scan_gguf(&config.model_path)?;
        let manifest = ModelManifest::from_scan(&model_id, &file_name, &scan)?;
        let profile = manifest.profile();
        let binary_digest = file_digest(&binary)?;
        let engine_digest = digest_domain(
            b"tensornet.engine.llama.v1",
            format!(
                "llama-server|{}|ctx={}|threads={}",
                hex::encode(binary_digest),
                config.ctx_size,
                config.threads
            )
            .as_bytes(),
        );
        std::fs::create_dir_all(&runtime_root).map_err(|err| {
            LlamaError::Io(format!(
                "cannot create runtime root {}: {err}",
                runtime_root.display()
            ))
        })?;
        let inner = Arc::new(Self {
            manifest,
            profile,
            engine_digest,
            config: ResolvedConfig {
                binary,
                model_path: config.model_path,
                ctx_size: config.ctx_size,
                threads: config.threads,
                startup_timeout: config.startup_timeout,
                request_timeout: config.request_timeout,
                runtime_root,
            },
            supervisor: Mutex::new(None),
        });
        let server = inner.launch().await?;
        *inner.supervisor.lock().await = Some(server);
        Ok(inner)
    }

    async fn launch(&self) -> Result<RunningServer, LlamaError> {
        let runtime_dir = self
            .config
            .runtime_root
            .join(format!("tensornet-llama-{}", uuid::Uuid::new_v4()));
        {
            use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
            // Create the private directory atomically with mode 0700 (umask
            // may only restrict it further), then force 0700.
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&runtime_dir)
                .map_err(|err| {
                    LlamaError::Io(format!(
                        "cannot create runtime dir {}: {err}",
                        runtime_dir.display()
                    ))
                })?;
            std::fs::set_permissions(&runtime_dir, std::fs::Permissions::from_mode(0o700))
                .map_err(|err| LlamaError::Io(format!("cannot chmod runtime dir: {err}")))?;
        }
        let socket_path = runtime_dir.join("llama.sock");
        let log_path = runtime_dir.join("llama-server.log");
        let log_file = std::fs::File::create(&log_path)
            .map_err(|err| LlamaError::Io(format!("cannot create server log: {err}")))?;
        let log_err = log_file
            .try_clone()
            .map_err(|err| LlamaError::Io(format!("cannot clone server log handle: {err}")))?;

        let mut command = Command::new(&self.config.binary);
        command
            .arg("--model")
            .arg(&self.config.model_path)
            .arg("--host")
            .arg(&socket_path)
            .arg("--no-webui")
            .arg("--alias")
            .arg(&self.manifest.id)
            .arg("--ctx-size")
            .arg(self.config.ctx_size.to_string())
            .arg("--threads")
            .arg(self.config.threads.to_string())
            .arg("--parallel")
            .arg("1")
            .env_clear()
            .env("HOME", &runtime_dir)
            .env("TMPDIR", &runtime_dir)
            .current_dir(&runtime_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .kill_on_drop(true);
        let mut child = command.spawn().map_err(|err| {
            let _ = std::fs::remove_dir_all(&runtime_dir);
            LlamaError::ServerStartup {
                status: format!("spawn failed: {err}"),
                log_tail: String::new(),
            }
        })?;
        let Some(child_pid) = child.id() else {
            let _ = child.start_kill();
            let _ = std::fs::remove_dir_all(&runtime_dir);
            return Err(LlamaError::ServerStartup {
                status: "spawned llama-server has no pid".to_owned(),
                log_tail: String::new(),
            });
        };
        let watchdog_name = self
            .config
            .binary
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();
        let mut watchdog = match spawn_watchdog(child_pid, &watchdog_name, &runtime_dir) {
            Ok(watchdog) => watchdog,
            Err(err) => {
                let _ = child.start_kill();
                let _ = std::fs::remove_dir_all(&runtime_dir);
                return Err(err);
            }
        };
        let client = UnixHttpClient::new(socket_path.clone());
        let deadline = tokio::time::Instant::now() + self.config.startup_timeout;
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|err| LlamaError::Io(format!("wait failed: {err}")))?
            {
                let log_tail = read_log_tail(&log_path);
                watchdog.stop();
                let _ = std::fs::remove_dir_all(&runtime_dir);
                return Err(LlamaError::ServerStartup {
                    status: status.to_string(),
                    log_tail,
                });
            }
            if let Ok(response) = client.get("/health", HEALTH_TIMEOUT).await
                && response.status == 200
                && health_ok(&response.body)
            {
                return Ok(RunningServer {
                    child,
                    watchdog,
                    runtime_dir,
                    log_path,
                    client,
                });
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = child.start_kill();
                watchdog.stop();
                let log_tail = read_log_tail(&log_path);
                let _ = std::fs::remove_dir_all(&runtime_dir);
                return Err(LlamaError::ServerStartup {
                    status: format!("not ready after {}s", self.config.startup_timeout.as_secs()),
                    log_tail,
                });
            }
            tokio::time::sleep(READY_POLL_INTERVAL).await;
        }
    }
}

/// A supervised llama.cpp engine: one GGUF model, one `llama-server` child.
#[derive(Clone)]
pub struct LlamaServerEngine {
    inner: Arc<Inner>,
}

impl LlamaServerEngine {
    /// Scans and pins the model, launches `llama-server`, and waits until healthy.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid configuration, missing binaries, malformed
    /// or digest-mismatched model files, or a server that fails to become ready.
    pub async fn start(config: LlamaConfig) -> Result<Self, LlamaError> {
        let inner = Inner::start(config).await?;
        Ok(Self { inner })
    }

    /// Pinned manifest of the model served by this engine.
    #[must_use]
    pub fn manifest(&self) -> &ModelManifest {
        &self.inner.manifest
    }

    /// Resolved path of the `llama-server` binary being supervised.
    #[must_use]
    pub fn binary_path(&self) -> &Path {
        &self.inner.config.binary
    }

    /// Drops the current server process; the next request starts a fresh one.
    #[cfg(test)]
    pub(crate) async fn kill_backend(&self) {
        let mut guard = self.inner.supervisor.lock().await;
        *guard = None;
    }

    fn validate_request(&self, request: &GenerateRequest) -> Result<(), EngineError> {
        if request.model != self.inner.profile.id {
            return Err(EngineError::ModelNotOffered(request.model.clone()));
        }
        validate_messages(&request.messages)
            .map_err(|err| EngineError::InvalidMessages(err.to_string()))?;
        if request.max_tokens == 0 || request.max_tokens > self.inner.config.ctx_size {
            return Err(EngineError::InvalidMaxTokens {
                max: self.inner.config.ctx_size,
                got: request.max_tokens,
            });
        }
        Ok(())
    }

    fn chat_body(&self, request: &GenerateRequest, stream: bool) -> String {
        build_chat_body(&self.inner.profile.id, request, stream)
    }
}

fn build_chat_body(model: &str, request: &GenerateRequest, stream: bool) -> String {
    let mut body = json!({
        "model": model,
        "messages": request.messages,
        "max_tokens": request.max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "seed": 0,
        "stream": stream,
        "cache_prompt": false
    });
    if stream {
        body["stream_options"] = json!({"include_usage": true});
    }
    body.to_string()
}

#[async_trait]
impl Engine for LlamaServerEngine {
    fn engine_digest(&self) -> Digest {
        self.inner.engine_digest
    }

    fn models(&self) -> Vec<ModelProfile> {
        vec![self.inner.profile.clone()]
    }

    async fn generate(&self, request: &GenerateRequest) -> Result<Generation, EngineError> {
        self.validate_request(request)?;
        let body = self.chat_body(request, false);

        let mut attempt = 0u8;
        loop {
            let mut guard = self.inner.supervisor.lock().await;
            if guard.is_none() {
                let server = self.inner.launch().await.map_err(|err| {
                    EngineError::GenerationFailed(format!("llama-server failed to start: {err}"))
                })?;
                *guard = Some(server);
            }
            let client = guard
                .as_ref()
                .map(|server| server.client.clone())
                .ok_or_else(|| {
                    EngineError::GenerationFailed("llama-server not running".to_owned())
                })?;
            match client
                .post_json(
                    "/v1/chat/completions",
                    &body,
                    self.inner.config.request_timeout,
                )
                .await
            {
                Ok(response) if response.status == 200 => {
                    return parse_chat_completion(&response.body);
                }
                Ok(response) => {
                    let message = extract_error_message(&response.body);
                    if response.status >= 500 && attempt == 0 {
                        *guard = None;
                        attempt += 1;
                        continue;
                    }
                    return Err(EngineError::GenerationFailed(format!(
                        "llama-server HTTP {}: {message}",
                        response.status
                    )));
                }
                Err(err) => {
                    let detail = match guard.as_ref() {
                        Some(server) => format!("{err}; {}", server.log_tail()),
                        None => err.to_string(),
                    };
                    if attempt == 0 {
                        *guard = None;
                        attempt += 1;
                        continue;
                    }
                    return Err(EngineError::GenerationFailed(format!(
                        "llama-server request failed: {detail}"
                    )));
                }
            }
        }
    }

    async fn generate_stream(
        &self,
        request: &GenerateRequest,
        deltas: DeltaSender,
    ) -> Result<Generation, EngineError> {
        self.validate_request(request)?;
        let body = self.chat_body(request, true);
        let mut attempt = 0u8;
        loop {
            let emitted = Arc::new(AtomicBool::new(false));
            let mut guard = self.inner.supervisor.lock().await;
            if guard.is_none() {
                let server = self.inner.launch().await.map_err(|err| {
                    EngineError::GenerationFailed(format!("llama-server failed to start: {err}"))
                })?;
                *guard = Some(server);
            }
            let client = guard
                .as_ref()
                .map(|server| server.client.clone())
                .ok_or_else(|| {
                    EngineError::GenerationFailed("llama-server not running".to_owned())
                })?;
            let outcome = tokio::time::timeout(
                self.inner.config.request_timeout,
                stream_once(
                    &client,
                    &body,
                    self.inner.config.request_timeout,
                    &deltas,
                    &emitted,
                ),
            )
            .await;
            let was_emitted = emitted.load(Ordering::SeqCst);
            match outcome {
                Ok(Ok(generation)) => return Ok(generation),
                Ok(Err(error)) => {
                    let retry = should_retry_stream(attempt, was_emitted, &error);
                    match error {
                        StreamAttemptError::Http { status, message } => {
                            if retry {
                                *guard = None;
                                attempt += 1;
                                continue;
                            }
                            return Err(EngineError::GenerationFailed(format!(
                                "llama-server HTTP {status}: {message}"
                            )));
                        }
                        StreamAttemptError::Transport { detail } => {
                            let detail = match guard.as_ref() {
                                Some(server) => format!("{detail}; {}", server.log_tail()),
                                None => detail,
                            };
                            // The child or its stream broke; drop it so the next
                            // request (or the retry below) starts fresh.
                            *guard = None;
                            if retry {
                                attempt += 1;
                                continue;
                            }
                            return Err(EngineError::GenerationFailed(format!(
                                "llama-server stream failed: {detail}"
                            )));
                        }
                        StreamAttemptError::Generation(error) => return Err(error),
                    }
                }
                Err(_) => {
                    let detail = format!(
                        "stream timed out after {:?}",
                        self.inner.config.request_timeout
                    );
                    let detail = match guard.as_ref() {
                        Some(server) => format!("{detail}; {}", server.log_tail()),
                        None => detail,
                    };
                    let timed_out = StreamAttemptError::Transport {
                        detail: detail.clone(),
                    };
                    let retry = should_retry_stream(attempt, was_emitted, &timed_out);
                    *guard = None;
                    if retry {
                        attempt += 1;
                        continue;
                    }
                    return Err(EngineError::GenerationFailed(format!(
                        "llama-server stream failed: {detail}"
                    )));
                }
            }
        }
    }
}

#[derive(Debug)]
enum StreamAttemptError {
    Http { status: u16, message: String },
    Transport { detail: String },
    Generation(EngineError),
}

/// A streaming attempt may be retried once only if it failed before any
/// delta reached the consumer, on the first attempt, and the failure was an
/// HTTP 5xx or a transport/timeout failure (not a protocol/generation error
/// and never after a consumer disconnect).
fn should_retry_stream(attempt: u8, emitted: bool, error: &StreamAttemptError) -> bool {
    if emitted || attempt != 0 {
        return false;
    }
    match error {
        StreamAttemptError::Http { status, .. } => *status >= 500,
        StreamAttemptError::Transport { .. } => true,
        StreamAttemptError::Generation(_) => false,
    }
}

async fn stream_once(
    client: &UnixHttpClient,
    body: &str,
    open_timeout: Duration,
    deltas: &DeltaSender,
    emitted: &AtomicBool,
) -> Result<Generation, StreamAttemptError> {
    let mut response = client
        .open_json_stream("/v1/chat/completions", body, open_timeout)
        .await
        .map_err(|err| StreamAttemptError::Transport {
            detail: err.to_string(),
        })?;
    if response.status != 200 {
        let status = response.status;
        let bytes = response.body.collect_remaining().await.unwrap_or_default();
        let message = extract_error_message(&bytes);
        return Err(StreamAttemptError::Http { status, message });
    }
    match consume_sse_stream(&mut response.body, deltas, emitted).await {
        Ok(generation) => Ok(generation),
        Err(StreamFailure::Transport(detail)) => Err(StreamAttemptError::Transport { detail }),
        Err(StreamFailure::Generation(error)) => Err(StreamAttemptError::Generation(error)),
    }
}

#[derive(Debug)]
enum StreamFailure {
    Transport(String),
    Generation(EngineError),
}

impl std::fmt::Display for StreamFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(detail) => write!(f, "llama-server stream read failed: {detail}"),
            Self::Generation(error) => error.fmt(f),
        }
    }
}

#[derive(Default)]
struct SseParser {
    data: String,
    has_data: bool,
}

impl SseParser {
    fn push_line(&mut self, line: &str) -> Result<Option<String>, EngineError> {
        if line.is_empty() {
            return Ok(self.dispatch());
        }
        if line.starts_with(':') {
            return Ok(None);
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        if field == "data" {
            let additional = value.len() + usize::from(self.has_data);
            let total = self.data.len().checked_add(additional).ok_or_else(|| {
                EngineError::GenerationFailed("llama-server SSE event size overflow".to_owned())
            })?;
            if total > MAX_SSE_LINE_BYTES {
                return Err(EngineError::GenerationFailed(format!(
                    "llama-server SSE event exceeds {MAX_SSE_LINE_BYTES} bytes"
                )));
            }
            if self.has_data {
                self.data.push('\n');
            }
            self.data.push_str(value);
            self.has_data = true;
        }
        Ok(None)
    }

    fn dispatch(&mut self) -> Option<String> {
        if !self.has_data {
            return None;
        }
        self.has_data = false;
        Some(std::mem::take(&mut self.data))
    }

    fn finish(&mut self) -> Option<String> {
        self.dispatch()
    }
}

#[derive(Debug)]
enum StreamEvent {
    Content(String),
    Done,
}

struct SseConsumer {
    parser: SseParser,
    text: String,
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    saw_done: bool,
}

impl SseConsumer {
    fn new() -> Self {
        Self {
            parser: SseParser::default(),
            text: String::new(),
            prompt_tokens: None,
            completion_tokens: None,
            saw_done: false,
        }
    }

    fn push_line(&mut self, line: &str) -> Result<Vec<StreamEvent>, EngineError> {
        match self.parser.push_line(line)? {
            Some(payload) => self.handle_payload(&payload),
            None => Ok(Vec::new()),
        }
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, EngineError> {
        match self.parser.finish() {
            Some(payload) => self.handle_payload(&payload),
            None => Ok(Vec::new()),
        }
    }

    fn handle_payload(&mut self, payload: &str) -> Result<Vec<StreamEvent>, EngineError> {
        if payload.trim() == "[DONE]" {
            self.saw_done = true;
            return Ok(vec![StreamEvent::Done]);
        }
        let value: Value = serde_json::from_str(payload).map_err(|err| {
            EngineError::GenerationFailed(format!("invalid llama-server stream JSON: {err}"))
        })?;
        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("unknown error");
            return Err(EngineError::GenerationFailed(format!(
                "llama-server error: {message}"
            )));
        }
        if let Some(usage) = value.get("usage").filter(|usage| !usage.is_null()) {
            let field = |name: &str| -> Result<u32, EngineError> {
                let raw = usage.get(name).and_then(Value::as_u64).ok_or_else(|| {
                    EngineError::GenerationFailed(format!(
                        "llama-server stream missing usage.{name}"
                    ))
                })?;
                u32::try_from(raw).map_err(|_| {
                    EngineError::GenerationFailed(format!("usage.{name} out of range"))
                })
            };
            self.prompt_tokens = Some(field("prompt_tokens")?);
            self.completion_tokens = Some(field("completion_tokens")?);
        }
        let mut events = Vec::new();
        if let Some(content) = value
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
            .filter(|content| !content.is_empty())
        {
            let total = self.text.len().checked_add(content.len()).ok_or_else(|| {
                EngineError::GenerationFailed("llama-server stream output size overflow".to_owned())
            })?;
            if total > MAX_STREAM_OUTPUT_BYTES {
                return Err(EngineError::GenerationFailed(format!(
                    "llama-server stream output exceeds {MAX_STREAM_OUTPUT_BYTES} bytes"
                )));
            }
            self.text.push_str(content);
            events.push(StreamEvent::Content(content.to_owned()));
        }
        Ok(events)
    }

    fn into_generation(self) -> Result<Generation, EngineError> {
        if !self.saw_done {
            return Err(EngineError::GenerationFailed(
                "llama-server stream ended without [DONE]".to_owned(),
            ));
        }
        let prompt_tokens = self.prompt_tokens.ok_or_else(|| {
            EngineError::GenerationFailed(
                "llama-server stream missing usage.prompt_tokens".to_owned(),
            )
        })?;
        let completion_tokens = self.completion_tokens.ok_or_else(|| {
            EngineError::GenerationFailed(
                "llama-server stream missing usage.completion_tokens".to_owned(),
            )
        })?;
        Ok(Generation {
            text: self.text,
            prompt_tokens,
            completion_tokens,
        })
    }
}

async fn consume_sse_stream(
    body: &mut StreamingBody,
    deltas: &DeltaSender,
    emitted: &AtomicBool,
) -> Result<Generation, StreamFailure> {
    let mut consumer = SseConsumer::new();
    loop {
        let next = tokio::select! {
            biased;
            () = deltas.closed() => {
                return Err(StreamFailure::Generation(EngineError::GenerationFailed(
                    "stream consumer closed".to_owned(),
                )));
            }
            line = body.next_line(MAX_SSE_LINE_BYTES) => line,
        };
        let line = next.map_err(|err| StreamFailure::Transport(err.to_string()))?;
        let (events, eof) = match line {
            Some(line) => (
                consumer
                    .push_line(&line)
                    .map_err(StreamFailure::Generation)?,
                false,
            ),
            None => (
                consumer.finish().map_err(StreamFailure::Generation)?,
                true,
            ),
        };
        let mut done = false;
        for event in events {
            match event {
                StreamEvent::Content(delta) => {
                    emitted.store(true, Ordering::SeqCst);
                    if deltas.send(delta).await.is_err() {
                        return Err(StreamFailure::Generation(EngineError::GenerationFailed(
                            "stream consumer closed".to_owned(),
                        )));
                    }
                }
                StreamEvent::Done => done = true,
            }
        }
        if done || eof {
            break;
        }
    }
    consumer
        .into_generation()
        .map_err(StreamFailure::Generation)
}

/// Chooses a runtime root whose full socket path stays under `SUN_LEN` (104).
///
/// macOS `TMPDIR` is a long `/var/folders/...` path; `tensornet-llama-<uuid>`
/// plus `llama.sock` adds 63 bytes, which would overflow the limit. In that
/// case we fall back to `/tmp` (short on both macOS and Linux).
fn default_runtime_root() -> PathBuf {
    let temp = std::env::temp_dir();
    if temp.as_os_str().len() + 1 + RUNTIME_DIR_AND_SOCKET_BYTES > SOCKET_PATH_BUDGET {
        PathBuf::from("/tmp")
    } else {
        temp
    }
}

pub(crate) fn resolve_executable(candidate: &Path) -> Result<PathBuf, LlamaError> {
    let check = |path: &Path| -> Option<PathBuf> {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o111 == 0 {
                return None;
            }
        }
        std::fs::canonicalize(path).ok()
    };
    if candidate.components().count() > 1 || candidate.is_absolute() {
        return check(candidate).ok_or_else(|| {
            LlamaError::BinaryNotFound(format!("{} is not an executable file", candidate.display()))
        });
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(found) = check(&dir.join(candidate)) {
                return Ok(found);
            }
        }
    }
    Err(LlamaError::BinaryNotFound(format!(
        "{} (searched PATH)",
        candidate.display()
    )))
}

fn file_digest(path: &Path) -> Result<Digest, LlamaError> {
    use std::io::Read;

    let mut file = std::fs::File::open(path)
        .map_err(|err| LlamaError::Io(format!("cannot open {}: {err}", path.display())))?;
    let mut hasher = blake3::Hasher::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|err| LlamaError::Io(format!("cannot read {}: {err}", path.display())))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(*hasher.finalize().as_bytes())
}

fn health_ok(body: &[u8]) -> bool {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("status")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .is_some_and(|status| status == "ok")
}

fn read_log_tail(path: &Path) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(LOG_TAIL_LINES);
    let tail = lines[start..].join("\n");
    let char_count = tail.chars().count();
    if char_count > LOG_TAIL_MAX_CHARS {
        tail.chars().skip(char_count - LOG_TAIL_MAX_CHARS).collect()
    } else {
        tail
    }
}

fn extract_error_message(body: &[u8]) -> String {
    if let Ok(value) = serde_json::from_slice::<Value>(body)
        && let Some(message) = value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .filter(|message| !message.is_empty())
    {
        return message.to_owned();
    }
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        "empty error body".to_owned()
    } else {
        trimmed.chars().take(300).collect()
    }
}

fn parse_chat_completion(body: &[u8]) -> Result<Generation, EngineError> {
    let value: Value = serde_json::from_slice(body).map_err(|err| {
        EngineError::GenerationFailed(format!("invalid llama-server JSON: {err}"))
    })?;
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        return Err(EngineError::GenerationFailed(format!(
            "llama-server error: {message}"
        )));
    }
    let content = value
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            EngineError::GenerationFailed(
                "llama-server response missing choices[0].message.content".to_owned(),
            )
        })?;
    let prompt_tokens = usage_field(&value, "prompt_tokens")?;
    let completion_tokens = usage_field(&value, "completion_tokens")?;
    Ok(Generation {
        text: content.to_owned(),
        prompt_tokens,
        completion_tokens,
    })
}

fn usage_field(value: &Value, field: &str) -> Result<u32, EngineError> {
    let pointer = format!("/usage/{field}");
    let raw = value
        .pointer(&pointer)
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            EngineError::GenerationFailed(format!("llama-server response missing usage.{field}"))
        })?;
    u32::try_from(raw)
        .map_err(|_| EngineError::GenerationFailed(format!("usage.{field} out of range")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_successful_completion() {
        let body = br#"{"choices":[{"message":{"role":"assistant","content":"Hello!"}}],"usage":{"prompt_tokens":39,"completion_tokens":3}}"#;
        let generation = parse_chat_completion(body).expect("parse");
        assert_eq!(generation.text, "Hello!");
        assert_eq!(generation.prompt_tokens, 39);
        assert_eq!(generation.completion_tokens, 3);
    }

    #[test]
    fn rejects_error_and_incomplete_completions() {
        let error_body =
            br#"{"error":{"message":"exceeds context","type":"invalid_request_error"}}"#;
        assert!(matches!(
            parse_chat_completion(error_body),
            Err(EngineError::GenerationFailed(message)) if message.contains("exceeds context")
        ));
        assert!(parse_chat_completion(br#"{"choices":[]}"#).is_err());
        let no_usage = br#"{"choices":[{"message":{"content":"x"}}]}"#;
        assert!(parse_chat_completion(no_usage).is_err());
        assert!(parse_chat_completion(b"not json").is_err());
    }

    #[test]
    fn extracts_error_message_shapes() {
        assert_eq!(
            extract_error_message(br#"{"error":{"message":"bad thing"}}"#),
            "bad thing"
        );
        assert_eq!(extract_error_message(b"plain failure"), "plain failure");
        assert_eq!(extract_error_message(b""), "empty error body");
    }

    fn sse_http(events: &[&str]) -> String {
        let mut raw = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
        for event in events {
            raw.push_str("data: ");
            raw.push_str(event);
            raw.push_str("\n\n");
        }
        raw
    }

    async fn run_stream(raw: &[u8]) -> (Result<Generation, StreamFailure>, Vec<String>) {
        let mut body = crate::http::test_body_from_raw_response(raw);
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let collect = tokio::spawn(async move {
            let mut deltas = Vec::new();
            while let Some(delta) = rx.recv().await {
                deltas.push(delta);
            }
            deltas
        });
        let emitted = AtomicBool::new(false);
        let result = consume_sse_stream(&mut body, &tx, &emitted).await;
        drop(tx);
        let deltas = collect.await.expect("collect task");
        (result, deltas)
    }

    fn sample_request() -> GenerateRequest {
        GenerateRequest {
            request_id: tensornet_core::RequestId::parse("req-body").expect("valid id"),
            model: "test-model".to_owned(),
            messages: vec![tensornet_core::ChatMessage::new("user", "hi")],
            max_tokens: 8,
            context_tokens: 16,
        }
    }

    #[test]
    fn chat_body_sets_streaming_options_only_when_streaming() {
        let request = sample_request();
        let streaming: Value =
            serde_json::from_str(&build_chat_body("test-model", &request, true)).expect("json");
        assert_eq!(streaming["model"], "test-model");
        assert_eq!(streaming["stream"], true);
        assert_eq!(streaming["stream_options"]["include_usage"], true);
        assert_eq!(streaming["temperature"], 0.0);
        assert_eq!(streaming["seed"], 0);
        assert_eq!(streaming["cache_prompt"], false);
        let plain: Value =
            serde_json::from_str(&build_chat_body("test-model", &request, false)).expect("json");
        assert_eq!(plain["stream"], false);
        assert!(plain.get("stream_options").is_none());
    }

    #[test]
    fn stream_retry_policy_matrix() {
        let transport = StreamAttemptError::Transport {
            detail: "reset".to_owned(),
        };
        let http_500 = StreamAttemptError::Http {
            status: 500,
            message: "err".to_owned(),
        };
        let http_400 = StreamAttemptError::Http {
            status: 400,
            message: "err".to_owned(),
        };
        let generation = StreamAttemptError::Generation(EngineError::GenerationFailed(
            "bad".to_owned(),
        ));
        assert!(should_retry_stream(0, false, &transport));
        assert!(should_retry_stream(0, false, &http_500));
        assert!(!should_retry_stream(1, false, &transport));
        assert!(!should_retry_stream(0, true, &transport));
        assert!(!should_retry_stream(0, true, &http_500));
        assert!(!should_retry_stream(1, false, &http_500));
        assert!(!should_retry_stream(0, false, &http_400));
        assert!(!should_retry_stream(0, true, &http_400));
        assert!(!should_retry_stream(0, false, &generation));
        assert!(!should_retry_stream(0, true, &generation));
    }

    async fn one_shot_unix_server(
        response: Vec<u8>,
    ) -> (PathBuf, tokio::task::JoinHandle<()>, PathBuf) {
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;

        let dir = PathBuf::from("/tmp").join(format!("tn-st-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let socket = dir.join("s.sock");
        let listener = UnixListener::bind(&socket).expect("bind");
        let handle = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut buf = [0u8; 4096];
            let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut buf).await;
            let _ = stream.write_all(&response).await;
            let _ = stream.flush().await;
        });
        (socket, handle, dir)
    }

    fn chunked_response(event: &str) -> Vec<u8> {
        let mut response =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
        response.extend_from_slice(format!("{:x}\r\n", event.len()).as_bytes());
        response.extend_from_slice(event.as_bytes());
        response.extend_from_slice(b"\r\n");
        response
    }

    #[tokio::test]
    async fn stream_once_classifies_http_transport_and_generation_failures() {
        let body = build_chat_body("test-model", &sample_request(), true);

        // HTTP 500 -> Http error, no delta, retryable only on attempt 0.
        let (socket, server, dir) = one_shot_unix_server(
            b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 33\r\nConnection: close\r\n\r\n{\"error\":{\"message\":\"backend down\"}}".to_vec(),
        )
        .await;
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let emitted = AtomicBool::new(false);
        let error = stream_once(
            &UnixHttpClient::new(socket),
            &body,
            Duration::from_secs(2),
            &tx,
            &emitted,
        )
        .await
        .expect_err("HTTP 500");
        server.await.expect("server");
        drop(rx);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(error, StreamAttemptError::Http { status: 500, ref message } if message.contains("backend down")),
            "got {error:?}"
        );
        assert!(!emitted.load(Ordering::SeqCst));
        assert!(should_retry_stream(0, false, &error));
        assert!(!should_retry_stream(1, false, &error));

        // 200 headers + role-only chunk, then connection dies before any delta.
        let role = chunked_response(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n\n",
        );
        let (socket, server, dir) = one_shot_unix_server(role).await;
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let emitted = AtomicBool::new(false);
        let error = stream_once(
            &UnixHttpClient::new(socket),
            &body,
            Duration::from_secs(2),
            &tx,
            &emitted,
        )
        .await
        .expect_err("truncated before delta");
        server.await.expect("server");
        drop(rx);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(error, StreamAttemptError::Transport { .. }),
            "post-header transport failure must be classified as Transport, got {error:?}"
        );
        assert!(!emitted.load(Ordering::SeqCst));
        assert!(should_retry_stream(0, false, &error));

        // Delta forwarded, then connection dies: Transport but not retryable.
        let delta = chunked_response("data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n");
        let (socket, server, dir) = one_shot_unix_server(delta).await;
        let (tx, mut rx) = tokio::sync::mpsc::channel(8);
        let emitted = AtomicBool::new(false);
        let error = stream_once(
            &UnixHttpClient::new(socket),
            &body,
            Duration::from_secs(2),
            &tx,
            &emitted,
        )
        .await
        .expect_err("truncated after delta");
        server.await.expect("server");
        assert_eq!(rx.try_recv().expect("delta forwarded"), "Hel");
        drop(rx);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(error, StreamAttemptError::Transport { .. }),
            "got {error:?}"
        );
        assert!(emitted.load(Ordering::SeqCst));
        assert!(!should_retry_stream(0, true, &error));

        // 200 + invalid SSE JSON -> Generation error, never retried.
        let bad = chunked_response("data: {not json}\n\n");
        let (socket, server, dir) = one_shot_unix_server(bad).await;
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let emitted = AtomicBool::new(false);
        let error = stream_once(
            &UnixHttpClient::new(socket),
            &body,
            Duration::from_secs(2),
            &tx,
            &emitted,
        )
        .await
        .expect_err("invalid json");
        server.await.expect("server");
        drop(rx);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            matches!(error, StreamAttemptError::Generation(_)),
            "got {error:?}"
        );
        assert!(!should_retry_stream(0, false, &error));
    }

    #[tokio::test]
    async fn consume_sse_stream_cancels_while_blocked_on_full_channel() {
        let raw = sse_http(&[
            r#"{"choices":[{"delta":{"content":"a"}}]}"#,
            r#"{"choices":[{"delta":{"content":"b"}}]}"#,
            r#"{"choices":[{"delta":{"content":"c"}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}"#,
            "[DONE]",
        ]);
        let mut body = crate::http::test_body_from_raw_response(raw.as_bytes());
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(1);
        let emitted = Arc::new(AtomicBool::new(false));
        let handle = tokio::spawn({
            let emitted = Arc::clone(&emitted);
            async move { consume_sse_stream(&mut body, &tx, &emitted).await }
        });
        tokio::time::timeout(Duration::from_secs(2), async {
            while !emitted.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first delta emitted");
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(rx);
        let result = tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("cancellation timed out")
            .expect("join");
        let error = match result {
            Err(StreamFailure::Generation(error)) => error,
            other => panic!("expected generation consumer-closed error, got {other:?}"),
        };
        assert!(error.to_string().contains("stream consumer closed"));
    }

    #[tokio::test]
    async fn consume_sse_stream_forwards_deltas_and_usage() {
        let raw = sse_http(&[
            r#"{"choices":[{"finish_reason":null,"delta":{"role":"assistant","content":null}}]}"#,
            r#"{"choices":[{"finish_reason":null,"delta":{"content":"Hel"}}]}"#,
            r#"{"choices":[{"finish_reason":null,"delta":{"content":""}}]}"#,
            r#"{"choices":[{"finish_reason":null,"delta":{"content":"lo"}}]}"#,
            r#"{"choices":[{"finish_reason":"stop","delta":{}}]}"#,
            r#"{"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":7,"total_tokens":9}}"#,
            "[DONE]",
        ]);
        let (result, deltas) = run_stream(raw.as_bytes()).await;
        let generation = result.expect("stream");
        assert_eq!(deltas, vec!["Hel".to_owned(), "lo".to_owned()]);
        assert_eq!(generation.text, "Hello");
        assert_eq!(generation.prompt_tokens, 7);
        assert_eq!(generation.completion_tokens, 2);
    }

    #[tokio::test]
    async fn consume_sse_stream_handles_comments_multiline_and_eof_dispatch() {
        let raw = concat!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n",
            ": keep-alive\n\n",
            "event: message\n",
            "data: {\"choices\":\n",
            "data: [{\"delta\":{\"content\":\"Hi\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n",
            "data: [DONE]"
        );
        let (result, deltas) = run_stream(raw.as_bytes()).await;
        let generation = result.expect("stream with EOF dispatch");
        assert_eq!(deltas, vec!["Hi".to_owned()]);
        assert_eq!(generation.text, "Hi");
        assert_eq!(generation.prompt_tokens, 3);
        assert_eq!(generation.completion_tokens, 1);
    }

    #[tokio::test]
    async fn consume_sse_stream_accepts_empty_output() {
        let raw = sse_http(&[
            r#"{"choices":[{"finish_reason":"stop","delta":{}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":0}}"#,
            "[DONE]",
        ]);
        let (result, deltas) = run_stream(raw.as_bytes()).await;
        let generation = result.expect("empty stream");
        assert!(deltas.is_empty());
        assert!(generation.text.is_empty());
        assert_eq!(generation.completion_tokens, 0);
    }

    #[tokio::test]
    async fn consume_sse_stream_rejects_protocol_failures() {
        let missing_done = sse_http(&[
            r#"{"choices":[{"delta":{"content":"x"}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#,
        ]);
        let (result, deltas) = run_stream(missing_done.as_bytes()).await;
        assert!(deltas == vec!["x".to_owned()]);
        assert!(
            result
                .expect_err("missing [DONE]")
                .to_string()
                .contains("without [DONE]")
        );

        let missing_usage = sse_http(&[r#"{"choices":[{"delta":{"content":"x"}}]}"#, "[DONE]"]);
        let (result, _) = run_stream(missing_usage.as_bytes()).await;
        assert!(
            result
                .expect_err("missing usage")
                .to_string()
                .contains("missing usage.prompt_tokens")
        );

        let error_object = sse_http(&[
            r#"{"choices":[{"delta":{"content":"x"}}]}"#,
            r#"{"error":{"message":"context exceeded"}}"#,
        ]);
        let (result, _) = run_stream(error_object.as_bytes()).await;
        assert!(
            result
                .expect_err("error object")
                .to_string()
                .contains("context exceeded")
        );

        let invalid_json = sse_http(&["{not json", "[DONE]"]);
        let (result, _) = run_stream(invalid_json.as_bytes()).await;
        assert!(
            result
                .expect_err("invalid json")
                .to_string()
                .contains("invalid llama-server stream JSON")
        );
    }

    #[tokio::test]
    async fn consume_sse_stream_stops_reading_at_done() {
        // Bytes after [DONE] are not read; usage and [DONE] are still required.
        let raw = format!(
            "{}data: [DONE]\n\ndata: {{\"choices\":[{{\"delta\":{{\"content\":\"late\"}}}}]}}\n\n",
            sse_http(&[
                r#"{"choices":[{"delta":{"content":"Hi"}}]}"#,
                r#"{"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}"#,
            ])
        );
        let (result, deltas) = run_stream(raw.as_bytes()).await;
        let generation = result.expect("stream ending at [DONE]");
        assert_eq!(deltas, vec!["Hi".to_owned()]);
        assert_eq!(generation.text, "Hi");
    }

    #[tokio::test]
    async fn consume_sse_stream_enforces_output_and_event_caps() {
        let chunk = "x".repeat(800_000);
        let payload = format!(r#"{{"choices":[{{"delta":{{"content":"{chunk}"}}}}]}}"#);
        let raw = sse_http(&[
            &payload,
            &payload,
            &payload,
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":3}}"#,
            "[DONE]",
        ]);
        let (result, deltas) = run_stream(raw.as_bytes()).await;
        assert_eq!(deltas.len(), 2);
        assert!(
            result
                .expect_err("output cap")
                .to_string()
                .contains("stream output exceeds")
        );

        let mut parser = SseParser::default();
        let half = "y".repeat(600_000);
        let line = format!("data: {half}");
        assert!(parser.push_line(&line).is_ok());
        assert!(
            parser
                .push_line(&line)
                .expect_err("event cap")
                .to_string()
                .contains("SSE event exceeds")
        );
    }

    #[tokio::test]
    async fn consume_sse_stream_stops_when_consumer_closes() {
        let raw = sse_http(&[
            r#"{"choices":[{"delta":{"content":"hello"}}]}"#,
            r#"{"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#,
            "[DONE]",
        ]);
        let mut body = crate::http::test_body_from_raw_response(raw.as_bytes());
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        drop(rx);
        let emitted = AtomicBool::new(false);
        let error = consume_sse_stream(&mut body, &tx, &emitted)
            .await
            .expect_err("closed consumer");
        assert!(error.to_string().contains("stream consumer closed"));
    }

    #[test]
    fn health_check_requires_status_ok() {
        assert!(health_ok(br#"{"status":"ok"}"#));
        assert!(!health_ok(br#"{"status":"loading model"}"#));
        assert!(!health_ok(b"not json"));
    }

    #[test]
    fn config_validation_and_builders() {
        let config = LlamaConfig::new("llama-server", "tiny.gguf")
            .with_ctx_size(512)
            .with_threads(2)
            .with_model_id("tiny");
        assert_eq!(config.ctx_size, 512);
        assert_eq!(config.threads, 2);
        assert_eq!(config.model_id.as_deref(), Some("tiny"));
        assert_eq!(config.startup_timeout, DEFAULT_STARTUP_TIMEOUT);
        assert_eq!(config.request_timeout, DEFAULT_REQUEST_TIMEOUT);
    }

    #[tokio::test]
    async fn overlong_runtime_root_is_rejected() {
        let root = PathBuf::from("/tmp").join("x".repeat(120));
        let config =
            LlamaConfig::new("missing-llama-server", "missing.gguf").with_runtime_root(root);
        let error = LlamaServerEngine::start(config)
            .await
            .err()
            .expect("must fail");
        assert!(matches!(error, LlamaError::Config(_)), "got {error:?}");
    }

    #[test]
    fn watchdog_rejects_unsafe_expected_names() {
        let dir = std::env::temp_dir();
        for name in ["", "llama server", "llama;rm", "llama's", "llama/../x"] {
            let error = spawn_watchdog(1, name, &dir)
                .err()
                .expect("unsafe name must be rejected");
            assert!(matches!(error, LlamaError::Config(_)), "got {error:?}");
        }
    }

    #[tokio::test]
    async fn missing_binary_is_reported_before_spawning() {
        let dir =
            std::env::temp_dir().join(format!("tensornet-llama-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("dir");
        let model = dir.join("tiny.gguf");
        std::fs::write(&model, b"GGUF").expect("write");
        let config = LlamaConfig::new(dir.join("does-not-exist"), &model);
        let error = LlamaServerEngine::start(config)
            .await
            .err()
            .expect("must fail");
        assert!(
            matches!(error, LlamaError::BinaryNotFound(_)),
            "got {error:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watchdog_kills_target_when_pipe_closes() {
        let dir =
            std::env::temp_dir().join(format!("tn-watchdog-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let mut target = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = target.id();
        let mut watchdog = spawn_watchdog(pid, "sleep", &dir).expect("watchdog");
        std::thread::sleep(Duration::from_millis(100));
        assert!(
            target.try_wait().expect("try_wait").is_none(),
            "target should still be alive while the pipe is open"
        );
        drop(watchdog.pipe.take()); // simulate parent death
        let mut exited = false;
        for _ in 0..60 {
            if target.try_wait().expect("try_wait").is_some() {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            exited,
            "watchdog must kill the target after the pipe closes"
        );
        let mut finished = false;
        for _ in 0..60 {
            if watchdog.child.try_wait().expect("try_wait").is_some() {
                finished = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(finished, "watchdog must exit after cleaning up");
        assert!(!dir.exists(), "watchdog must remove the runtime dir");
    }

    #[test]
    fn watchdog_does_not_kill_a_recycled_pid() {
        let dir =
            std::env::temp_dir().join(format!("tn-watchdog-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).expect("dir");
        let mut target = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = target.id();
        let mut watchdog = spawn_watchdog(pid, "llama-server", &dir).expect("watchdog");
        drop(watchdog.pipe.take());
        let mut finished = false;
        for _ in 0..60 {
            if watchdog.child.try_wait().expect("try_wait").is_some() {
                finished = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(finished, "watchdog must exit");
        assert!(
            target.try_wait().expect("try_wait").is_none(),
            "watchdog must not kill a pid whose command name does not match"
        );
        assert!(!dir.exists(), "watchdog must still remove the runtime dir");
        let _ = target.kill();
        let _ = target.wait();
    }

    #[test]
    fn default_runtime_root_keeps_socket_paths_short() {
        let root = default_runtime_root();
        let socket = root
            .join(format!("tensornet-llama-{}", uuid::Uuid::nil()))
            .join("llama.sock");
        assert!(
            socket.as_os_str().len() < 104,
            "socket path too long: {} bytes ({})",
            socket.as_os_str().len(),
            socket.display()
        );
    }
}

#[cfg(test)]
#[path = "real_tests.rs"]
mod real_tests;
