//! Supervised `llama-server` child process behind the shared `Engine` trait.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tensornet_core::{Digest, GenerateRequest, ModelProfile, validate_messages};
use tensornet_crypto::digest_domain;
use tensornet_engine::{Engine, EngineError, Generation};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::http::UnixHttpClient;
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
        let body = json!({
            "model": self.inner.profile.id,
            "messages": request.messages,
            "max_tokens": request.max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": 1.0,
            "seed": 0,
            "stream": false,
            "cache_prompt": false
        })
        .to_string();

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
