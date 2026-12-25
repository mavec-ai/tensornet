#![forbid(unsafe_code)]
//! TensorNet CLI (M2): local demo and OpenAI-compatible gateway.

use std::io::{IsTerminal, Write};
use std::net::SocketAddr;

use clap::{Parser, Subcommand};
use miette::Diagnostic;
use tensornet_core::ChatMessage;
use tensornet_node::local::build_local_swarm;
use tensornet_node::{ChatOutcome, ChatRequest, NodeError};
use thiserror::Error;

#[derive(Debug, Parser)]
#[command(
    name = "tensornet",
    version,
    about = "Fit-first, verifiable, credit-reciprocal P2P inference swarm (M2 local demo)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run an in-process demo: mock worker, signed receipt, credit settlement
    Demo {
        /// Prompt sent through the coordinator
        #[arg(long, default_value = "hello tensornet")]
        prompt: String,
        /// Maximum output tokens (1..=256)
        #[arg(long, default_value_t = 24)]
        max_tokens: u32,
        /// Print the result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Start an OpenAI-compatible gateway backed by the in-process mock swarm
    Serve {
        /// Address to bind (host:port)
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
    },
}

#[derive(Debug, Error, Diagnostic)]
#[error("{message}")]
struct CliError {
    message: String,
    #[help]
    help: String,
}

impl CliError {
    fn from_node(error: NodeError) -> Self {
        let help = match &error {
            NodeError::InsufficientCredits { .. } => {
                "Reduce --max-tokens, or earn credits by contributing idle capacity in a later milestone."
            }
            NodeError::NoPlacement(_) => {
                "No online node is large enough for this request; try a smaller model or fewer tokens."
            }
            NodeError::NoHealthyNode { .. } | NodeError::Transport(_) => {
                "The node failed to answer; check `tensornet serve` output and try again."
            }
            NodeError::Trust(_) | NodeError::ReceiptMismatch(_) => {
                "The worker's answer failed verification and was not settled."
            }
            NodeError::InvalidRequest(_) => {
                "Check --max-tokens (1..=256) and make sure the prompt is not empty."
            }
            _ => "Run `tensornet demo` to check the local loopback path.",
        };
        Self {
            message: error.to_string(),
            help: help.to_owned(),
        }
    }

    fn io(message: String, help: &str) -> Self {
        Self {
            message,
            help: help.to_owned(),
        }
    }
}

#[tokio::main]
async fn main() -> miette::Result<()> {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Demo {
            prompt,
            max_tokens,
            json,
        } => run_demo(&prompt, max_tokens, json).await,
        Command::Serve { addr } => run_serve(&addr).await,
    };
    result.map_err(miette::Report::new)
}

async fn run_demo(prompt: &str, max_tokens: u32, as_json: bool) -> Result<(), CliError> {
    let max_allowed = tensornet_gateway::GATEWAY_MAX_TOKENS;
    if !(1..=max_allowed).contains(&max_tokens) {
        return Err(CliError::io(
            format!("--max-tokens must be 1..={max_allowed}, got {max_tokens}"),
            "Pass --max-tokens 24 (the default) or any value up to 256.",
        ));
    }
    let swarm = build_local_swarm(100_000, 1_000)
        .await
        .map_err(CliError::from_node)?;
    let context_tokens = estimate_context_tokens(prompt);
    let outcome = swarm
        .coordinator
        .chat(ChatRequest {
            model: swarm.model.id.clone(),
            messages: vec![ChatMessage::new("user", prompt)],
            context_tokens,
            max_tokens,
        })
        .await
        .map_err(CliError::from_node)?;
    let client_balance = swarm
        .coordinator
        .balance(swarm.client_id)
        .map_err(CliError::from_node)?;
    let worker_balance = swarm
        .coordinator
        .balance(swarm.worker_id)
        .map_err(CliError::from_node)?;

    if as_json {
        let payload = serde_json::json!({
            "engine": "mock",
            "transport": "loopback",
            "model": {
                "id": swarm.model.id,
                "layers": swarm.model.layers,
                "weights_mb": swarm.model.weights_mb,
            },
            "client_id": swarm.client_id.to_string(),
            "worker_id": swarm.worker_id.to_string(),
            "request_id": outcome.request_id.to_string(),
            "prompt": prompt,
            "output": outcome.output,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "cost": outcome.cost,
            "audit_selected": outcome.audit_selected,
            "receipt_verified": true,
            "balances": {
                "client_available": client_balance.available(),
                "worker_earned": worker_balance.earned,
            }
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned())
        );
        return Ok(());
    }

    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let line = |out: &mut std::io::StdoutLock<'_>, text: String| {
        let _ = writeln!(out, "{text}");
    };
    let _ = writeln!(out, "{}", paint(color, "1", "TensorNet local demo"));
    let _ = writeln!(
        out,
        "  {}",
        paint(
            color,
            "2",
            "mock engine · in-process loopback · public tier (no privacy)"
        )
    );
    let _ = writeln!(out);
    line(
        &mut out,
        format!(
            "  {:<8} {}",
            paint(color, "2", "client"),
            short_id(&swarm.client_id.to_string())
        ),
    );
    line(
        &mut out,
        format!(
            "  {:<8} {}   {} · {} layers · {} MiB",
            paint(color, "2", "worker"),
            short_id(&swarm.worker_id.to_string()),
            swarm.model.id,
            swarm.model.layers,
            swarm.model.weights_mb
        ),
    );
    line(
        &mut out,
        format!("  {:<8} {}", paint(color, "2", "prompt"), prompt),
    );
    line(
        &mut out,
        format!("  {:<8} {}", paint(color, "2", "reply"), outcome.output),
    );
    line(
        &mut out,
        format!(
            "  {:<8} {} in · {} out",
            paint(color, "2", "tokens"),
            outcome.prompt_tokens,
            outcome.completion_tokens
        ),
    );
    line(
        &mut out,
        format!(
            "  {:<8} {} credits",
            paint(color, "2", "cost"),
            commas(outcome.cost)
        ),
    );
    line(
        &mut out,
        format!(
            "  {:<8} client {} available · worker {} earned",
            paint(color, "2", "balance"),
            commas(client_balance.available()),
            commas(worker_balance.earned)
        ),
    );
    line(
        &mut out,
        format!(
            "  {:<8} {}",
            paint(color, "2", "receipt"),
            receipt_line(&outcome)
        ),
    );
    Ok(())
}

fn receipt_line(outcome: &ChatOutcome) -> String {
    let receipt = &outcome.receipt.body;
    let audit = if outcome.audit_selected {
        "selected for audit"
    } else {
        "not selected for audit"
    };
    format!(
        "verified · 1 receipt · layers {}..{} · {audit} · signer {}",
        receipt.layer_lo,
        receipt.layer_hi,
        short_id(&outcome.node.to_string())
    )
}

async fn run_serve(addr: &str) -> Result<(), CliError> {
    let parsed: SocketAddr = addr.parse().map_err(|_| {
        CliError::io(
            format!("invalid bind address: {addr}"),
            "Use host:port, for example --addr 127.0.0.1:8080.",
        )
    })?;
    let swarm = build_local_swarm(100_000, 250)
        .await
        .map_err(CliError::from_node)?;
    let listener = tokio::net::TcpListener::bind(parsed)
        .await
        .map_err(|error| {
            CliError::io(
                format!("cannot bind {parsed}: {error}"),
                "Pick another port with --addr 127.0.0.1:8081.",
            )
        })?;
    let color = colors_enabled();
    let mut out = std::io::stdout().lock();
    let _ = writeln!(
        out,
        "{}  {}",
        paint(color, "1", "TensorNet gateway"),
        paint(color, "36", &format!("http://{parsed}/v1"))
    );
    let _ = writeln!(
        out,
        "  {:<7} {} · public tier · mock engine (local demo)",
        paint(color, "2", "model"),
        swarm.model.id
    );
    let _ = writeln!(
        out,
        "  {:<7} OpenAI-compatible; point any client at the base URL:",
        paint(color, "2", "usage")
    );
    let _ = writeln!(out, "          export OPENAI_BASE_URL=http://{parsed}/v1");
    let _ = writeln!(out, "  {:<7} Ctrl-C", paint(color, "2", "stop"));
    let _ = out.flush();
    tensornet_gateway::serve(listener, swarm.coordinator)
        .await
        .map_err(|error| {
            CliError::io(
                format!("gateway stopped unexpectedly: {error}"),
                "Check the terminal output above and restart `tensornet serve`.",
            )
        })
}

fn estimate_context_tokens(prompt: &str) -> u32 {
    let chars = prompt.chars().count();
    let tokens = u32::try_from(chars.div_ceil(4)).unwrap_or(u32::MAX);
    tokens.max(1)
}

fn short_id(id: &str) -> String {
    if id.len() <= 12 {
        return id.to_owned();
    }
    format!("{}…{}", &id[..4], &id[id.len() - 3..])
}

fn commas(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn colors_enabled() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn paint(enabled: bool, code: &str, text: &str) -> String {
    if enabled {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting_helpers() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(288), "288");
        assert_eq!(commas(99_712), "99,712");
        assert_eq!(commas(1_234_567), "1,234,567");
        assert_eq!(short_id("abcdef0123456789"), "abcd…789");
        assert_eq!(short_id("short"), "short");
        assert_eq!(estimate_context_tokens(""), 1);
        assert_eq!(estimate_context_tokens("hello tensornet"), 4);
    }

    #[test]
    fn cli_definition_is_valid() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }
}
