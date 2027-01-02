//! OpenAI-Compatible HTTP & SSE Inference Server (`axum 0.8`)
//!
//! Backend-agnostic server exposing:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `GET  /v1/result-cache/stats`
//! - `POST /v1/chat/completions` (`stream: true` SSE and `stream: false` JSON, including
//!   `tools`, `tool_choice`, `stop`, `enable_thinking`, `chat_template_kwargs.enable_thinking`,
//!   Qwen4 `<tool_call>` parsing, `reasoning_content`, `usage`, and `timings`)

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::grammar::ResponseFormatSpec;
use crate::prompt_lookup::{GlobalSamCache, GlobalSamConfig, GlobalSamStats};
use crate::sampling::SamplingPenalties;
use crate::sysmon::SysMonitor;
use crate::telemetry::TelemetryStore;
use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

const DEFAULT_MAX_TOKENS: usize = 1024;
const DEFAULT_TEMPERATURE: f32 = 0.0;
const DEFAULT_TOP_P: f32 = 1.0;

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);
static TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(1);

// =============================================================================
// Backend-Agnostic Inference Interface
// =============================================================================

/// Sentinel error message emitted when an inference backend aborts early because the HTTP/SSE
/// client disconnected (`tx.is_closed()` / `tx.send().is_err()`).
pub const CLIENT_DISCONNECTED_ERR: &str = "client_disconnected";

/// Returns `true` when `err` represents an expected client-disconnect cancellation.
pub fn is_client_disconnected_error(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.to_string().contains(CLIENT_DISCONNECTED_ERR))
}

/// Normalized generation request handed from the HTTP layer to an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenRequest {
    pub messages: Vec<(String, String)>,
    pub raw_messages: Vec<Value>,
    /// Optional raw completion / FIM prompt (used by `POST /v1/completions`, skips chat template).
    pub raw_prompt: Option<String>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub stop: Vec<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub penalties: SamplingPenalties,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
    pub think_leash: bool,
    /// Optional per-request `--thinking-answer-room` override (`None` uses engine default / env).
    pub thinking_answer_room: Option<usize>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub is_aux_request: bool,
    pub use_dflash: bool,
    pub response_format: Option<ResponseFormatSpec>,
    /// Optional raw JSON `response_format` object forwarded to Jinja chat templates
    /// (e.g., Muse Glimmer `render_chat_template_src` structured-output schema injection).
    pub raw_response_format: Option<Value>,
}

/// Normalized prompt-token counting request handed to [`InferenceBackend::count_tokens`]
/// (used by Anthropic `POST /v1/messages/count_tokens` without touching GPU/KV state).
#[derive(Debug, Clone)]
pub struct CountTokensInput {
    pub messages: Vec<(String, String)>,
    pub raw_messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub enable_thinking: bool,
    pub reasoning_effort: Option<String>,
}

/// One candidate entry inside OpenAI `logprobs.content[i].top_logprobs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

/// One emitted token entry inside OpenAI `logprobs.content`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<TopLogprob>,
}

/// OpenAI `choices[i].logprobs` payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoiceLogprobs {
    pub content: Vec<TokenLogprob>,
}

/// Compute exact numerically stable log-softmax (`ln P(token)`) for `chosen_id` and the top-`top_k`
/// most probable tokens (`top_k <= 20`) from raw model `logits`.
pub fn compute_token_logprob<F>(
    logits: &[f32],
    chosen_id: u32,
    top_k: usize,
    mut decode_token: F,
) -> TokenLogprob
where
    F: FnMut(u32) -> String,
{
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    if max_v.is_finite() {
        for &v in logits {
            if v.is_finite() {
                sum_exp += ((v - max_v) as f64).exp();
            }
        }
    }
    let lse = if max_v.is_finite() && sum_exp > 0.0 {
        (max_v as f64) + sum_exp.ln()
    } else {
        0.0
    };

    let chosen_logit = logits
        .get(chosen_id as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let chosen_lp = if chosen_logit.is_finite() {
        ((chosen_logit as f64) - lse) as f32
    } else {
        -100.0
    };
    let chosen_tok = decode_token(chosen_id);
    let chosen_bytes = chosen_tok.as_bytes().to_vec();

    let k = top_k.min(20).min(logits.len());
    let mut top_entries = Vec::with_capacity(k);
    if k > 0 {
        let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        for (idx, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if best.len() < k {
                best.push((v, idx as u32));
                if best.len() == k {
                    best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                }
            } else if v > best[k - 1].0 {
                let mut pos = k - 1;
                while pos > 0 && v > best[pos - 1].0 {
                    best[pos] = best[pos - 1];
                    pos -= 1;
                }
                best[pos] = (v, idx as u32);
            }
        }
        best.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (v, id) in best {
            let t = decode_token(id);
            let bytes = t.as_bytes().to_vec();
            top_entries.push(TopLogprob {
                token: t,
                logprob: ((v as f64) - lse) as f32,
                bytes,
            });
        }
    }

    TokenLogprob {
        token: chosen_tok,
        logprob: chosen_lp,
        bytes: chosen_bytes,
        top_logprobs: top_entries,
    }
}

/// Incremental text / stats chunk streamed from an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenChunk {
    pub text: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tok_per_sec: f64,
    pub token_logprobs: Option<Vec<TokenLogprob>>,
}

/// Sentinel `GenChunk.finish_reason` value carrying a chunked-prefill progress heartbeat
/// (`done = prompt_tokens`, `total = completion_tokens`).
///
/// SSE handlers render this as an SSE comment (`: prefill <done>/<total>`) so reverse proxies
/// never time out during long prefills, while non-streaming and NDJSON handlers ignore it.
pub const PREFILL_PROGRESS_MARKER: &str = "__pewter_prefill_progress";

/// Construct a chunked-prefill progress [`GenChunk`] carrying `(done, total)` tokens.
pub fn prefill_progress_chunk(done: usize, total: usize) -> GenChunk {
    GenChunk {
        text: String::new(),
        finish_reason: Some(PREFILL_PROGRESS_MARKER.to_string()),
        prompt_tokens: done,
        completion_tokens: total,
        tok_per_sec: 0.0,
        token_logprobs: None,
    }
}

/// Extract `(done, total)` if `chunk` is a prefill-progress heartbeat chunk.
#[inline]
pub fn parse_prefill_progress(chunk: &GenChunk) -> Option<(usize, usize)> {
    if chunk.finish_reason.as_deref() == Some(PREFILL_PROGRESS_MARKER) {
        Some((chunk.prompt_tokens, chunk.completion_tokens))
    } else {
        None
    }
}

/// Format an SSE comment event `: prefill <done>/<total>` for reverse-proxy keepalive.
#[inline]
fn sse_prefill_progress_event(done: usize, total: usize) -> Event {
    Event::default().comment(format!("prefill {done}/{total}"))
}

/// RFC 3629 streaming UTF-8 delta buffer: holds incomplete trailing multi-byte UTF-8 sequences
/// (1–3 bytes) across token/chunk boundaries so SSE deltas never emit broken replacement chars.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Push raw UTF-8 bytes and return all complete valid UTF-8 characters ready to emit.
    /// Any incomplete trailing multi-byte sequence is buffered until the next call or [`Self::finish`].
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() && self.pending.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut consumed = 0usize;
        while consumed < self.pending.len() {
            let slice = &self.pending[consumed..];
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    consumed = self.pending.len();
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        // SAFETY: `from_utf8` guaranteed `slice[..valid_len]` is valid UTF-8.
                        out.push_str(std::str::from_utf8(&slice[..valid_len]).unwrap());
                        consumed += valid_len;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            // Genuinely invalid byte sequence -> emit U+FFFD and advance.
                            out.push('\u{FFFD}');
                            consumed += bad_len;
                        }
                        None => {
                            // Incomplete multi-byte sequence at buffer end -> wait for more bytes.
                            break;
                        }
                    }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        out
    }

    /// Flush any remaining incomplete bytes at end-of-stream using lossy UTF-8 replacement.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Pre-populate an O(1) `tool_call_id -> function_name` lookup map across assistant `tool_calls`
/// in `raw_messages` and backfill missing `"name"` fields on `"role": "tool"` messages in O(N)
/// total time (avoiding O(N^2) backwards scans on long multi-hundred-call agent transcripts).
pub fn populate_tool_call_names(raw_messages: &mut [Value]) -> HashMap<String, String> {
    let mut id_to_name: HashMap<String, String> = HashMap::new();
    for msg in raw_messages.iter() {
        if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for tc in tcs {
            let Some(id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
                continue;
            };
            let fn_obj = tc.get("function").unwrap_or(tc);
            if let Some(name) = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                id_to_name.insert(id.to_string(), name.to_string());
            }
        }
    }

    if !id_to_name.is_empty() {
        for msg in raw_messages.iter_mut() {
            let Some(obj) = msg.as_object_mut() else {
                continue;
            };
            if obj.get("role").and_then(|v| v.as_str()) != Some("tool") {
                continue;
            }
            let has_name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty());
            if has_name {
                continue;
            }
            if let Some(tc_id) = obj.get("tool_call_id").and_then(|v| v.as_str())
                && let Some(name) = id_to_name.get(tc_id)
            {
                obj.insert("name".to_string(), Value::String(name.clone()));
            }
        }
    }

    id_to_name
}

/// Normalize an unambiguous dotted tool name emitted by models (e.g. Glimmer's `write.command`
/// or `functions.write`) to the matching declared tool name (`write`) when:
/// 1. `name` is not already an exact declared tool name,
/// 2. `name` contains `.`, and
/// 3. Exactly ONE dotted segment matches a declared tool name (so neither segment collides
///    with another declared tool).
pub fn normalize_dotted_tool_name(name: &str, tools: Option<&[Value]>) -> String {
    let trimmed = name.trim();
    let Some(tools) = tools else {
        return trimmed.to_string();
    };
    if !trimmed.contains('.') || tools.is_empty() {
        return trimmed.to_string();
    }

    let mut declared: Vec<&str> = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_obj = tool
            .get("function")
            .and_then(|v| v.as_object())
            .or_else(|| tool.as_object());
        if let Some(tname) = fn_obj
            .and_then(|o| o.get("name"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if tname == trimmed {
                return trimmed.to_string();
            }
            declared.push(tname);
        }
    }

    let mut matched: Option<&str> = None;
    for seg in trimmed.split('.').map(str::trim).filter(|s| !s.is_empty()) {
        if declared.contains(&seg) {
            match matched {
                None => matched = Some(seg),
                Some(prev) if prev == seg => {}
                Some(_) => {
                    // Ambiguous: multiple segments match distinct declared tools.
                    return trimmed.to_string();
                }
            }
        }
    }

    matched.unwrap_or(trimmed).to_string()
}

/// Pluggable inference backend trait so `main.rs` can wire `PupEngine` into `server.rs`
/// with zero circular dependencies.
pub trait InferenceBackend: Send + Sync + 'static {
    fn model_id(&self) -> &str;
    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()>;

    /// Active prefill precision reported by `/v1/models` and startup metadata
    /// (`"bf16"` or `"int8"`). Defaults to `"bf16"` until overridden by an engine wired
    /// with `--prefill int8|bf16|auto`.
    fn prefill_precision(&self) -> &str {
        "bf16"
    }

    /// Configured shallow prefix checkpoint boundary in tokens (`PEWTER_SHALLOW_PREFIX_TOKENS`,
    /// default `2048`, `0` disables two-point shallow checkpointing).
    fn shallow_prefix_tokens(&self) -> usize {
        crate::checkpoint::shallow_prefix_tokens_from_env()
    }

    /// Optional hook called on server startup when [`ServerConfig::session_dir`] is configured
    /// to attach crash-safe persistent NVMe session resume to the backend's
    /// [`crate::checkpoint::PrefixCheckpointBank`].
    fn attach_session_dir(
        &self,
        _dir: PathBuf,
    ) -> Result<Option<crate::checkpoint::SessionRestoreReport>> {
        Ok(None)
    }

    /// Optional hook called after checkpoint saves or on graceful server shutdown to flush
    /// all in-RAM checkpoints to the configured persistent `--session-dir`.
    fn persist_sessions(&self) -> Result<usize> {
        Ok(0)
    }

    /// Optional hook invoked under Critical OS memory pressure to trim idle RAM checkpoints
    /// before rejecting new requests with `503 Service Unavailable`.
    /// Returns `(evicted_slots, freed_bytes)`.
    fn trim_idle_checkpoints(&self, _critical: bool) -> (usize, usize) {
        (0, 0)
    }

    /// Optional hook invoked on server startup to attach the server's opt-in cross-request
    /// [`GlobalSamCache`] (`PEWTER_GLOBAL_SAM=1`, default OFF for strict per-request isolation).
    fn attach_global_sam(&self, _sam: Arc<GlobalSamCache>) {}

    /// Optional hook backing `POST /v1/sessions/fork` via O(1) APFS `clonefile()`.
    fn fork_session(
        &self,
        _src_id: &str,
        _dst_id: &str,
    ) -> Result<crate::checkpoint::SessionForkResult> {
        anyhow::bail!("session forking is not supported by this backend")
    }

    /// Count exact input tokens for a formatted chat request (chat template + tools + tokenizer)
    /// without touching GPU state or KV caches (`POST /v1/messages/count_tokens`).
    ///
    /// Default implementation provides a deterministic lightweight UTF-8 heuristic fallback
    /// (`ceil(chars / 4)`) for backends that have not overridden exact tokenization.
    fn count_tokens(&self, req: &CountTokensInput) -> Result<usize> {
        let mut total_chars = 0usize;
        if !req.raw_messages.is_empty() {
            for msg in &req.raw_messages {
                total_chars += msg.to_string().len();
            }
        } else {
            for (role, content) in &req.messages {
                total_chars += role.len() + content.len() + 8;
            }
        }
        if let Some(ref tools) = req.tools {
            for t in tools {
                total_chars += t.to_string().len();
            }
        }
        Ok(total_chars.div_ceil(4).max(1))
    }
}

/// Consolidated runtime configuration for [`serve_openai_with_server_config`] and
/// [`serve_on_listener_with_server_config`].
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub stuck_cfg: StuckDetectorConfig,
    pub result_cache_cfg: ResultCacheConfig,
    pub global_sam_cfg: GlobalSamConfig,
    pub think_leash_default: bool,
    pub quiet_stderr: bool,
    /// Optional persistent cold-restart NVMe session directory (`--session-dir`).
    pub session_dir: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            stuck_cfg: StuckDetectorConfig::default(),
            result_cache_cfg: ResultCacheConfig::from_env(),
            global_sam_cfg: GlobalSamConfig::from_env(),
            think_leash_default: crate::think_leash::ThinkLeashConfig::from_env().enabled,
            quiet_stderr: false,
            session_dir: None,
        }
    }
}

/// Runtime startup/model metadata exposed via `/v1/models` and startup banners.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerRuntimeMetadata {
    pub model_id: String,
    pub prefill_precision: String,
    pub shallow_prefix_tokens: usize,
}

/// Snapshot [`ServerRuntimeMetadata`] from an [`InferenceBackend`].
pub fn backend_runtime_metadata(backend: &dyn InferenceBackend) -> ServerRuntimeMetadata {
    ServerRuntimeMetadata {
        model_id: backend.model_id().to_string(),
        prefill_precision: backend.prefill_precision().to_string(),
        shallow_prefix_tokens: backend.shallow_prefix_tokens(),
    }
}

/// Plan the optional intermediate shallow prefix checkpoint boundary for a server request
/// (returns `Some(shallow_boundary)` when `prompt_len >= shallow_boundary * 2` and
/// `reused_tokens < shallow_boundary`; `None` when disabled or unnecessary).
pub fn plan_two_point_prefix_checkpoint(
    prompt_len: usize,
    reused_tokens: usize,
    shallow_boundary: usize,
) -> Option<usize> {
    crate::checkpoint::plan_shallow_checkpoint_boundary(
        prompt_len,
        reused_tokens,
        shallow_boundary,
    )
}

/// Attach `cfg.session_dir` (when `Some`) to `bank`, logging the resulting
/// [`crate::checkpoint::SessionRestoreReport`] to stderr and optional telemetry.
pub fn configure_checkpoint_bank_session_dir(
    bank: &mut crate::checkpoint::PrefixCheckpointBank,
    cfg: &ServerConfig,
    model_fingerprint: String,
    telemetry: Option<&TelemetryStore>,
) -> Result<Option<crate::checkpoint::SessionRestoreReport>> {
    let Some(ref dir) = cfg.session_dir else {
        return Ok(None);
    };
    let report = bank
        .set_session_dir(dir.clone(), model_fingerprint)
        .with_context(|| {
            format!(
                "Failed to initialize persistent session directory '{}'",
                dir.display()
            )
        })?;
    log_session_restore_report(dir, &report, telemetry, cfg.quiet_stderr);
    Ok(Some(report))
}

fn log_session_restore_report(
    dir: &std::path::Path,
    report: &crate::checkpoint::SessionRestoreReport,
    telemetry: Option<&TelemetryStore>,
    quiet_stderr: bool,
) {
    let msg = format!(
        "Session resume ({}): loaded={} skipped_other_model={} quarantined_corrupt={} ({:.1}ms)",
        dir.display(),
        report.loaded,
        report.skipped_other_model,
        report.quarantined_corrupt,
        report.restore_ms,
    );
    if let Some(store) = telemetry {
        store.log_event(
            "SESS",
            msg.clone(),
            if report.quarantined_corrupt > 0 {
                "warn"
            } else {
                "ok"
            },
        );
    }
    if !quiet_stderr {
        eprintln!("[pewter] {msg}");
    }
}

// =============================================================================
// Parsed Tool-Call Types & Qwen4 XML / JSON Parser
// =============================================================================

/// A parsed OpenAI-compatible function tool call extracted from model output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    /// Compact JSON object string matching OpenAI `function.arguments`.
    pub arguments: String,
}

/// Complete parsed assistant response including optional `reasoning_content`,
/// visible `content`, and extracted `tool_calls`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAssistantOutput {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Parse one or more Qwen4 XML tool calls (or JSON fallback tool calls) out of `text`,
/// stripping `<think>...</think>` prefixes and `<tool_call>...</tool_call>` blocks from
/// the returned visible content.
pub fn parse_qwen4_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let parsed = parse_assistant_output(text, None, false);
    (parsed.content, parsed.tool_calls)
}

/// Schema-aware variant of [`parse_qwen4_tool_calls`] that uses OpenAI `tools` JSON schemas
/// (when provided) to coerce parameter values cleanly.
pub fn parse_qwen4_tool_calls_with_tools(
    text: &str,
    tools: Option<&[Value]>,
) -> (String, Vec<ParsedToolCall>) {
    let parsed = parse_assistant_output(text, tools, false);
    (parsed.content, parsed.tool_calls)
}

/// Returns `true` iff `args_json` parses as a valid JSON object (`{ ... }`).
pub fn is_valid_tool_call_arguments(args_json: &str) -> bool {
    matches!(
        serde_json::from_str::<Value>(args_json.trim()),
        Ok(Value::Object(_))
    )
}

/// Extract optional `<think>...</think>` reasoning, visible content, and Qwen4 XML / JSON
/// tool calls from an assistant completion.
pub fn parse_assistant_output(
    text: &str,
    tools: Option<&[Value]>,
    enable_thinking: bool,
) -> ParsedAssistantOutput {
    parse_assistant_output_with_finish(text, tools, enable_thinking, None)
}

/// Variant of [`parse_assistant_output`] that enforces strict truncated tool-call guards
/// when `finish_reason == Some("length")`: every parsed tool call must come from a complete
/// closed `<tool_call>...</tool_call>` block with valid JSON-object `arguments`, otherwise
/// truncated tool calls are demoted to plain visible `content`.
pub fn parse_assistant_output_with_finish(
    text: &str,
    tools: Option<&[Value]>,
    enable_thinking: bool,
    finish_reason: Option<&str>,
) -> ParsedAssistantOutput {
    let strict_length = finish_reason == Some("length");
    let (reasoning_content, body) = extract_thinking(text, enable_thinking);
    let (content, tool_calls) = extract_tool_calls_from_body_strict(body, tools, strict_length);
    ParsedAssistantOutput {
        content,
        reasoning_content,
        tool_calls,
    }
}

/// Find the first `</think>` occurrence in `s` that does NOT lie inside a
/// `<tool_call>...</tool_call>` block (including an unclosed trailing `<tool_call>`).
///
/// Prevents literal `<think>` / `</think>` strings embedded inside tool-call JSON or XML
/// arguments from splitting tool payloads into `reasoning_content`.
fn find_think_close_outside_tool_call(s: &str) -> Option<usize> {
    let mut cursor = 0usize;
    while cursor < s.len() {
        let next_close = s[cursor..].find(THINK_CLOSE).map(|rel| cursor + rel);
        let next_tool = s[cursor..].find(TOOL_CALL_OPEN).map(|rel| cursor + rel);
        match (next_close, next_tool) {
            (None, _) => return None,
            (Some(c), None) => return Some(c),
            (Some(c), Some(t)) if c < t => return Some(c),
            (Some(_), Some(t)) => {
                let after_open = t + TOOL_CALL_OPEN.len();
                if let Some(rel_end) = s[after_open..].find(TOOL_CALL_CLOSE) {
                    cursor = after_open + rel_end + TOOL_CALL_CLOSE.len();
                } else {
                    // Unclosed `<tool_call>` extends to EOF: any `</think>` inside it is tool payload.
                    return None;
                }
            }
        }
    }
    None
}

fn extract_thinking(text: &str, enable_thinking: bool) -> (Option<String>, &str) {
    let trimmed_start = text.trim_start();
    if let Some(after_open) = trimmed_start.strip_prefix(THINK_OPEN) {
        if let Some(close_idx) = find_think_close_outside_tool_call(after_open) {
            let think = after_open[..close_idx].trim();
            let rest = &after_open[close_idx + THINK_CLOSE.len()..];
            let rest = rest.trim_start_matches(['\r', '\n']);
            let reasoning = if think.is_empty() {
                None
            } else {
                Some(think.to_string())
            };
            return (reasoning, rest);
        }
        return (None, text);
    }

    // When `enable_thinking` is true, Qwen4's prompt ends with `<think>`, so the model
    // emits reasoning directly followed by `</think>`. Skip any `</think>` embedded inside
    // `<tool_call>...</tool_call>` payloads so tool arguments are never split into reasoning.
    if enable_thinking && let Some(close_idx) = find_think_close_outside_tool_call(text) {
        let think = text[..close_idx].trim();
        let rest = &text[close_idx + THINK_CLOSE.len()..];
        let rest = rest.trim_start_matches(['\r', '\n']);
        let reasoning = if think.is_empty() {
            None
        } else {
            Some(think.to_string())
        };
        return (reasoning, rest);
    }

    (None, text)
}

fn strip_single_boundary_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

#[derive(Debug, Default)]
struct SchemaTypeHints {
    has_schema: bool,
    allows_string: bool,
    allows_integer: bool,
    allows_number: bool,
    allows_boolean: bool,
    allows_array: bool,
    allows_object: bool,
    allows_null: bool,
}

impl SchemaTypeHints {
    fn record_type_str(&mut self, t: &str) {
        self.has_schema = true;
        match t {
            "string" => self.allows_string = true,
            "integer" => self.allows_integer = true,
            "number" => self.allows_number = true,
            "boolean" => self.allows_boolean = true,
            "array" => self.allows_array = true,
            "object" => self.allows_object = true,
            "null" => self.allows_null = true,
            _ => {}
        }
    }

    fn record_schema(&mut self, schema: &Value) {
        let Some(obj) = schema.as_object() else {
            return;
        };
        if let Some(t) = obj.get("type") {
            match t {
                Value::String(s) => self.record_type_str(s),
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            self.record_type_str(s);
                        }
                    }
                }
                _ => {}
            }
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            if let Some(Value::Array(variants)) = obj.get(key) {
                for v in variants {
                    self.record_schema(v);
                }
            }
        }
    }

    fn string_only(&self) -> bool {
        self.has_schema
            && self.allows_string
            && !self.allows_integer
            && !self.allows_number
            && !self.allows_boolean
            && !self.allows_array
            && !self.allows_object
    }
}

/// Convert an exact whole-valued `f64` inside `i64` range to `i64`, preserving fractional
/// numbers (`0.75`, `3.14`) and out-of-range floats (inspired by `jundot/omlx` `#7093`).
fn whole_f64_to_i64(f: f64) -> Option<i64> {
    if !f.is_finite() || f.fract() != 0.0 {
        return None;
    }
    // `i64::MAX as f64` rounds up to 2^63 (`9223372036854775808.0`), which does not fit in `i64`.
    if f >= (i64::MIN as f64) && f < 9_223_372_036_854_775_808.0 {
        let i = f as i64;
        if (i as f64) == f {
            return Some(i);
        }
    }
    None
}

fn normalize_json_number(n: serde_json::Number) -> serde_json::Number {
    if n.is_i64() || n.is_u64() {
        return n;
    }
    if let Some(f) = n.as_f64()
        && let Some(i) = whole_f64_to_i64(f)
    {
        return serde_json::Number::from(i);
    }
    n
}

fn find_object_property_schema<'a>(schema: &'a Value, key: &str) -> Option<&'a Value> {
    let obj = schema.as_object()?;
    if let Some(prop) = obj
        .get("properties")
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(key))
    {
        return Some(prop);
    }
    if let Some(addl) = obj.get("additionalProperties").filter(|v| v.is_object()) {
        return Some(addl);
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(variants)) = obj.get(union_key) {
            for v in variants {
                if let Some(found) = find_object_property_schema(v, key) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn find_array_items_schema<'a>(schema: &'a Value) -> Option<&'a Value> {
    let obj = schema.as_object()?;
    if let Some(items) = obj.get("items").filter(|v| v.is_object()) {
        return Some(items);
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(variants)) = obj.get(union_key) {
            for v in variants {
                if let Some(found) = find_array_items_schema(v) {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Recursively normalize whole-valued floats (e.g. `120000.0` -> `120000`) in parsed JSON tool
/// call arguments whenever the schema allows `number` or `integer` (or no conflicting schema is
/// specified), while preserving true fractional values like `0.75`.
fn normalize_tool_arg_value(val: Value, schema: Option<&Value>) -> Value {
    match val {
        Value::Number(n) => {
            let should_normalize = match schema {
                Some(s) => {
                    let mut hints = SchemaTypeHints::default();
                    hints.record_schema(s);
                    !hints.has_schema || hints.allows_number || hints.allows_integer
                }
                None => true,
            };
            if should_normalize {
                Value::Number(normalize_json_number(n))
            } else {
                Value::Number(n)
            }
        }
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, v)| {
                    let prop_schema = schema.and_then(|s| find_object_property_schema(s, &k));
                    (k, normalize_tool_arg_value(v, prop_schema))
                })
                .collect(),
        ),
        Value::Array(arr) => {
            let item_schema = schema.and_then(find_array_items_schema);
            Value::Array(
                arr.into_iter()
                    .map(|v| normalize_tool_arg_value(v, item_schema))
                    .collect(),
            )
        }
        other => other,
    }
}

fn lookup_tool_parameters_schema<'a>(
    tools: Option<&'a [Value]>,
    fn_name: &str,
) -> Option<&'a Value> {
    let tools = tools?;
    for tool in tools {
        let fn_obj = tool
            .get("function")
            .and_then(|v| v.as_object())
            .or_else(|| tool.as_object());
        let Some(fn_obj) = fn_obj else {
            continue;
        };
        if fn_obj.get("name").and_then(|v| v.as_str()) != Some(fn_name) {
            continue;
        }
        return fn_obj
            .get("parameters")
            .or_else(|| fn_obj.get("input_schema"));
    }
    None
}

fn lookup_param_schema<'a>(
    tools: Option<&'a [Value]>,
    fn_name: &str,
    param_name: &str,
) -> (SchemaTypeHints, Option<&'a Value>) {
    let mut hints = SchemaTypeHints::default();
    let prop = lookup_tool_parameters_schema(tools, fn_name)
        .and_then(|params| find_object_property_schema(params, param_name));
    if let Some(p) = prop {
        hints.record_schema(p);
    }
    (hints, prop)
}

fn coerce_parameter_value(
    raw: &str,
    hints: &SchemaTypeHints,
    prop_schema: Option<&Value>,
) -> Value {
    let trimmed = raw.trim();

    if hints.has_schema {
        if hints.allows_null && trimmed == "null" {
            return Value::Null;
        }
        if hints.string_only() {
            return Value::String(raw.to_string());
        }
        if hints.allows_boolean {
            match trimmed {
                "true" | "True" | "TRUE" => return Value::Bool(true),
                "false" | "False" | "FALSE" => return Value::Bool(false),
                _ => {}
            }
        }
        if hints.allows_integer {
            if let Ok(i) = trimmed.parse::<i64>() {
                return Value::Number(i.into());
            }
            if let Ok(u) = trimmed.parse::<u64>() {
                return Value::Number(u.into());
            }
            if let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
                && let Some(f) = n.as_f64()
                && let Some(i) = whole_f64_to_i64(f)
            {
                return Value::Number(i.into());
            }
        }
        if hints.allows_number
            && let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
        {
            return Value::Number(normalize_json_number(n));
        }
        if hints.allows_array
            && trimmed.starts_with('[')
            && trimmed.ends_with(']')
            && let Ok(val @ Value::Array(_)) = serde_json::from_str::<Value>(trimmed)
        {
            return normalize_tool_arg_value(val, prop_schema);
        }
        if hints.allows_object
            && trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && let Ok(val @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed)
        {
            return normalize_tool_arg_value(val, prop_schema);
        }
        if hints.allows_string {
            return Value::String(raw.to_string());
        }
        // Fallback for non-string schemas if model emitted valid JSON literal.
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return normalize_tool_arg_value(v, prop_schema);
        }
        return Value::String(raw.to_string());
    }

    // No schema available: infer JSON bool / null / array / object / number cleanly while
    // keeping strings (including multiline code and quoted text) intact.
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    if ((trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']')))
        && let Ok(val) = serde_json::from_str::<Value>(trimmed)
    {
        return normalize_tool_arg_value(val, None);
    }
    if raw == trimmed
        && !trimmed.is_empty()
        && let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
    {
        return Value::Number(normalize_json_number(n));
    }
    Value::String(raw.to_string())
}

fn find_closing_parameter(body: &str, start: usize) -> Option<usize> {
    const PARAM_CLOSE: &str = "</parameter>";
    let mut search_from = start;
    let mut first_match: Option<usize> = None;

    while let Some(rel) = body[search_from..].find(PARAM_CLOSE) {
        let abs = search_from + rel;
        if first_match.is_none() {
            first_match = Some(abs);
        }
        let after = body[abs + PARAM_CLOSE.len()..].trim_start();
        if after.is_empty() || after.starts_with("<parameter=") {
            return Some(abs);
        }
        search_from = abs + PARAM_CLOSE.len();
    }
    first_match
}

fn find_closing_function(block: &str, start: usize) -> Option<usize> {
    const FN_CLOSE: &str = "</function>";
    let mut search_from = start;
    let mut last_match: Option<usize> = None;

    while let Some(rel) = block[search_from..].find(FN_CLOSE) {
        let abs = search_from + rel;
        last_match = Some(abs);
        let after = block[abs + FN_CLOSE.len()..].trim_start();
        if after.is_empty() || after.starts_with("<function=") {
            return Some(abs);
        }
        search_from = abs + FN_CLOSE.len();
    }
    last_match
}

fn parse_qwen4_xml_block_checked(block: &str, tools: Option<&[Value]>) -> (Vec<(String, String)>, bool) {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let mut parsed = Vec::new();
    let mut truncated = false;
    let mut cursor = 0usize;

    while let Some(rel_fn) = block[cursor..].find(FN_OPEN) {
        let fn_start = cursor + rel_fn + FN_OPEN.len();
        let Some(rel_gt) = block[fn_start..].find('>') else {
            truncated = true;
            break;
        };
        let raw_fn_name = block[fn_start..fn_start + rel_gt].trim();
        let body_start = fn_start + rel_gt + 1;
        let Some(fn_end) = find_closing_function(block, body_start) else {
            truncated = true;
            break;
        };
        let fn_body = &block[body_start..fn_end];
        cursor = fn_end + FN_CLOSE.len();

        if raw_fn_name.is_empty() {
            continue;
        }
        let fn_name = normalize_dotted_tool_name(raw_fn_name, tools);

        let mut args_map = serde_json::Map::new();
        let mut p_cursor = 0usize;
        while let Some(rel_p) = fn_body[p_cursor..].find(PARAM_OPEN) {
            let p_name_start = p_cursor + rel_p + PARAM_OPEN.len();
            let Some(rel_p_gt) = fn_body[p_name_start..].find('>') else {
                truncated = true;
                break;
            };
            let param_name = fn_body[p_name_start..p_name_start + rel_p_gt].trim();
            let val_start = p_name_start + rel_p_gt + 1;
            let Some(val_end) = find_closing_parameter(fn_body, val_start) else {
                truncated = true;
                break;
            };
            let raw_val = strip_single_boundary_newlines(&fn_body[val_start..val_end]);
            p_cursor = val_end + PARAM_CLOSE.len();

            if !param_name.is_empty() {
                let (hints, prop_schema) = lookup_param_schema(tools, &fn_name, param_name);
                let coerced = coerce_parameter_value(raw_val, &hints, prop_schema);
                args_map.insert(param_name.to_string(), coerced);
            }
        }

        let args_json =
            serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".to_string());
        parsed.push((fn_name, args_json));
    }

    (parsed, truncated)
}

fn parse_json_tool_call_block(block: &str, tools: Option<&[Value]>) -> Vec<(String, String)> {
    let trimmed = block.trim();
    if !trimmed.starts_with('{') && !trimmed.starts_with('[') {
        return Vec::new();
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return Vec::new();
    };

    let items: Vec<&Value> = match &val {
        Value::Array(arr) => arr.iter().collect(),
        Value::Object(_) => vec![&val],
        _ => return Vec::new(),
    };

    let mut out = Vec::new();
    for item in items {
        let fn_obj = item
            .get("function")
            .and_then(|v| v.as_object())
            .or_else(|| item.as_object());
        let Some(fn_obj) = fn_obj else {
            continue;
        };
        let Some(raw_name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let raw_name = raw_name.trim();
        if raw_name.is_empty() {
            continue;
        }
        let name = normalize_dotted_tool_name(raw_name, tools);
        let params_schema = lookup_tool_parameters_schema(tools, &name);
        let args_str = match fn_obj.get("arguments") {
            Some(Value::Object(map)) => {
                let normalized =
                    normalize_tool_arg_value(Value::Object(map.clone()), params_schema);
                serde_json::to_string(&normalized).unwrap_or_else(|_| "{}".into())
            }
            Some(Value::String(s)) => {
                let st = s.trim();
                if st.is_empty() {
                    "{}".to_string()
                } else if let Ok(val @ Value::Object(_)) = serde_json::from_str::<Value>(st) {
                    let normalized = normalize_tool_arg_value(val, params_schema);
                    serde_json::to_string(&normalized).unwrap_or_else(|_| "{}".into())
                } else {
                    st.to_string()
                }
            }
            _ => "{}".to_string(),
        };
        out.push((name, args_str));
    }
    out
}

/// Validate sampling `temperature`: must be finite and `>= 0.0` (`jundot/omlx` `17c645a9`).
#[inline]
pub fn validate_temperature(temp: Option<f32>) -> std::result::Result<f32, &'static str> {
    let t = temp.unwrap_or(DEFAULT_TEMPERATURE);
    if !t.is_finite() || t < 0.0 {
        return Err("temperature must be a finite non-negative number (>= 0.0)");
    }
    Ok(t)
}

/// Collect declared tool names from OpenAI `tools` definitions (both nested
/// `{"type":"function","function":{"name":...}}` and flat `{"type":"function","name":...}`).
fn declared_tool_names(tools: &[Value]) -> std::collections::HashSet<&str> {
    let mut names = std::collections::HashSet::with_capacity(tools.len());
    for tool in tools {
        let fn_obj = tool
            .get("function")
            .and_then(|v| v.as_object())
            .or_else(|| tool.as_object());
        if let Some(name) = fn_obj
            .and_then(|o| o.get("name"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            names.insert(name);
        }
    }
    names
}

/// Filter out truly undeclared tool calls when `tools` were explicitly declared so hallucinated
/// or undeclared `<tool_call>` blocks fall back cleanly to plain text content (`spark.cu` `0fe850c24e`).
fn filter_declared_tool_calls(
    mut calls: Vec<(String, String)>,
    tools: Option<&[Value]>,
) -> Vec<(String, String)> {
    let Some(ts) = tools else {
        return calls;
    };
    if ts.is_empty() || calls.is_empty() {
        return calls;
    }
    let declared = declared_tool_names(ts);
    if declared.is_empty() {
        return calls;
    }
    calls.retain(|(name, _)| declared.contains(name.as_str()));
    calls
}

fn parse_tool_call_inner_checked(
    inner: &str,
    tools: Option<&[Value]>,
) -> (Vec<(String, String)>, bool) {
    let (xml_calls, xml_truncated) = parse_qwen4_xml_block_checked(inner, tools);
    if !xml_calls.is_empty() || xml_truncated {
        return (filter_declared_tool_calls(xml_calls, tools), xml_truncated);
    }
    let json_calls = filter_declared_tool_calls(parse_json_tool_call_block(inner, tools), tools);
    let json_invalid_args = json_calls
        .iter()
        .any(|(_, args)| !is_valid_tool_call_arguments(args));
    (json_calls, json_invalid_args)
}

fn extract_tool_calls_from_body_strict(
    body: &str,
    tools: Option<&[Value]>,
    strict_length: bool,
) -> (String, Vec<ParsedToolCall>) {
    let mut parsed_calls: Vec<ParsedToolCall> = Vec::new();
    let mut stripped_ranges: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_open) = body[cursor..].find(TOOL_CALL_OPEN) {
        let open_pos = cursor + rel_open;
        let inner_start = open_pos + TOOL_CALL_OPEN.len();

        if let Some(rel_close) = body[inner_start..].find(TOOL_CALL_CLOSE) {
            let close_pos = inner_start + rel_close;
            let block_end = close_pos + TOOL_CALL_CLOSE.len();
            let inner = &body[inner_start..close_pos];
            let (calls, truncated) = parse_tool_call_inner_checked(inner, tools);
            let args_valid = calls
                .iter()
                .all(|(_, args)| is_valid_tool_call_arguments(args));
            let accept = !calls.is_empty() && (!strict_length || (!truncated && args_valid));
            if accept {
                for (name, arguments) in calls {
                    let id = format!("call_pups_{}", parsed_calls.len() + 1);
                    parsed_calls.push(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
                stripped_ranges.push((open_pos, block_end));
            }
            cursor = block_end;
        } else {
            // When `finish_reason == "length"`, NEVER accept an unclosed `<tool_call>` block:
            // demote it to plain content so agent harnesses never execute a truncated call.
            if !strict_length {
                // Unclosed `<tool_call>` at normal stop EOF: only accept if it contains a complete
                // `</function>` followed only by whitespace and valid JSON arguments.
                let tail = &body[inner_start..];
                if let Some(fn_end) = tail.rfind("</function>") {
                    let after = tail[fn_end + "</function>".len()..].trim();
                    if after.is_empty() {
                        let (calls, truncated) = parse_tool_call_inner_checked(tail, tools);
                        if !truncated
                            && !calls.is_empty()
                            && calls.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                        {
                            for (name, arguments) in calls {
                                let id = format!("call_pups_{}", parsed_calls.len() + 1);
                                parsed_calls.push(ParsedToolCall {
                                    id,
                                    name,
                                    arguments,
                                });
                            }
                            stripped_ranges.push((open_pos, body.len()));
                        }
                    }
                }
            }
            break;
        }
    }

    if stripped_ranges.is_empty() {
        return (body.to_string(), parsed_calls);
    }

    let mut visible = String::with_capacity(body.len());
    let mut pos = 0usize;
    for (start, end) in stripped_ranges {
        if start > pos {
            visible.push_str(&body[pos..start]);
        }
        pos = end;
    }
    if pos < body.len() {
        visible.push_str(&body[pos..]);
    }

    (visible.trim().to_string(), parsed_calls)
}

// =============================================================================
// OpenAI Request & Response Wire Types
// =============================================================================

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageIn>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    use_dflash: Option<bool>,
    #[serde(default)]
    think_leash: Option<bool>,
    #[serde(default)]
    thinking_answer_room: Option<usize>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    pub cache_salt: Option<String>,
}

fn parse_sampling_penalties(
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    logit_bias: Option<&HashMap<String, f32>>,
) -> SamplingPenalties {
    let freq = frequency_penalty
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0);
    let pres = presence_penalty
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
        .clamp(-2.0, 2.0);
    let rep = repetition_penalty
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
        .clamp(0.1, 10.0);
    let mut bias_vec: Vec<(u32, f32)> = Vec::new();
    if let Some(map) = logit_bias {
        for (k, &v) in map {
            if v.is_finite()
                && let Ok(tid) = k.trim().parse::<u32>()
            {
                bias_vec.push((tid, v.clamp(-100.0, 100.0)));
            }
        }
        bias_vec.sort_unstable_by_key(|&(tid, _)| tid);
    }
    SamplingPenalties {
        frequency_penalty: freq,
        presence_penalty: pres,
        repetition_penalty: rep,
        logit_bias: bias_vec,
    }
}

#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

/// Normalize per-request `reasoning_effort` (`none|low|medium|high|xhigh`, plus common
/// aliases `off`/`0` -> `none`, `minimal` -> `low`, `med` -> `medium`, `max` -> `xhigh`).
pub fn normalize_reasoning_effort(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim().to_ascii_lowercase();
    match s.as_str() {
        "none" | "off" | "0" => Some("none".to_string()),
        "low" | "minimal" => Some("low".to_string()),
        "medium" | "med" => Some("medium".to_string()),
        "high" => Some("high".to_string()),
        "xhigh" | "max" | "extra_high" => Some("xhigh".to_string()),
        _ => None,
    }
}

/// Map Anthropic `thinking` (`{type, budget_tokens, effort}`) and optional top-level /
/// `output_config` effort into canonical `(enable_thinking, reasoning_effort)`.
pub fn anthropic_thinking_to_reasoning_effort(
    thinking_type: Option<&str>,
    thinking_effort: Option<&str>,
    budget_tokens: Option<usize>,
    top_level_effort: Option<&str>,
    output_effort: Option<&str>,
) -> (bool, Option<String>) {
    let explicit_effort = normalize_reasoning_effort(
        thinking_effort
            .or(top_level_effort)
            .or(output_effort),
    );
    let kind = thinking_type
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    if kind == "disabled" {
        return (false, Some("none".to_string()));
    }

    let enabled_kind = kind == "enabled" || kind == "adaptive";
    if let Some(eff) = explicit_effort {
        let enable = if kind.is_empty() || enabled_kind {
            eff != "none"
        } else {
            false
        };
        return (enable, Some(eff));
    }

    if enabled_kind {
        let budget_eff = budget_tokens.map(|b| match b {
            0 => "none".to_string(),
            1..=2048 => "low".to_string(),
            2049..=8192 => "medium".to_string(),
            8193..=16384 => "high".to_string(),
            _ => "xhigh".to_string(),
        });
        let enable = budget_eff.as_deref() != Some("none");
        return (enable, budget_eff);
    }

    (false, None)
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ChatMessageIn {
    role: String,
    #[serde(default)]
    content: MessageContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(untagged)]
enum MessageContent {
    #[default]
    Null,
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ContentPart {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Value>,
}

impl MessageContent {
    fn as_text(&self) -> String {
        match self {
            MessageContent::Null => String::new(),
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    if (p.kind.is_empty() || p.kind == "text")
                        && let Some(ref t) = p.text
                    {
                        out.push_str(t);
                    }
                }
                out
            }
        }
    }
}

fn parse_stop_sequences(stop: Option<&Value>) -> Vec<String> {
    match stop {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn is_tool_choice_none(tool_choice: Option<&Value>) -> bool {
    matches!(tool_choice, Some(Value::String(s)) if s.eq_ignore_ascii_case("none"))
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Serialize)]
struct Timings {
    prompt_tokens: usize,
    completion_tokens: usize,
    predicted_per_second: f64,
    elapsed_ms: f64,
}

#[derive(Debug, Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
    timings: Timings,
}

#[derive(Debug, Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatMessageOut,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs>,
    finish_reason: String,
}

#[derive(Debug, Serialize)]
struct OpenAiFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct OpenAiToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiFunctionCall,
}

#[derive(Debug, Serialize)]
struct OpenAiToolCallDelta {
    index: usize,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiFunctionCall,
}

#[derive(Debug, Serialize)]
struct ChatMessageOut {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCall>>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<Timings>,
}

#[derive(Debug, Serialize)]
struct ChatChunkChoice {
    index: usize,
    delta: ChatDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChoiceLogprobs>,
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Serialize)]
struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

// =============================================================================
// Streaming Tool-Call State Machine
// =============================================================================

/// Longest suffix of `haystack` that is a proper prefix of ASCII `needle`.
/// Because `needle` is pure ASCII, `haystack.len() - k` is always a valid UTF-8 boundary.
fn longest_suffix_prefix_len(haystack: &str, needle: &str) -> usize {
    let max_k = haystack.len().min(needle.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if haystack.ends_with(&needle[..k]) {
            return k;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamMode {
    Thinking,
    Normal,
    InToolCall,
}

struct SseState {
    rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
    req_id: String,
    created: u64,
    model: String,
    include_usage: bool,
    tools_active: bool,
    tools: Option<Vec<Value>>,
    t0: Instant,
    sent_role: bool,
    done: bool,
    finished: bool,
    pending_events: VecDeque<Event>,

    // Tool-call / thinking streaming buffer state (used only when `tools_active == true`)
    mode: StreamMode,
    pending_text: String,
    tool_buf: String,
    suppress_leading_ws: bool,
    has_emitted_any: bool,
    emitted_tool_calls: usize,
    last_prompt_tokens: usize,
    last_completion_tokens: usize,
    last_tok_per_sec: f64,
}

impl SseState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
        req_id: String,
        created: u64,
        model: String,
        include_usage: bool,
        tools_active: bool,
        tools: Option<Vec<Value>>,
        enable_thinking: bool,
        t0: Instant,
    ) -> Self {
        Self {
            rx,
            req_id,
            created,
            model,
            include_usage,
            tools_active,
            tools,
            t0,
            sent_role: false,
            done: false,
            finished: false,
            pending_events: VecDeque::new(),
            mode: if tools_active && enable_thinking {
                StreamMode::Thinking
            } else {
                StreamMode::Normal
            },
            pending_text: String::new(),
            tool_buf: String::new(),
            suppress_leading_ws: true,
            has_emitted_any: false,
            emitted_tool_calls: 0,
            last_prompt_tokens: 0,
            last_completion_tokens: 0,
            last_tok_per_sec: 0.0,
        }
    }

    fn take_role(&mut self) -> Option<&'static str> {
        if !self.sent_role {
            self.sent_role = true;
            Some("assistant")
        } else {
            None
        }
    }

    fn push_delta_event(
        &mut self,
        delta: ChatDelta,
        finish_reason: Option<String>,
        usage: Option<Usage>,
        timings: Option<Timings>,
    ) {
        self.push_delta_event_with_logprobs(delta, None, finish_reason, usage, timings);
    }

    fn push_delta_event_with_logprobs(
        &mut self,
        delta: ChatDelta,
        logprobs: Option<ChoiceLogprobs>,
        finish_reason: Option<String>,
        usage: Option<Usage>,
        timings: Option<Timings>,
    ) {
        let payload = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta,
                logprobs,
                finish_reason,
            }],
            usage,
            timings,
        };
        let data = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
        self.pending_events.push_back(Event::default().data(data));
    }

    fn emit_content(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        self.has_emitted_any = true;
        self.suppress_leading_ws = false;
        let role = self.take_role();
        self.push_delta_event(
            ChatDelta {
                role,
                content: Some(text),
                ..Default::default()
            },
            None,
            None,
            None,
        );
    }

    fn emit_reasoning(&mut self, text: String) {
        if text.is_empty() {
            return;
        }
        self.has_emitted_any = true;
        let role = self.take_role();
        self.push_delta_event(
            ChatDelta {
                role,
                reasoning_content: Some(text),
                ..Default::default()
            },
            None,
            None,
            None,
        );
    }

    fn emit_tool_calls(&mut self, calls: Vec<(String, String)>) {
        for (name, arguments) in calls {
            let idx = self.emitted_tool_calls;
            self.emitted_tool_calls += 1;
            self.has_emitted_any = true;
            self.suppress_leading_ws = true;
            let role = self.take_role();
            let id = next_tool_call_id();
            self.push_delta_event(
                ChatDelta {
                    role,
                    tool_calls: Some(vec![OpenAiToolCallDelta {
                        index: idx,
                        id,
                        kind: "function",
                        function: OpenAiFunctionCall { name, arguments },
                    }]),
                    ..Default::default()
                },
                None,
                None,
                None,
            );
        }
    }

    fn push_chunk(&mut self, chunk: GenChunk) {
        if let Some((done, total)) = parse_prefill_progress(&chunk) {
            self.pending_events
                .push_back(sse_prefill_progress_event(done, total));
            return;
        }
        if chunk.prompt_tokens > 0 {
            self.last_prompt_tokens = chunk.prompt_tokens;
        }
        if chunk.completion_tokens > 0 {
            self.last_completion_tokens = chunk.completion_tokens;
        }
        if chunk.tok_per_sec > 0.0 {
            self.last_tok_per_sec = chunk.tok_per_sec;
        }

        if !self.tools_active {
            // Fast path: zero buffering delay when no tools are provided.
            let role = self.take_role();
            let is_final = chunk.finish_reason.is_some();
            let content = if chunk.text.is_empty() && is_final {
                None
            } else {
                Some(chunk.text)
            };
            let usage = if is_final && self.include_usage {
                Some(Usage {
                    prompt_tokens: chunk.prompt_tokens,
                    completion_tokens: chunk.completion_tokens,
                    total_tokens: chunk.prompt_tokens + chunk.completion_tokens,
                })
            } else {
                None
            };
            let timings = if is_final {
                Some(Timings {
                    prompt_tokens: chunk.prompt_tokens,
                    completion_tokens: chunk.completion_tokens,
                    predicted_per_second: chunk.tok_per_sec,
                    elapsed_ms: self.t0.elapsed().as_secs_f64() * 1000.0,
                })
            } else {
                None
            };
            if is_final {
                self.finished = true;
            }
            let logprobs = chunk
                .token_logprobs
                .filter(|v| !v.is_empty())
                .map(|content| ChoiceLogprobs { content });
            self.push_delta_event_with_logprobs(
                ChatDelta {
                    role,
                    content,
                    ..Default::default()
                },
                logprobs,
                chunk.finish_reason,
                usage,
                timings,
            );
            return;
        }

        // Tool-aware streaming path.
        if !chunk.text.is_empty() {
            match self.mode {
                StreamMode::Thinking | StreamMode::Normal => self.pending_text.push_str(&chunk.text),
                StreamMode::InToolCall => self.tool_buf.push_str(&chunk.text),
            }
            self.drain_tool_buffers();
        }

        if let Some(finish_reason) = chunk.finish_reason {
            self.finish_tool_stream(
                Some(finish_reason),
                chunk.prompt_tokens,
                chunk.completion_tokens,
                chunk.tok_per_sec,
            );
        }
    }

    fn drain_tool_buffers(&mut self) {
        loop {
            match self.mode {
                StreamMode::Thinking => {
                    // If the assistant opens directly with `<tool_call>` while `enable_thinking`
                    // initialized the stream in `Thinking` mode, switch to `Normal`/`InToolCall`
                    // so literal `<think>`/`</think>` inside tool arguments are never split into reasoning.
                    if self.tools_active && !self.has_emitted_any {
                        let trimmed = self.pending_text.trim_start();
                        if trimmed.starts_with(TOOL_CALL_OPEN) {
                            self.mode = StreamMode::Normal;
                            continue;
                        }
                        if !trimmed.is_empty() && TOOL_CALL_OPEN.starts_with(trimmed) {
                            break;
                        }
                    }
                    if let Some(close_pos) = self.pending_text.find(THINK_CLOSE) {
                        let think_part = self.pending_text[..close_pos].to_string();
                        let after = self.pending_text[close_pos + THINK_CLOSE.len()..]
                            .trim_start_matches(['\r', '\n'])
                            .to_string();
                        self.pending_text = after;
                        self.emit_reasoning(think_part);
                        self.mode = StreamMode::Normal;
                        self.suppress_leading_ws = true;
                        continue;
                    }
                    let hold = longest_suffix_prefix_len(&self.pending_text, THINK_CLOSE);
                    let safe_len = self.pending_text.len() - hold;
                    if safe_len > 0 {
                        let emit = self.pending_text[..safe_len].to_string();
                        self.pending_text.drain(..safe_len);
                        self.emit_reasoning(emit);
                    }
                    break;
                }
                StreamMode::Normal => {
                    // Handle explicit `<think>` tag at the very start of the assistant turn.
                    if !self.has_emitted_any {
                        let trimmed = self.pending_text.trim_start();
                        if let Some(after) = trimmed.strip_prefix(THINK_OPEN) {
                            self.pending_text = after.to_string();
                            self.mode = StreamMode::Thinking;
                            continue;
                        }
                        if !trimmed.is_empty() && THINK_OPEN.starts_with(trimmed) {
                            break;
                        }
                    }

                    if let Some(open_pos) = self.pending_text.find(TOOL_CALL_OPEN) {
                        let before = self.pending_text[..open_pos].to_string();
                        let rest = self.pending_text[open_pos..].to_string();
                        self.pending_text.clear();
                        if !before.is_empty() && !(self.suppress_leading_ws && before.trim().is_empty())
                        {
                            self.emit_content(before);
                        }
                        self.tool_buf = rest;
                        self.mode = StreamMode::InToolCall;
                        continue;
                    }

                    // Hold brief leading whitespace before `<tool_call>` (or between consecutive
                    // `<tool_call>` blocks) so pure tool-call turns do not emit stray `\n` deltas.
                    if self.suppress_leading_ws
                        && self.pending_text.trim().is_empty()
                        && self.pending_text.len() <= 32
                    {
                        break;
                    }

                    let hold = longest_suffix_prefix_len(&self.pending_text, TOOL_CALL_OPEN);
                    let safe_len = self.pending_text.len() - hold;
                    if safe_len > 0 {
                        let emit = self.pending_text[..safe_len].to_string();
                        self.pending_text.drain(..safe_len);
                        self.emit_content(emit);
                    }
                    break;
                }
                StreamMode::InToolCall => {
                    if let Some(close_pos) = self.tool_buf.find(TOOL_CALL_CLOSE) {
                        let block_end = close_pos + TOOL_CALL_CLOSE.len();
                        let inner_start = TOOL_CALL_OPEN.len();
                        let inner = &self.tool_buf[inner_start..close_pos];
                        let (parsed, truncated) =
                            parse_tool_call_inner_checked(inner, self.tools.as_deref());
                        let full_block = self.tool_buf[..block_end].to_string();
                        let remaining = self.tool_buf[block_end..].to_string();
                        self.tool_buf.clear();

                        if !truncated
                            && !parsed.is_empty()
                            && parsed.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                        {
                            self.emit_tool_calls(parsed);
                        } else {
                            self.emit_content(full_block);
                        }
                        self.pending_text = remaining;
                        self.mode = StreamMode::Normal;
                        continue;
                    }
                    break;
                }
            }
        }
    }

    fn finish_tool_stream(
        &mut self,
        backend_finish_reason: Option<String>,
        prompt_tokens: usize,
        completion_tokens: usize,
        tok_per_sec: f64,
    ) {
        if self.finished {
            return;
        }
        self.finished = true;

        let p_toks = if prompt_tokens > 0 {
            prompt_tokens
        } else {
            self.last_prompt_tokens
        };
        let c_toks = if completion_tokens > 0 {
            completion_tokens
        } else {
            self.last_completion_tokens
        };
        let tps = if tok_per_sec > 0.0 {
            tok_per_sec
        } else {
            self.last_tok_per_sec
        };

        let hit_length = backend_finish_reason.as_deref() == Some("length");

        if self.tools_active {
            match self.mode {
                StreamMode::Thinking => {
                    let rem = std::mem::take(&mut self.pending_text);
                    if !rem.is_empty() {
                        self.emit_reasoning(rem);
                    }
                }
                StreamMode::Normal => {
                    let rem = std::mem::take(&mut self.pending_text);
                    if !rem.is_empty()
                        && !(self.emitted_tool_calls > 0 && rem.trim().is_empty())
                    {
                        self.emit_content(rem);
                    }
                }
                StreamMode::InToolCall => {
                    let rem = std::mem::take(&mut self.tool_buf);
                    if hit_length {
                        // Truncated tool call on `length`: demote raw block to plain content.
                        if !rem.is_empty() {
                            self.emit_content(rem);
                        }
                    } else if let Some(inner) = rem.strip_prefix(TOOL_CALL_OPEN) {
                        let (parsed, truncated) = if inner
                            .rfind("</function>")
                            .is_some_and(|i| inner[i + "</function>".len()..].trim().is_empty())
                        {
                            parse_tool_call_inner_checked(inner, self.tools.as_deref())
                        } else {
                            (Vec::new(), true)
                        };
                        if !truncated
                            && !parsed.is_empty()
                            && parsed.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                        {
                            self.emit_tool_calls(parsed);
                        } else if !rem.is_empty() {
                            self.emit_content(rem);
                        }
                    } else if !rem.is_empty() {
                        self.emit_content(rem);
                    }
                }
            }
        }

        let final_reason = if hit_length {
            "length".to_string()
        } else if self.emitted_tool_calls > 0 {
            "tool_calls".to_string()
        } else {
            backend_finish_reason.unwrap_or_else(|| "stop".to_string())
        };

        let role = self.take_role();
        let usage = if self.include_usage {
            Some(Usage {
                prompt_tokens: p_toks,
                completion_tokens: c_toks,
                total_tokens: p_toks + c_toks,
            })
        } else {
            None
        };
        let timings = Some(Timings {
            prompt_tokens: p_toks,
            completion_tokens: c_toks,
            predicted_per_second: tps,
            elapsed_ms: self.t0.elapsed().as_secs_f64() * 1000.0,
        });
        self.push_delta_event(
            ChatDelta {
                role,
                ..Default::default()
            },
            Some(final_reason),
            usage,
            timings,
        );
    }
}

// =============================================================================
// Agent-Loop Stuck Detector (Repeat / A-B-A-B / Repeated Tool Errors)
// =============================================================================

/// Server-side agent stuck-loop detection mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StuckDetectorMode {
    /// Disable stuck-loop analysis completely.
    Off,
    /// Log & count trips without modifying requests.
    Observe,
    /// On trip, strip tools for one turn and inject a diagnosis prompt to break the loop.
    Enforce,
}

impl StuckDetectorMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "enforce" => Ok(Self::Enforce),
            "observe" => Ok(Self::Observe),
            "off" => Ok(Self::Off),
            other => anyhow::bail!(
                "Unsupported --stuck-detector mode '{other}' (expected: enforce, observe, off)"
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Observe => "observe",
            Self::Enforce => "enforce",
        }
    }
}

/// Configuration for the server-side agent stuck-loop detector.
#[derive(Debug, Clone)]
pub struct StuckDetectorConfig {
    pub mode: StuckDetectorMode,
    /// Trip after this many argument-identical calls to the same tool in one conversation (default 3).
    pub repeat_limit: usize,
    /// Trip when the last N tool calls strictly alternate A-B-A-B (even, >= 4, default 6).
    pub alt_window: usize,
    /// Trip after this many consecutive identical error returns from the same tool (default 2).
    pub error_limit: usize,
    /// Extra tool names explicitly allowed to repeat without tripping.
    pub whitelist: Vec<String>,
}

impl Default for StuckDetectorConfig {
    fn default() -> Self {
        Self {
            mode: StuckDetectorMode::Enforce,
            repeat_limit: 3,
            alt_window: 6,
            error_limit: 2,
            whitelist: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StuckTripKind {
    Repeat,
    Alternating,
    RepeatedError,
}

impl StuckTripKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Repeat => "repeat_identical_call",
            Self::Alternating => "alternating_pair",
            Self::RepeatedError => "repeated_tool_error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StuckTrip {
    pub kind: StuckTripKind,
    pub tool: String,
    pub count: usize,
    pub summary: String,
}

#[derive(Default)]
struct StuckStats {
    total_trips: AtomicU64,
    repeat_trips: AtomicU64,
    alt_trips: AtomicU64,
    error_trips: AtomicU64,
}

impl StuckStats {
    fn record(&self, kind: StuckTripKind) {
        self.total_trips.fetch_add(1, Ordering::Relaxed);
        match kind {
            StuckTripKind::Repeat => {
                self.repeat_trips.fetch_add(1, Ordering::Relaxed);
            }
            StuckTripKind::Alternating => {
                self.alt_trips.fetch_add(1, Ordering::Relaxed);
            }
            StuckTripKind::RepeatedError => {
                self.error_trips.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn is_whitelisted_tool(name: &str, cfg: &StuckDetectorConfig) -> bool {
    let lower = name.to_ascii_lowercase();
    if cfg
        .whitelist
        .iter()
        .any(|w| w.eq_ignore_ascii_case(name))
    {
        return true;
    }
    // Auto-whitelist polling/waiting/status tools.
    ["poll", "wait", "status", "sleep", "watch"]
        .iter()
        .any(|kw| lower.contains(kw))
}

fn normalize_tool_args_sig(raw_args: &Value) -> String {
    match raw_args {
        Value::String(s) => {
            if let Ok(parsed) = serde_json::from_str::<Value>(s.trim()) {
                serde_json::to_string(&parsed).unwrap_or_else(|_| s.trim().to_string())
            } else {
                s.trim().to_string()
            }
        }
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn looks_like_tool_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "error",
        "failed",
        "traceback",
        "exception",
        "not found",
        "no such file",
        "permission denied",
        "exit code",
        "command exited with",
        "syntaxerror",
        "typeerror",
        "valueerror",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

/// Inspect a conversation's message history for runaway tool-call loops.
pub fn detect_stuck_loop(raw_messages: &[Value], cfg: &StuckDetectorConfig) -> Option<StuckTrip> {
    if cfg.mode == StuckDetectorMode::Off {
        return None;
    }

    let mut calls: Vec<(String, String)> = Vec::new();
    let mut call_id_to_name: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut tool_results: Vec<(String, String)> = Vec::new();

    for msg in raw_messages {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "assistant"
            && let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array())
        {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if name.is_empty() {
                    continue;
                }
                if !id.is_empty() {
                    call_id_to_name.insert(id.to_string(), name.clone());
                }
                let args = fn_obj.get("arguments").unwrap_or(&Value::Null);
                let sig = normalize_tool_args_sig(args);
                calls.push((name, sig));
            }
        } else if role == "tool" {
            let tool_name = msg
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| {
                    msg.get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .and_then(|id| call_id_to_name.get(id).cloned())
                })
                .unwrap_or_else(|| "tool".to_string());
            let content = match msg.get("content") {
                Some(Value::String(s)) => s.trim().to_string(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            tool_results.push((tool_name, content));
        }
    }

    // 1. Consecutive identical tool errors from the same tool (normalizing volatile shell
    //    metadata such as timestamps, PIDs, durations, and hex addresses; `antirez/ds4` `c3800535`).
    if cfg.error_limit >= 2 && tool_results.len() >= cfg.error_limit {
        let (last_tool, last_err) = tool_results.last().unwrap();
        if !last_err.is_empty()
            && !is_whitelisted_tool(last_tool, cfg)
            && looks_like_tool_error(last_err)
        {
            let norm_last_err = crate::think_leash::strip_volatile_metadata(last_err);
            let mut run = 0usize;
            for (t, c) in tool_results.iter().rev() {
                if t == last_tool
                    && (c == last_err
                        || crate::think_leash::strip_volatile_metadata(c) == norm_last_err)
                {
                    run += 1;
                } else {
                    break;
                }
            }
            if run >= cfg.error_limit {
                return Some(StuckTrip {
                    kind: StuckTripKind::RepeatedError,
                    tool: last_tool.clone(),
                    count: run,
                    summary: format!(
                        "Tool '{last_tool}' returned the exact same error {run} consecutive times."
                    ),
                });
            }
        }
    }

    // 2. Identical (tool, arguments) repeated >= repeat_limit times (triggered on latest call).
    if cfg.repeat_limit >= 2
        && let Some(last_call) = calls.last()
        && !is_whitelisted_tool(&last_call.0, cfg)
    {
        let count = calls.iter().filter(|c| *c == last_call).count();
        if count >= cfg.repeat_limit {
            return Some(StuckTrip {
                kind: StuckTripKind::Repeat,
                tool: last_call.0.clone(),
                count,
                summary: format!(
                    "Identical call to tool '{}' with the same arguments was repeated {} times.",
                    last_call.0, count
                ),
            });
        }
    }

    // 3. Strict A-B-A-B alternating pair over the last `alt_window` calls.
    let alt_w = cfg.alt_window.max(4);
    if calls.len() >= alt_w {
        let tail = &calls[calls.len() - alt_w..];
        let a = &tail[0];
        let b = &tail[1];
        if a != b
            && (!is_whitelisted_tool(&a.0, cfg) || !is_whitelisted_tool(&b.0, cfg))
            && tail
                .iter()
                .enumerate()
                .all(|(i, c)| if i % 2 == 0 { c == a } else { c == b })
        {
            return Some(StuckTrip {
                kind: StuckTripKind::Alternating,
                tool: format!("{}<->{}", a.0, b.0),
                count: alt_w,
                summary: format!(
                    "Detected strict alternating tool-call loop ({} <-> {}) for {} consecutive calls.",
                    a.0, b.0, alt_w
                ),
            });
        }
    }

    // 4. Cross-tool multi-turn loop check (`antirez/ds4` `c3800535`): catches repeated
    //    `(thinking + reply + tool_name + normalized_args)` rounds even when volatile shell
    //    metadata (timestamps, PIDs, durations, hex addresses, or JSON key order) changes.
    if cfg.repeat_limit >= 2 {
        let cross_cfg = crate::think_leash::CrossToolLoopConfig {
            max_consecutive_repeats: cfg.repeat_limit,
            max_window_repeats: cfg.repeat_limit,
            window_size: cfg.repeat_limit.saturating_mul(2).max(8),
        };
        if let Some(cross_trip) =
            crate::think_leash::CrossToolLoopDetector::observe_messages(raw_messages, cross_cfg)
            && !is_whitelisted_tool(&cross_trip.tool_name, cfg)
        {
            return Some(StuckTrip {
                kind: StuckTripKind::Repeat,
                tool: cross_trip.tool_name,
                count: cross_trip.consecutive_count.max(cross_trip.window_count),
                summary: cross_trip.reason,
            });
        }
    }

    None
}

// =============================================================================
// Deterministic Greedy Result Dedup Cache (SandRunes SV-10)
// =============================================================================

pub const DEFAULT_RESULT_CACHE_MAX_ENTRIES: usize = 256;
pub const DEFAULT_RESULT_CACHE_MAX_BYTES: usize = 32 * 1024 * 1024;
pub const DEFAULT_RESULT_CACHE_MAX_VALUE_BYTES: usize = 2 * 1024 * 1024;

/// Configuration for the opt-in server-side deterministic greedy result cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultCacheConfig {
    pub enabled: bool,
    pub max_entries: usize,
    pub max_bytes: usize,
    pub max_value_bytes: usize,
}

impl Default for ResultCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_entries: DEFAULT_RESULT_CACHE_MAX_ENTRIES,
            max_bytes: DEFAULT_RESULT_CACHE_MAX_BYTES,
            max_value_bytes: DEFAULT_RESULT_CACHE_MAX_VALUE_BYTES,
        }
    }
}

impl ResultCacheConfig {
    /// Build a [`ResultCacheConfig`] from environment variables (defaults to disabled).
    ///
    /// - `PUPS_RESULT_CACHE=1|true|yes|on` enables the cache.
    /// - `PUPS_RESULT_CACHE_MAX_ENTRIES` overrides `max_entries`.
    /// - `PUPS_RESULT_CACHE_MAX_BYTES` overrides `max_bytes`.
    /// - `PUPS_RESULT_CACHE_MAX_VALUE_BYTES` overrides `max_value_bytes`.
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("PUPS_RESULT_CACHE") {
            let v = raw.trim().to_ascii_lowercase();
            cfg.enabled = matches!(v.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Ok(raw) = std::env::var("PUPS_RESULT_CACHE_MAX_ENTRIES")
            && let Ok(parsed) = raw.trim().parse::<usize>()
        {
            cfg.max_entries = parsed;
        }
        if let Ok(raw) = std::env::var("PUPS_RESULT_CACHE_MAX_BYTES")
            && let Ok(parsed) = raw.trim().parse::<usize>()
        {
            cfg.max_bytes = parsed;
        }
        if let Ok(raw) = std::env::var("PUPS_RESULT_CACHE_MAX_VALUE_BYTES")
            && let Ok(parsed) = raw.trim().parse::<usize>()
        {
            cfg.max_value_bytes = parsed;
        }
        cfg
    }
}

/// Snapshot of result-cache counters exposed on `GET /v1/result-cache/stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultCacheStats {
    pub enabled: bool,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub bytes: usize,
    pub max_entries: usize,
    pub max_bytes: usize,
}

/// Deterministic 256-bit SHA-256 cache key for a canonicalized greedy inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResultCacheKey([u8; 32]);

impl ResultCacheKey {
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 implementation (zero external dependencies).
fn sha256(data: &[u8]) -> [u8; 32] {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut state = H0;
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut digest = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

fn write_canonical_json(out: &mut String, val: &Value) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            if let Ok(escaped) = serde_json::to_string(s) {
                out.push_str(&escaped);
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(escaped_k) = serde_json::to_string(k) {
                    out.push_str(&escaped_k);
                }
                out.push(':');
                if let Some(v) = map.get(k) {
                    write_canonical_json(out, v);
                }
            }
            out.push('}');
        }
    }
}

fn canonical_json_string(val: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(&mut out, val);
    out
}

/// Strict fail-closed eligibility predicate (SandRunes SV-10).
///
/// Only non-streaming, exact-greedy (`temperature == 0.0`) requests without a non-empty
/// `cache_salt` bypass may read or write the result cache when enabled.
pub fn is_result_cache_eligible(
    enabled: bool,
    stream: bool,
    temperature: f32,
    cache_salt: Option<&str>,
) -> bool {
    enabled && !stream && temperature == 0.0 && cache_salt.is_none_or(str::is_empty)
}

/// Compute a deterministic 256-bit SHA-256 key over the canonicalized request fields.
#[allow(clippy::too_many_arguments)]
pub fn compute_result_cache_key(
    endpoint: &str,
    model_id: &str,
    response_model: &str,
    raw_messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    stop: &[String],
    max_tokens: usize,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    response_format: Option<&Value>,
) -> ResultCacheKey {
    let envelope = json!({
        "v": 2,
        "endpoint": endpoint,
        "model_id": model_id,
        "response_model": response_model,
        "raw_messages": raw_messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "stop": stop,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "reasoning_effort": reasoning_effort,
        "response_format": response_format,
    });
    let canonical = canonical_json_string(&envelope);
    ResultCacheKey(sha256(canonical.as_bytes()))
}

struct LruEntry {
    value: Arc<[u8]>,
    prev: Option<ResultCacheKey>,
    next: Option<ResultCacheKey>,
}

struct ResultCacheInner {
    entries: HashMap<ResultCacheKey, LruEntry>,
    head: Option<ResultCacheKey>,
    tail: Option<ResultCacheKey>,
    bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ResultCacheInner {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            head: None,
            tail: None,
            bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn detach(&mut self, key: ResultCacheKey) {
        let Some((prev, next)) = self.entries.get(&key).map(|e| (e.prev, e.next)) else {
            return;
        };
        if let Some(p) = prev {
            if let Some(pe) = self.entries.get_mut(&p) {
                pe.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(ne) = self.entries.get_mut(&n) {
                ne.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.prev = None;
            e.next = None;
        }
    }

    fn attach_front(&mut self, key: ResultCacheKey) {
        let old_head = self.head;
        if let Some(h) = old_head {
            if let Some(he) = self.entries.get_mut(&h) {
                he.prev = Some(key);
            }
        } else {
            self.tail = Some(key);
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.prev = None;
            e.next = old_head;
        }
        self.head = Some(key);
    }

    fn evict_lru(&mut self) -> bool {
        let Some(lru_key) = self.tail else {
            return false;
        };
        self.detach(lru_key);
        if let Some(removed) = self.entries.remove(&lru_key) {
            self.bytes = self.bytes.saturating_sub(removed.value.len());
            self.evictions += 1;
            true
        } else {
            false
        }
    }
}

/// Thread-safe bounded LRU cache for deterministic greedy inference responses.
pub struct ResultCache {
    cfg: ResultCacheConfig,
    inner: std::sync::Mutex<ResultCacheInner>,
}

impl ResultCache {
    pub fn new(cfg: ResultCacheConfig) -> Self {
        Self {
            cfg,
            inner: std::sync::Mutex::new(ResultCacheInner::new()),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    pub fn config(&self) -> &ResultCacheConfig {
        &self.cfg
    }

    /// Look up `key`, promoting it to MRU on hit and updating exact hit/miss counters.
    pub fn get(&self, key: ResultCacheKey) -> Option<Arc<[u8]>> {
        if !self.cfg.enabled {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.entries.contains_key(&key) {
            inner.detach(key);
            inner.attach_front(key);
            inner.hits += 1;
            inner.entries.get(&key).map(|e| Arc::clone(&e.value))
        } else {
            inner.misses += 1;
            None
        }
    }

    /// Insert `value` under `key`, rejecting values exceeding `max_value_bytes` or `max_bytes`,
    /// and evicting LRU entries until both `entries <= max_entries` and `bytes <= max_bytes`.
    pub fn insert(&self, key: ResultCacheKey, value: Vec<u8>) -> bool {
        if !self.cfg.enabled {
            return false;
        }
        let val_len = value.len();
        if self.cfg.max_entries == 0
            || self.cfg.max_bytes == 0
            || self.cfg.max_value_bytes == 0
            || val_len > self.cfg.max_value_bytes
            || val_len > self.cfg.max_bytes
        {
            return false;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.entries.contains_key(&key) {
            inner.detach(key);
            if let Some(old) = inner.entries.remove(&key) {
                inner.bytes = inner.bytes.saturating_sub(old.value.len());
            }
        }
        while inner.entries.len() >= self.cfg.max_entries
            || inner.bytes.saturating_add(val_len) > self.cfg.max_bytes
        {
            if !inner.evict_lru() {
                break;
            }
        }
        let arc_val: Arc<[u8]> = Arc::from(value.into_boxed_slice());
        inner.entries.insert(
            key,
            LruEntry {
                value: arc_val,
                prev: None,
                next: None,
            },
        );
        inner.attach_front(key);
        inner.bytes += val_len;
        true
    }

    /// Clear all cached entries while preserving configuration.
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.clear();
        inner.head = None;
        inner.tail = None;
        inner.bytes = 0;
    }

    /// Snapshot exact cache statistics.
    pub fn stats(&self) -> ResultCacheStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ResultCacheStats {
            enabled: self.cfg.enabled,
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
            entries: inner.entries.len(),
            bytes: inner.bytes,
            max_entries: self.cfg.max_entries,
            max_bytes: self.cfg.max_bytes,
        }
    }
}

// =============================================================================
// BPE-Safe Multi-Turn Reply Token Cache (`incoai/splash` 905f8b49) &
// Claude Code Auxiliary Side-Request Isolation (`youssofal/MTPLX` 6923c073)
// =============================================================================

pub const DEFAULT_GENERATED_TURNS_CACHE_MAX_ENTRIES: usize = 64;

/// Canonicalize assistant reply text before hashing so CRLF vs LF or minor outer
/// whitespace differences still match the exact generated BPE token IDs.
pub fn canonicalize_turn_text(text: &str) -> String {
    text.replace("\r\n", "\n").trim().to_string()
}

/// Detect short non-streaming, tool-less auxiliary side-requests (such as Claude Code's
/// conversation title generator, command-safety classifier, or warmup probes) so backends
/// do not evict or overwrite the active 8K–32K conversation KV slot.
pub fn is_auxiliary_side_request(
    is_stream: bool,
    tools_active: bool,
    messages_len: usize,
) -> bool {
    !is_stream && !tools_active && messages_len <= 2
}

struct TurnLruEntry {
    tokens: Vec<u32>,
    prev: Option<[u8; 32]>,
    next: Option<[u8; 32]>,
}

struct GeneratedTurnsCacheInner {
    entries: HashMap<[u8; 32], TurnLruEntry>,
    head: Option<[u8; 32]>,
    tail: Option<[u8; 32]>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl GeneratedTurnsCacheInner {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn detach(&mut self, key: [u8; 32]) {
        let Some((prev, next)) = self.entries.get(&key).map(|e| (e.prev, e.next)) else {
            return;
        };
        if let Some(p) = prev {
            if let Some(pe) = self.entries.get_mut(&p) {
                pe.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(ne) = self.entries.get_mut(&n) {
                ne.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.prev = None;
            e.next = None;
        }
    }

    fn attach_front(&mut self, key: [u8; 32]) {
        let old_head = self.head;
        if let Some(h) = old_head {
            if let Some(he) = self.entries.get_mut(&h) {
                he.prev = Some(key);
            }
        } else {
            self.tail = Some(key);
        }
        if let Some(e) = self.entries.get_mut(&key) {
            e.prev = None;
            e.next = old_head;
        }
        self.head = Some(key);
    }

    fn evict_lru(&mut self) -> bool {
        let Some(lru_key) = self.tail else {
            return false;
        };
        self.detach(lru_key);
        if self.entries.remove(&lru_key).is_some() {
            self.evictions += 1;
            true
        } else {
            false
        }
    }
}

/// Thread-safe bounded LRU cache mapping SHA-256 of canonicalized assistant reply text
/// to the exact `Vec<u32>` token IDs emitted by the model.
///
/// Prevents BPE re-tokenization boundary drift across multi-turn agent conversations
/// from breaking KV prefix cache hits.
pub struct GeneratedTurnsCache {
    max_entries: usize,
    inner: std::sync::Mutex<GeneratedTurnsCacheInner>,
}

impl Default for GeneratedTurnsCache {
    fn default() -> Self {
        Self::new(DEFAULT_GENERATED_TURNS_CACHE_MAX_ENTRIES)
    }
}

impl GeneratedTurnsCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            inner: std::sync::Mutex::new(GeneratedTurnsCacheInner::new()),
        }
    }

    fn key_for(reply_text: &str) -> Option<[u8; 32]> {
        let canon = canonicalize_turn_text(reply_text);
        if canon.is_empty() {
            return None;
        }
        Some(sha256(canon.as_bytes()))
    }

    /// Record exact generated `token_ids` for `reply_text`, evicting the LRU entry when full.
    pub fn insert(&self, reply_text: &str, token_ids: Vec<u32>) -> bool {
        if self.max_entries == 0 || token_ids.is_empty() {
            return false;
        }
        let Some(key) = Self::key_for(reply_text) else {
            return false;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.entries.contains_key(&key) {
            inner.detach(key);
            inner.entries.remove(&key);
        }
        while inner.entries.len() >= self.max_entries {
            if !inner.evict_lru() {
                break;
            }
        }
        inner.entries.insert(
            key,
            TurnLruEntry {
                tokens: token_ids,
                prev: None,
                next: None,
            },
        );
        inner.attach_front(key);
        true
    }

    /// Look up the exact generated token IDs for `reply_text`, promoting hits to MRU.
    pub fn get(&self, reply_text: &str) -> Option<Vec<u32>> {
        let Some(key) = Self::key_for(reply_text) else {
            return None;
        };
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.entries.contains_key(&key) {
            inner.detach(key);
            inner.attach_front(key);
            inner.hits += 1;
            inner.entries.get(&key).map(|e| e.tokens.clone())
        } else {
            inner.misses += 1;
            None
        }
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.clear();
        inner.head = None;
        inner.tail = None;
    }

    pub fn hits(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).hits
    }

    pub fn misses(&self) -> u64 {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).misses
    }

    pub fn evictions(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evictions
    }
}

// =============================================================================
// Router & Handlers
// =============================================================================

#[derive(Clone)]
struct ServerState {
    backend: Arc<dyn InferenceBackend>,
    started_unix: u64,
    stuck_cfg: StuckDetectorConfig,
    stuck_stats: Arc<StuckStats>,
    result_cache: Arc<ResultCache>,
    global_sam: Arc<GlobalSamCache>,
    think_leash_default: bool,
    telemetry: Option<TelemetryStore>,
    sysmon: Arc<std::sync::Mutex<SysMonitor>>,
    quiet_stderr: bool,
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn next_completion_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-pups-{}-{seq}", unix_timestamp())
}

fn next_tool_call_id() -> String {
    let seq = TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_pups_{seq}")
}

fn next_response_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("resp_pewter_{}_{seq}", unix_timestamp())
}

fn next_response_msg_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("msg_pewter_{}_{seq}", unix_timestamp())
}

/// Default `Retry-After` interval (seconds) returned on `503 Service Unavailable` under
/// Critical macOS memory pressure (inspired by `ashhart/TensorFold`).
pub const PRESSURE_RETRY_AFTER_SECS: u64 = 5;

/// Parse an override string (`PEWTER_DISABLE_PRESSURE_GUARD=1|true|yes|on`) disabling
/// the Critical memory-pressure `503` admission guard.
pub fn is_pressure_guard_disabled_str(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Returns `true` when `PEWTER_DISABLE_PRESSURE_GUARD` is enabled in the process environment.
pub fn is_pressure_guard_disabled() -> bool {
    let val = std::env::var("PEWTER_DISABLE_PRESSURE_GUARD").ok();
    is_pressure_guard_disabled_str(val.as_deref())
}

/// Pure admission decision for macOS GCD memory-pressure level (`0=Normal`, `1=Warn`, `2=Critical`).
pub fn should_reject_for_memory_pressure(pressure_level: u32, guard_disabled: bool) -> bool {
    !guard_disabled && pressure_level >= 2
}

/// Server memory-pressure severity tier for session/checkpoint eviction policy (`Strata` #12554).
///
/// - `Normal`: no proactive session eviction.
/// - `Soft`: evict idle sessions down to at least **1** hot session protected so the active
///   interactive chat retains warm prefix state instead of cold-prefilling on the next turn.
/// - `Warn` / `Critical`: evict down to **0** sessions to maximize free Unified RAM before OOM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionMemoryPressure {
    Normal,
    Soft,
    Warn,
    Critical,
}

impl SessionMemoryPressure {
    /// Minimum number of hot sessions protected from eviction at this pressure tier.
    /// Keeps at least 1 hot session protected under `Soft`; evicts to 0 under `Warn`/`Critical`.
    #[inline]
    pub const fn min_protected_hot_sessions(self) -> usize {
        match self {
            Self::Normal => usize::MAX,
            Self::Soft => 1,
            Self::Warn | Self::Critical => 0,
        }
    }

    /// Number of sessions to evict from `active_sessions` at this pressure tier.
    #[inline]
    pub const fn sessions_to_evict(self, active_sessions: usize) -> usize {
        match self {
            Self::Normal => 0,
            Self::Soft => active_sessions.saturating_sub(1),
            Self::Warn | Self::Critical => active_sessions,
        }
    }

    /// Classify macOS GCD memory-pressure level (`0=Normal`, `1=Warn`, `2=Critical`) and optional
    /// available-RAM soft floor into a [`SessionMemoryPressure`] tier.
    #[inline]
    pub fn from_os_level_and_avail(
        os_pressure_level: u32,
        avail_ram_gb: Option<f64>,
        soft_avail_floor_gb: f64,
    ) -> Self {
        if os_pressure_level >= 2 {
            Self::Critical
        } else if os_pressure_level == 1 {
            Self::Warn
        } else if let Some(avail) = avail_ram_gb
            && avail.is_finite()
            && soft_avail_floor_gb.is_finite()
            && avail < soft_avail_floor_gb
        {
            Self::Soft
        } else {
            Self::Normal
        }
    }
}

/// Trim idle session checkpoints on `backend` according to [`SessionMemoryPressure`]:
/// - `Normal`: no-op `(0, 0)`.
/// - `Soft`: evict down to 1 protected hot/live-frontier session (`trim_idle_checkpoints(false)`).
/// - `Warn` / `Critical`: evict down to 0 (`trim_idle_checkpoints(true)`).
///
/// Whenever one or more idle checkpoints are evicted, activates the process-wide post-release
/// refill pause window (`PEWTER_REFILL_PAUSE_SECS`, default `5` s; pure-MIT `gufo-org/gufo`
/// PR #2756 & #2757) so background warmups do not immediately re-thrash freed memory.
pub fn trim_sessions_for_pressure_tier(
    backend: &dyn InferenceBackend,
    tier: SessionMemoryPressure,
) -> (usize, usize) {
    let (evicted, freed) = match tier {
        SessionMemoryPressure::Normal => (0, 0),
        SessionMemoryPressure::Soft => backend.trim_idle_checkpoints(false),
        SessionMemoryPressure::Warn | SessionMemoryPressure::Critical => {
            backend.trim_idle_checkpoints(true)
        }
    };
    if evicted > 0 {
        global_refill_pause_gate().trigger();
    }
    (evicted, freed)
}

// =============================================================================
// Post-Release Refill Pause Gate (`gufo-org/gufo` PR #2756 & #2757) &
// Mid-Speculative-Block Stop Sequence Preservation (`antirez/ds4` `6cb09362`)
// =============================================================================

fn monotonic_epoch_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Lock-free post-release background refill cooldown gate (`PEWTER_REFILL_PAUSE_SECS`,
/// default `5` s) preventing immediate memory re-thrash after pressure-driven idle-tail trims.
pub struct RefillPauseGate {
    pause_ms: u64,
    paused_until_ms: AtomicU64,
    pause_triggers: AtomicU64,
    refill_skips: AtomicU64,
}

impl RefillPauseGate {
    pub fn new(pause_secs: u64) -> Self {
        Self {
            pause_ms: pause_secs.saturating_mul(1000),
            paused_until_ms: AtomicU64::new(0),
            pause_triggers: AtomicU64::new(0),
            refill_skips: AtomicU64::new(0),
        }
    }

    pub fn from_env() -> Self {
        Self::new(crate::checkpoint::refill_pause_secs_from_env())
    }

    #[inline]
    pub fn pause_ms(&self) -> u64 {
        self.pause_ms
    }

    /// Activate or extend the post-release refill pause window starting now.
    pub fn trigger(&self) {
        self.trigger_at_ms(monotonic_epoch_ms());
    }

    /// Deterministic clock-injected variant of [`Self::trigger`].
    pub fn trigger_at_ms(&self, now_ms: u64) {
        if self.pause_ms == 0 {
            return;
        }
        let target = now_ms.saturating_add(self.pause_ms);
        self.paused_until_ms.fetch_max(target, Ordering::AcqRel);
        self.pause_triggers.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns `true` if background refills are currently paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.is_paused_at_ms(monotonic_epoch_ms())
    }

    /// Deterministic clock-injected variant of [`Self::is_paused`].
    #[inline]
    pub fn is_paused_at_ms(&self, now_ms: u64) -> bool {
        let until = self.paused_until_ms.load(Ordering::Acquire);
        until > 0 && now_ms < until
    }

    /// Returns remaining pause milliseconds at `now_ms` (`0` when unpaused).
    #[inline]
    pub fn remaining_ms_at(&self, now_ms: u64) -> u64 {
        let until = self.paused_until_ms.load(Ordering::Acquire);
        until.saturating_sub(now_ms)
    }

    /// Returns `true` if a background refill may proceed; otherwise increments `refill_skips`
    /// and returns `false`.
    #[inline]
    pub fn allow_refill(&self) -> bool {
        self.allow_refill_at_ms(monotonic_epoch_ms())
    }

    /// Deterministic clock-injected variant of [`Self::allow_refill`].
    #[inline]
    pub fn allow_refill_at_ms(&self, now_ms: u64) -> bool {
        if self.is_paused_at_ms(now_ms) {
            self.refill_skips.fetch_add(1, Ordering::Relaxed);
            false
        } else {
            true
        }
    }

    #[inline]
    pub fn pause_triggers(&self) -> u64 {
        self.pause_triggers.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn refill_skips(&self) -> u64 {
        self.refill_skips.load(Ordering::Relaxed)
    }

    pub fn clear(&self) {
        self.paused_until_ms.store(0, Ordering::Release);
    }
}

/// Process-wide post-release refill pause gate shared across server pressure trims.
pub fn global_refill_pause_gate() -> &'static RefillPauseGate {
    static GATE: std::sync::OnceLock<RefillPauseGate> = std::sync::OnceLock::new();
    GATE.get_or_init(RefillPauseGate::from_env)
}

/// Result of detecting a stop sequence or `</tool_call>` terminator inside a speculative verify block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeStopMatch {
    /// Number of verified tokens inside the block valid to commit into the Session Bank.
    /// Includes the closing token for `</tool_call>`; stops strictly before the token where a
    /// user-provided stop sequence began (or at `stop_token_index` if multi-token).
    pub valid_tokens: usize,
    /// Zero-based index inside the speculative block where the stop sequence completed.
    pub stop_token_index: usize,
    /// Trailing speculative tokens beyond `valid_tokens` that must be rolled back.
    pub rollback_tokens: usize,
    /// Exact stop sequence or `"</tool_call>"` tag that matched.
    pub matched_stop: String,
    /// `true` iff the stop matched the Qwen4 `</tool_call>` boundary.
    pub is_tool_close: bool,
}

/// Scan decoded token pieces of a verified speculative block to find the earliest user `stop`
/// sequence or `</tool_call>` boundary (`antirez/ds4` `6cb09362`), returning exact commit and
/// rollback token counts so the valid prefix up to the stop boundary is preserved cleanly in
/// the Session Bank without invalidating cached state.
pub fn find_stop_in_speculative_block(
    emitted_before: &str,
    block_pieces: &[&str],
    stop_sequences: &[String],
    stop_on_tool_close: bool,
) -> Option<SpeculativeStopMatch> {
    if block_pieces.is_empty() || (!stop_on_tool_close && stop_sequences.is_empty()) {
        return None;
    }

    let max_stop_bytes = stop_sequences
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(0)
        .max(if stop_on_tool_close {
            TOOL_CALL_CLOSE.len()
        } else {
            0
        });
    if max_stop_bytes == 0 {
        return None;
    }

    // Keep only a bounded suffix of `emitted_before` so multi-token stops spanning the
    // previous boundary are caught in O(block_len) time.
    let tail_keep = max_stop_bytes.saturating_sub(1);
    let prefix_start = if emitted_before.len() > tail_keep {
        let mut idx = emitted_before.len() - tail_keep;
        while idx < emitted_before.len() && !emitted_before.is_char_boundary(idx) {
            idx += 1;
        }
        idx
    } else {
        0
    };
    let mut window = String::from(&emitted_before[prefix_start..]);
    let base_bytes = window.len();
    // Track exclusive end byte offset in `window` for each token piece in `block_pieces`.
    let mut piece_ends = Vec::with_capacity(block_pieces.len());

    for (i, &piece) in block_pieces.iter().enumerate() {
        window.push_str(piece);
        piece_ends.push(window.len());

        let mut best: Option<(usize, String, bool)> = None;
        if stop_on_tool_close
            && let Some(pos) = window.find(TOOL_CALL_CLOSE)
            && pos + TOOL_CALL_CLOSE.len() > base_bytes
        {
            best = Some((pos, TOOL_CALL_CLOSE.to_string(), true));
        }
        for seq in stop_sequences {
            if seq.is_empty() {
                continue;
            }
            if let Some(pos) = window.find(seq.as_str())
                && pos + seq.len() > base_bytes
            {
                let replace = match &best {
                    None => true,
                    Some((prev_pos, _, _)) => pos < *prev_pos,
                };
                if replace {
                    best = Some((pos, seq.clone(), false));
                }
            }
        }

        if let Some((match_pos, matched_stop, is_tool_close)) = best {
            let valid_tokens = if is_tool_close {
                // Keep the complete `</tool_call>` token inside the committed prefix.
                i + 1
            } else {
                // Commit all full verified tokens strictly preceding where the stop sequence began
                // (first token whose end offset exceeds `match_pos` overlaps the stop sequence).
                piece_ends
                    .iter()
                    .position(|&pe| pe > match_pos)
                    .unwrap_or(i)
            };
            return Some(SpeculativeStopMatch {
                valid_tokens,
                stop_token_index: i,
                rollback_tokens: block_pieces.len().saturating_sub(valid_tokens),
                matched_stop,
                is_tool_close,
            });
        }
    }

    None
}

/// Returns `true` when `req` represents a real multi-turn conversation (non-auxiliary chat
/// request, not a raw completion/probe) whose completed post-generation state should be
/// tagged as a protected recent turn in [`crate::checkpoint::PrefixCheckpointBank`].
pub fn is_completed_multi_turn_request(req: &GenRequest) -> bool {
    !req.is_aux_request
        && req.raw_prompt.is_none()
        && (req.messages.len() >= 2
            || req.messages.iter().any(|(role, _)| role == "assistant"))
}

/// Decide whether the server/backend should take an optional Session Bank prefix checkpoint
/// copy for a request under the current macOS memory-pressure level (`0=Normal`, `1=Warn`, `2=Critical`).
///
/// Skips auxiliary side-requests and skips optional saves under `Warn` or `Critical` pressure
/// when `PEWTER_PREFIX_PRESSURE_GUARD` (`guard_enabled`) is active.
pub fn should_save_prefix_checkpoint(
    is_aux_request: bool,
    pressure_level: u32,
    guard_enabled: bool,
) -> bool {
    !is_aux_request
        && !crate::checkpoint::should_skip_prefix_save_for_pressure(pressure_level, guard_enabled)
}

/// Classify a request for Session Bank checkpointing: returns `(allow_save_at_current_pressure, mark_as_completed_turn)`.
pub fn classify_checkpoint_turn_eligibility(
    req: &GenRequest,
    pressure_level: u32,
    pressure_guard_enabled: bool,
) -> (bool, bool) {
    let allow_save =
        should_save_prefix_checkpoint(req.is_aux_request, pressure_level, pressure_guard_enabled);
    let completed_turn = is_completed_multi_turn_request(req);
    (allow_save, completed_turn)
}

/// Returns `true` when `err` originated from an in-flight chunk-boundary memory-pressure abort.
pub fn is_memory_pressure_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("memory_pressure_critical")
        || msg.contains("critical macos memory pressure")
}

/// Build an HTTP `503 Service Unavailable` response with `Retry-After: 5` and a clean JSON
/// error body when macOS reports `Critical` memory pressure.
pub fn memory_pressure_503_response(
    anthropic_format: bool,
    evicted_checkpoints: usize,
    freed_bytes: usize,
) -> Response {
    let detail = if evicted_checkpoints > 0 {
        format!(
            "Server is temporarily overloaded due to Critical macOS memory pressure (trimmed {evicted_checkpoints} idle checkpoint(s), freed {:.1} MiB). Retry after {PRESSURE_RETRY_AFTER_SECS}s.",
            freed_bytes as f64 / (1024.0 * 1024.0)
        )
    } else {
        format!(
            "Server is temporarily overloaded due to Critical macOS memory pressure to avoid OOM termination. Retry after {PRESSURE_RETRY_AFTER_SECS}s."
        )
    };
    let body = if anthropic_format {
        json!({
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "code": "memory_pressure_critical",
                "message": detail,
            }
        })
    } else {
        json!({
            "error": {
                "message": detail,
                "type": "server_error",
                "code": "memory_pressure_critical",
            }
        })
    };
    let mut resp = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    resp.headers_mut().insert(
        axum::http::header::RETRY_AFTER,
        axum::http::HeaderValue::from_static("5"),
    );
    resp
}

fn check_memory_pressure_admission_with_level(
    state: &ServerState,
    pressure_level: u32,
    guard_disabled: bool,
    anthropic_format: bool,
) -> Option<Response> {
    if !should_reject_for_memory_pressure(pressure_level, guard_disabled) {
        return None;
    }
    let (evicted, freed) =
        trim_sessions_for_pressure_tier(state.backend.as_ref(), SessionMemoryPressure::Critical);
    let _ = crate::sysmon::release_free_host_memory();
    if let Some(ref store) = state.telemetry {
        store.log_event(
            "MEM",
            format!(
                "Critical macOS memory pressure — 503 Retry-After: {PRESSURE_RETRY_AFTER_SECS} (trimmed {evicted} checkpoint(s), {:.1} MiB)",
                freed as f64 / (1024.0 * 1024.0)
            ),
            "warn",
        );
    }
    if !state.quiet_stderr {
        eprintln!(
            "[pewter] Critical macOS memory pressure — returning 503 Retry-After: {PRESSURE_RETRY_AFTER_SECS} (trimmed {evicted} idle checkpoint(s))"
        );
    }
    Some(memory_pressure_503_response(
        anthropic_format,
        evicted,
        freed,
    ))
}

fn check_memory_pressure_admission(
    state: &ServerState,
    anthropic_format: bool,
) -> Option<Response> {
    let level = crate::sysmon::macos_memory_pressure_level();
    let disabled = is_pressure_guard_disabled();
    check_memory_pressure_admission_with_level(state, level, disabled, anthropic_format)
}

/// Returns `true` when `err` indicates the prompt or sequence exceeded the engine's
/// active context window (`max_seq`), allowing HTTP handlers to return structured
/// `400 Bad Request` (`code: "context_length_exceeded"`) so agent harnesses auto-compact.
pub fn is_context_overflow_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("exceeds active context window")
        || msg.contains("context_length")
        || msg.contains("exceeds max_seq")
        || (msg.contains("exceeds") && msg.contains("max_seq"))
}

fn error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    error_response_with_code(status, err_type, None, message)
}

fn error_response_with_code(
    status: StatusCode,
    err_type: &str,
    code: Option<&str>,
    message: impl Into<String>,
) -> Response {
    let mut err_obj = serde_json::Map::new();
    err_obj.insert("message".to_string(), Value::String(message.into()));
    err_obj.insert("type".to_string(), Value::String(err_type.to_string()));
    if let Some(c) = code {
        err_obj.insert("code".to_string(), Value::String(c.to_string()));
    }
    (status, Json(json!({ "error": Value::Object(err_obj) }))).into_response()
}

fn proxy_safe_sse_response<S>(sse_stream: S) -> Response
where
    S: futures::Stream<Item = std::result::Result<Event, Infallible>> + Send + 'static,
{
    let mut resp = Sse::new(sse_stream)
        .keep_alive(
            KeepAlive::new()
                .interval(std::time::Duration::from_secs(5))
                .text("keep-alive"),
        )
        .into_response();
    let headers = resp.headers_mut();
    headers.insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-cache, no-transform"),
    );
    headers.insert(
        axum::http::header::HeaderName::from_static("x-accel-buffering"),
        axum::http::HeaderValue::from_static("no"),
    );
    resp
}

enum FirstChunkPeek {
    Pending,
    Chunk(GenChunk),
    Closed,
    Err(anyhow::Error),
}

/// Briefly wait up to 100 ms for an immediate backend validation error (e.g. context
/// overflow) before committing to a `200 OK` SSE/NDJSON stream, while keeping long
/// prefills streaming with 5 s keepalive heartbeats.
async fn peek_first_chunk(rx: &mut mpsc::UnboundedReceiver<Result<GenChunk>>) -> FirstChunkPeek {
    match tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv()).await {
        Ok(Some(Ok(chunk))) => FirstChunkPeek::Chunk(chunk),
        Ok(Some(Err(err))) => FirstChunkPeek::Err(err),
        Ok(None) => FirstChunkPeek::Closed,
        Err(_) => FirstChunkPeek::Pending,
    }
}

/// Build the OpenAI-compatible `axum::Router` with default stuck-loop protection.
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    build_router_with_config(backend, StuckDetectorConfig::default())
}

/// Build the OpenAI-compatible `axum::Router` with explicit [`StuckDetectorConfig`].
pub fn build_router_with_config(
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
) -> Router {
    build_router_with_telemetry(backend, stuck_cfg, None, false)
}

/// Build the OpenAI-compatible `axum::Router` with stuck-loop protection and live `/v1/metrics` telemetry.
///
/// Respects `PUPS_RESULT_CACHE=1` (opt-in, default OFF) via [`ResultCacheConfig::from_env`].
pub fn build_router_with_telemetry(
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
) -> Router {
    build_router_with_options(
        backend,
        stuck_cfg,
        telemetry,
        quiet_stderr,
        ResultCacheConfig::from_env(),
        crate::think_leash::ThinkLeashConfig::from_env().enabled,
    )
}

/// Build the OpenAI-compatible `axum::Router` with explicit [`ResultCacheConfig`] and think-leash default.
///
/// Respects `PEWTER_GLOBAL_SAM=1` (opt-in, default OFF) via [`GlobalSamConfig::from_env`].
pub fn build_router_with_options(
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
    result_cache_cfg: ResultCacheConfig,
    think_leash_default: bool,
) -> Router {
    let cfg = ServerConfig {
        stuck_cfg,
        result_cache_cfg,
        global_sam_cfg: GlobalSamConfig::from_env(),
        think_leash_default,
        quiet_stderr,
        session_dir: None,
    };
    build_router_with_server_config(backend, cfg, telemetry)
}

/// Build the OpenAI-compatible `axum::Router` from a consolidated [`ServerConfig`],
/// attaching the shared [`GlobalSamCache`] to `backend` when configured.
pub fn build_router_with_server_config(
    backend: Arc<dyn InferenceBackend>,
    cfg: ServerConfig,
    telemetry: Option<TelemetryStore>,
) -> Router {
    let global_sam = Arc::new(GlobalSamCache::new(cfg.global_sam_cfg));
    backend.attach_global_sam(Arc::clone(&global_sam));
    if global_sam.is_enabled() && !cfg.quiet_stderr {
        eprintln!(
            "[pewter] Cross-request Global SAM enabled (PEWTER_GLOBAL_SAM=1, capacity={} tokens)",
            global_sam.capacity()
        );
    }
    let state = ServerState {
        backend,
        started_unix: unix_timestamp(),
        stuck_cfg: cfg.stuck_cfg,
        stuck_stats: Arc::new(StuckStats::default()),
        result_cache: Arc::new(ResultCache::new(cfg.result_cache_cfg)),
        global_sam,
        think_leash_default: cfg.think_leash_default,
        telemetry,
        sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
        quiet_stderr: cfg.quiet_stderr,
    };
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/metrics", get(handle_metrics))
        .route("/v1/result-cache/stats", get(handle_result_cache_stats))
        .route("/v1/global-sam/stats", get(handle_global_sam_stats))
        .route("/v1/global-sam/reset", post(handle_global_sam_reset))
        .route("/v1/cache/reset", post(handle_cache_reset))
        .route("/v1/sessions/fork", post(handle_session_fork))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/v1/responses", post(handle_responses))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/messages/count_tokens", post(handle_anthropic_count_tokens))
        .route("/api/version", get(handle_ollama_version))
        .route("/api/tags", get(handle_ollama_tags))
        .route("/api/chat", post(handle_ollama_chat))
        .route("/api/generate", post(handle_ollama_generate))
        .with_state(state)
}

/// Bind `addr` (e.g. `"127.0.0.1:8080"` or `"0.0.0.0:8000"`) and serve the OpenAI-compatible API.
pub async fn serve_openai(addr: &str, backend: Arc<dyn InferenceBackend>) -> Result<()> {
    serve_openai_with_config(addr, backend, StuckDetectorConfig::default()).await
}

/// Bind `addr` and serve the OpenAI-compatible API with explicit [`StuckDetectorConfig`].
pub async fn serve_openai_with_config(
    addr: &str,
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
) -> Result<()> {
    serve_openai_with_telemetry(addr, backend, stuck_cfg, None, false, None).await
}

/// Bind `addr` and serve the OpenAI-compatible API with optional live telemetry store and graceful shutdown.
///
/// Respects `PUPS_RESULT_CACHE=1` (opt-in, default OFF) via [`ResultCacheConfig::from_env`].
pub async fn serve_openai_with_telemetry(
    addr: &str,
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> Result<()> {
    serve_openai_with_options(
        addr,
        backend,
        stuck_cfg,
        telemetry,
        quiet_stderr,
        shutdown,
        ResultCacheConfig::from_env(),
        crate::think_leash::ThinkLeashConfig::from_env().enabled,
    )
    .await
}

/// Bind `addr` and serve the OpenAI / Anthropic / Ollama-compatible HTTP API with explicit [`ResultCacheConfig`].
#[allow(clippy::too_many_arguments)]
pub async fn serve_openai_with_options(
    addr: &str,
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    result_cache_cfg: ResultCacheConfig,
    think_leash_default: bool,
) -> Result<()> {
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("Failed to bind OpenAI HTTP server on '{addr}'"))?;
    serve_on_listener(
        listener,
        backend,
        stuck_cfg,
        telemetry,
        quiet_stderr,
        shutdown,
        result_cache_cfg,
        think_leash_default,
    )
    .await
}

/// Bind `addr` and serve the HTTP API using a consolidated [`ServerConfig`] (including optional
/// crash-safe persistent `--session-dir` startup resume and graceful-shutdown checkpoint flush).
pub async fn serve_openai_with_server_config(
    addr: &str,
    backend: Arc<dyn InferenceBackend>,
    cfg: ServerConfig,
    telemetry: Option<TelemetryStore>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> Result<()> {
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("Failed to bind OpenAI HTTP server on '{addr}'"))?;
    serve_on_listener_with_server_config(listener, backend, cfg, telemetry, shutdown).await
}

/// Serve the HTTP API on an already-bound [`TcpListener`] (useful for `pewter launch` zero-race startup).
#[allow(clippy::too_many_arguments)]
pub async fn serve_on_listener(
    listener: TcpListener,
    backend: Arc<dyn InferenceBackend>,
    stuck_cfg: StuckDetectorConfig,
    telemetry: Option<TelemetryStore>,
    quiet_stderr: bool,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    result_cache_cfg: ResultCacheConfig,
    think_leash_default: bool,
) -> Result<()> {
    let cfg = ServerConfig {
        stuck_cfg,
        result_cache_cfg,
        global_sam_cfg: GlobalSamConfig::from_env(),
        think_leash_default,
        quiet_stderr,
        session_dir: None,
    };
    serve_on_listener_with_server_config(listener, backend, cfg, telemetry, shutdown).await
}

/// Serve the HTTP API on an already-bound [`TcpListener`] with consolidated [`ServerConfig`],
/// attaching [`ServerConfig::session_dir`] on startup and persisting RAM checkpoints on shutdown.
pub async fn serve_on_listener_with_server_config(
    listener: TcpListener,
    backend: Arc<dyn InferenceBackend>,
    cfg: ServerConfig,
    telemetry: Option<TelemetryStore>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> Result<()> {
    if let Some(ref dir) = cfg.session_dir
        && let Some(report) = backend.attach_session_dir(dir.clone())?
    {
        log_session_restore_report(dir, &report, telemetry.as_ref(), cfg.quiet_stderr);
    }

    let shutdown_backend = Arc::clone(&backend);
    let shutdown_telemetry = telemetry.clone();
    let has_session_dir = cfg.session_dir.is_some();
    let quiet_stderr = cfg.quiet_stderr;

    let app = build_router_with_server_config(backend, cfg, telemetry);

    let serve_res = if let Some(rx) = shutdown {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await
            .context("OpenAI HTTP server exited with error")
    } else {
        axum::serve(listener, app)
            .await
            .context("OpenAI HTTP server exited with error")
    };

    if has_session_dir {
        match shutdown_backend.persist_sessions() {
            Ok(n) if n > 0 => {
                let msg = format!("Persisted {n} RAM session checkpoint(s) to NVMe on shutdown");
                if let Some(ref store) = shutdown_telemetry {
                    store.log_event("SESS", msg.clone(), "ok");
                }
                if !quiet_stderr {
                    eprintln!("[pewter] {msg}");
                }
            }
            Ok(_) => {}
            Err(err) => {
                let msg = format!("Failed to persist session checkpoints on shutdown: {err:#}");
                if let Some(ref store) = shutdown_telemetry {
                    store.log_event("SESS", msg.clone(), "warn");
                }
                if !quiet_stderr {
                    eprintln!("[pewter] {msg}");
                }
            }
        }
    }

    serve_res
}

fn json_bytes_response(bytes: Vec<u8>) -> Response {
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes,
    )
        .into_response()
}

async fn handle_result_cache_stats(State(state): State<ServerState>) -> Json<ResultCacheStats> {
    Json(state.result_cache.stats())
}

async fn handle_global_sam_stats(State(state): State<ServerState>) -> Json<GlobalSamStats> {
    Json(state.global_sam.stats())
}

async fn handle_global_sam_reset(State(state): State<ServerState>) -> Json<Value> {
    state.global_sam.reset();
    Json(json!({
        "status": "ok",
        "global_sam": state.global_sam.stats(),
    }))
}

#[derive(Debug, Deserialize)]
struct SessionForkRequest {
    #[serde(alias = "source_session_id", alias = "source")]
    src_id: String,
    #[serde(alias = "target_session_id", alias = "target")]
    dst_id: String,
}

async fn handle_session_fork(
    State(state): State<ServerState>,
    Json(req): Json<SessionForkRequest>,
) -> Response {
    if req.src_id.trim().is_empty() || req.dst_id.trim().is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "src_id and dst_id must be non-empty",
        );
    }
    let backend = Arc::clone(&state.backend);
    let src_id = req.src_id;
    let dst_id = req.dst_id;
    match tokio::task::spawn_blocking(move || backend.fork_session(&src_id, &dst_id)).await {
        Ok(Ok(res)) => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "src_id": res.src_id,
                "dst_id": res.dst_id,
                "cow_cloned": res.cow_cloned,
                "file_bytes": res.file_bytes,
                "token_count": res.token_count,
            })),
        )
            .into_response(),
        Ok(Err(err)) => {
            let msg = format!("{err:#}");
            let status = if let Some(io_err) = err.downcast_ref::<std::io::Error>() {
                match io_err.kind() {
                    std::io::ErrorKind::NotFound => StatusCode::NOT_FOUND,
                    std::io::ErrorKind::InvalidInput => StatusCode::BAD_REQUEST,
                    _ => StatusCode::INTERNAL_SERVER_ERROR,
                }
            } else if msg.contains("not found") {
                StatusCode::NOT_FOUND
            } else if msg.contains("encrypt-cache") || msg.contains("invalid session id") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            let err_type = if status == StatusCode::INTERNAL_SERVER_ERROR {
                "server_error"
            } else {
                "invalid_request_error"
            };
            error_response(status, err_type, msg)
        }
        Err(join_err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            format!("session fork task failed: {join_err}"),
        ),
    }
}

async fn handle_cache_reset(State(state): State<ServerState>) -> Json<Value> {
    state.result_cache.clear();
    state.global_sam.reset();
    Json(json!({
        "status": "ok",
        "result_cache": state.result_cache.stats(),
        "global_sam": state.global_sam.stats(),
    }))
}

async fn handle_metrics(State(state): State<ServerState>) -> Response {
    let Some(ref store) = state.telemetry else {
        return error_response(
            StatusCode::NOT_FOUND,
            "not_found",
            "telemetry store is not enabled",
        );
    };
    if let Ok(mut mon) = state.sysmon.lock() {
        let hw = mon.sample();
        store.update_hw(hw, None);
    }
    store.update_stuck(
        state.stuck_cfg.mode.as_str(),
        state.stuck_stats.total_trips.load(Ordering::Relaxed),
        state.stuck_stats.repeat_trips.load(Ordering::Relaxed),
        state.stuck_stats.alt_trips.load(Ordering::Relaxed),
        state.stuck_stats.error_trips.load(Ordering::Relaxed),
    );
    Json(store.snapshot()).into_response()
}

async fn handle_health(State(state): State<ServerState>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "stuck_detector": {
            "mode": state.stuck_cfg.mode.as_str(),
            "trips": state.stuck_stats.total_trips.load(Ordering::Relaxed),
            "repeat_trips": state.stuck_stats.repeat_trips.load(Ordering::Relaxed),
            "alt_trips": state.stuck_stats.alt_trips.load(Ordering::Relaxed),
            "error_trips": state.stuck_stats.error_trips.load(Ordering::Relaxed),
        }
    }))
}

async fn handle_models(State(state): State<ServerState>) -> Json<Value> {
    let meta = backend_runtime_metadata(state.backend.as_ref());
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": meta.model_id,
                "object": "model",
                "created": state.started_unix,
                "owned_by": "pewter",
                "prefill_precision": meta.prefill_precision,
                "pewter": {
                    "prefill_precision": meta.prefill_precision,
                    "shallow_prefix_tokens": meta.shallow_prefix_tokens,
                }
            }
        ]
    }))
}

async fn handle_chat_completions(
    State(state): State<ServerState>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, false) {
        return resp;
    }
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());

    let reasoning_effort = normalize_reasoning_effort(
        req.reasoning_effort.as_deref().or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.reasoning_effort.as_deref())
        }),
    );

    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
        .unwrap_or_else(|| {
            reasoning_effort
                .as_deref()
                .is_some_and(|e| e != "none")
        });

    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .max(1);

    let mut tools_active = req
        .tools
        .as_ref()
        .is_some_and(|t| !t.is_empty())
        && !is_tool_choice_none(req.tool_choice.as_ref());

    let mut effective_tools = if tools_active {
        req.tools.clone()
    } else {
        None
    };

    let stop = parse_stop_sequences(req.stop.as_ref());

    let mut raw_messages: Vec<Value> = req
        .messages
        .iter()
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();
    let _ = populate_tool_call_names(&mut raw_messages);

    let mut messages: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| {
            let text = m.content.as_text();
            (m.role, text)
        })
        .collect();

    if tools_active && let Some(trip) = detect_stuck_loop(&raw_messages, &state.stuck_cfg) {
        state.stuck_stats.record(trip.kind);
        if let Some(ref store) = state.telemetry {
            store.update_stuck(
                state.stuck_cfg.mode.as_str(),
                state.stuck_stats.total_trips.load(Ordering::Relaxed),
                state.stuck_stats.repeat_trips.load(Ordering::Relaxed),
                state.stuck_stats.alt_trips.load(Ordering::Relaxed),
                state.stuck_stats.error_trips.load(Ordering::Relaxed),
            );
            store.log_event(
                "STUCK",
                format!("[{}] {} ({}): {}", state.stuck_cfg.mode.as_str(), trip.kind.as_str(), trip.tool, trip.summary),
                "warn",
            );
        }
        if !state.quiet_stderr {
            eprintln!(
                "{}",
                json!({
                    "event": "stuck_detector_trip",
                    "mode": state.stuck_cfg.mode.as_str(),
                    "kind": trip.kind.as_str(),
                    "tool": trip.tool,
                    "count": trip.count,
                    "summary": trip.summary,
                })
            );
        }
        if state.stuck_cfg.mode == StuckDetectorMode::Enforce {
            tools_active = false;
            effective_tools = None;
            let note = format!(
                "[System notice: {} Tools are temporarily disabled for this turn. Do NOT repeat the same tool call; concisely diagnose the root cause and provide your final answer or concrete next step.]",
                trip.summary
            );
            raw_messages.push(json!({ "role": "user", "content": note }));
            messages.push(("user".to_string(), note));
        }
    }

    if let Some(k) = req.top_logprobs
        && k > 20
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "top_logprobs must be between 0 and 20",
        );
    }
    let want_logprobs = req.logprobs.unwrap_or(false) || req.top_logprobs.is_some();
    let top_logprobs_k = if want_logprobs {
        req.top_logprobs.unwrap_or(0).min(20)
    } else {
        0
    };

    let temperature = match validate_temperature(req.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let penalties = parse_sampling_penalties(
        req.frequency_penalty,
        req.presence_penalty,
        req.repetition_penalty,
        req.logit_bias.as_ref(),
    );
    let is_stream = req.stream.unwrap_or(false);
    let raw_response_format = req.response_format;
    let cache_salt = req.cache_salt;
    let is_aux_request = is_auxiliary_side_request(is_stream, tools_active, messages.len());

    let gen_req = GenRequest {
        messages,
        raw_messages,
        raw_prompt: None,
        tools: effective_tools.clone(),
        tool_choice: req.tool_choice,
        stop,
        max_tokens,
        temperature,
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        penalties: penalties.clone(),
        enable_thinking,
        reasoning_effort,
        think_leash: req.think_leash.unwrap_or(state.think_leash_default),
        thinking_answer_room: req.thinking_answer_room,
        logprobs: want_logprobs,
        top_logprobs: top_logprobs_k,
        is_aux_request,
        use_dflash: req.use_dflash.unwrap_or(true),
        response_format: ResponseFormatSpec::from_openai_value(raw_response_format.as_ref()),
        raw_response_format: raw_response_format.clone(),
    };

    let cache_key = if !want_logprobs
        && !penalties.is_active()
        && is_result_cache_eligible(
            state.result_cache.is_enabled(),
            is_stream,
            temperature,
            cache_salt.as_deref(),
        )
    {
        Some(compute_result_cache_key(
            "openai_chat",
            state.backend.model_id(),
            &model_name,
            &gen_req.raw_messages,
            gen_req.tools.as_deref(),
            gen_req.tool_choice.as_ref(),
            &gen_req.stop,
            gen_req.max_tokens,
            gen_req.enable_thinking,
            gen_req.reasoning_effort.as_deref(),
            raw_response_format.as_ref(),
        ))
    } else {
        None
    };

    if let Some(key) = cache_key
        && let Some(cached_bytes) = state.result_cache.get(key)
    {
        return json_bytes_response(cached_bytes.to_vec());
    }

    let req_id = next_completion_id();
    let created = unix_timestamp();
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();

    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if is_stream {
        let first_peek = peek_first_chunk(&mut rx).await;
        if let FirstChunkPeek::Err(err) = first_peek {
            if is_memory_pressure_error(&err) {
                return memory_pressure_503_response(false, 0, 0);
            }
            if is_context_overflow_error(&err) {
                return error_response_with_code(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("context_length_exceeded"),
                    format!("{err:#}"),
                );
            }
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{err:#}"),
            );
        }

        let mut init = SseState::new(
            rx,
            req_id,
            created,
            model_name,
            include_usage,
            tools_active,
            effective_tools,
            enable_thinking,
            t0,
        );
        match first_peek {
            FirstChunkPeek::Chunk(chunk) => init.push_chunk(chunk),
            FirstChunkPeek::Closed => {
                if !init.finished && init.tools_active {
                    init.finish_tool_stream(None, 0, 0, 0.0);
                }
                init.done = true;
                init.pending_events.push_back(Event::default().data("[DONE]"));
            }
            FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
        }

        let sse_stream = stream::unfold(init, |mut st| async move {
            loop {
                if let Some(ev) = st.pending_events.pop_front() {
                    return Some((Ok::<Event, Infallible>(ev), st));
                }
                if st.done {
                    return None;
                }
                match st.rx.recv().await {
                    Some(Ok(chunk)) => {
                        st.push_chunk(chunk);
                    }
                    Some(Err(err)) => {
                        st.done = true;
                        let data = if is_context_overflow_error(&err) {
                            json!({
                                "error": {
                                    "message": format!("{err:#}"),
                                    "type": "invalid_request_error",
                                    "code": "context_length_exceeded",
                                }
                            })
                            .to_string()
                        } else {
                            json!({
                                "error": {
                                    "message": format!("{err:#}"),
                                    "type": "server_error",
                                }
                            })
                            .to_string()
                        };
                        return Some((Ok::<Event, Infallible>(Event::default().data(data)), st));
                    }
                    None => {
                        if !st.finished && st.tools_active {
                            st.finish_tool_stream(None, 0, 0, 0.0);
                        }
                        st.done = true;
                        st.pending_events.push_back(Event::default().data("[DONE]"));
                    }
                }
            }
        });

        proxy_safe_sse_response(sse_stream)
    } else {
        let mut full_text = String::new();
        let mut collected_logprobs: Vec<TokenLogprob> = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut tok_per_sec = 0.0f64;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if let Some(lps) = chunk.token_logprobs {
                        collected_logprobs.extend(lps);
                    }
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                    if chunk.tok_per_sec > 0.0 {
                        tok_per_sec = chunk.tok_per_sec;
                    }
                }
                Err(err) => {
                    if is_memory_pressure_error(&err) {
                        return memory_pressure_503_response(false, 0, 0);
                    }
                    if is_context_overflow_error(&err) {
                        return error_response_with_code(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("context_length_exceeded"),
                            format!("{err:#}"),
                        );
                    }
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        format!("{err:#}"),
                    );
                }
            }
        }

        let elapsed_s = t0.elapsed().as_secs_f64();
        if tok_per_sec <= 0.0 && completion_tokens > 0 && elapsed_s > 0.0 {
            tok_per_sec = completion_tokens as f64 / elapsed_s;
        }

        let hit_length = finish_reason.as_deref() == Some("length");
        let (content_out, reasoning_out, tool_calls_out, final_finish) = if tools_active {
            let parsed = parse_assistant_output_with_finish(
                &full_text,
                effective_tools.as_deref(),
                enable_thinking,
                finish_reason.as_deref(),
            );
            if !parsed.tool_calls.is_empty() {
                let wire_calls: Vec<OpenAiToolCall> = parsed
                    .tool_calls
                    .into_iter()
                    .map(|tc| OpenAiToolCall {
                        id: next_tool_call_id(),
                        kind: "function",
                        function: OpenAiFunctionCall {
                            name: tc.name,
                            arguments: tc.arguments,
                        },
                    })
                    .collect();
                let content = if parsed.content.is_empty() {
                    None
                } else {
                    Some(parsed.content)
                };
                let reason = if hit_length {
                    "length".to_string()
                } else {
                    "tool_calls".to_string()
                };
                (
                    content,
                    parsed.reasoning_content,
                    Some(wire_calls),
                    reason,
                )
            } else {
                (
                    Some(parsed.content),
                    parsed.reasoning_content,
                    None,
                    finish_reason.unwrap_or_else(|| "stop".to_string()),
                )
            }
        } else {
            let (reasoning, body) = extract_thinking(&full_text, enable_thinking);
            (
                Some(body.to_string()),
                reasoning,
                None,
                finish_reason.unwrap_or_else(|| "stop".to_string()),
            )
        };

        let resp = ChatCompletionResponse {
            id: req_id,
            object: "chat.completion",
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessageOut {
                    role: "assistant",
                    content: content_out,
                    reasoning_content: reasoning_out,
                    tool_calls: tool_calls_out,
                },
                logprobs: if want_logprobs && !collected_logprobs.is_empty() {
                    Some(ChoiceLogprobs {
                        content: collected_logprobs,
                    })
                } else {
                    None
                },
                finish_reason: final_finish,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
            },
            timings: Timings {
                prompt_tokens,
                completion_tokens,
                predicted_per_second: tok_per_sec,
                elapsed_ms: elapsed_s * 1000.0,
            },
        };
        match serde_json::to_vec(&resp) {
            Ok(bytes) => {
                if let Some(key) = cache_key {
                    state.result_cache.insert(key, bytes.clone());
                }
                json_bytes_response(bytes)
            }
            Err(err) => error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("Failed to serialize response: {err}"),
            ),
        }
    }
}

// =============================================================================
// OpenAI Legacy & Fill-In-The-Middle Completions (`POST /v1/completions`)
// (inspired by `haseebeqx/mist`, MIT)
// =============================================================================

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    echo: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    use_dflash: Option<bool>,
    #[serde(default)]
    logprobs: Option<usize>,
}

/// Format an OpenAI `/v1/completions` prompt + optional FIM `suffix` into a raw prompt string.
pub fn format_fim_prompt(prompt: &str, suffix: Option<&str>) -> String {
    match suffix {
        Some(suf) if !suf.is_empty() => {
            format!("<|fim_prefix|>{prompt}<|fim_suffix|>{suf}<|fim_middle|>")
        }
        _ => prompt.to_string(),
    }
}

async fn handle_completions(
    State(state): State<ServerState>,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, false) {
        return resp;
    }
    let prompt_str = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(arr) => arr
            .first()
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    };
    if prompt_str.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt must be a non-empty string",
        );
    }

    let raw_prompt = format_fim_prompt(&prompt_str, req.suffix.as_deref());
    let model_name = req
        .model
        .unwrap_or_else(|| state.backend.model_id().to_string());
    let max_tokens = req.max_tokens.unwrap_or(512).clamp(1, 32768);
    let temperature = match validate_temperature(req.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let top_p = req.top_p.unwrap_or(DEFAULT_TOP_P);
    let is_stream = req.stream.unwrap_or(false);
    let echo = req.echo.unwrap_or(false);
    let mut stop = match req.stop {
        Some(Value::String(s)) if !s.is_empty() => vec![s],
        Some(Value::Array(arr)) => arr
            .into_iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    };
    if req.suffix.is_some() && !stop.iter().any(|s| s == "<|file_sep|>") {
        stop.push("<|file_sep|>".to_string());
    }
    let want_logprobs = req.logprobs.is_some();
    let top_logprobs_k = req.logprobs.unwrap_or(0).min(20);

    let penalties = parse_sampling_penalties(
        req.frequency_penalty,
        req.presence_penalty,
        req.repetition_penalty,
        req.logit_bias.as_ref(),
    );
    let gen_req = GenRequest {
        messages: vec![("user".to_string(), raw_prompt.clone())],
        raw_messages: Vec::new(),
        raw_prompt: Some(raw_prompt),
        tools: None,
        tool_choice: None,
        stop,
        max_tokens,
        temperature,
        top_p,
        penalties,
        enable_thinking: false,
        reasoning_effort: None,
        think_leash: false,
        thinking_answer_room: None,
        logprobs: want_logprobs,
        top_logprobs: top_logprobs_k,
        is_aux_request: false,
        use_dflash: req.use_dflash.unwrap_or(true),
        response_format: None,
        raw_response_format: None,
    };

    let req_id = format!(
        "cmpl-pewter-{}-{}",
        unix_timestamp(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let created = unix_timestamp();
    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();

    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if is_stream {
        let first_peek = peek_first_chunk(&mut rx).await;
        if let FirstChunkPeek::Err(err) = first_peek {
            if is_memory_pressure_error(&err) {
                return memory_pressure_503_response(false, 0, 0);
            }
            if is_context_overflow_error(&err) {
                return error_response_with_code(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("context_length_exceeded"),
                    format!("{err:#}"),
                );
            }
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{err:#}"),
            );
        }

        let mut initial_events: VecDeque<Event> = VecDeque::new();
        if echo {
            let payload = json!({
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{ "text": prompt_str, "index": 0, "logprobs": Value::Null, "finish_reason": Value::Null }]
            });
            initial_events.push_back(Event::default().data(payload.to_string()));
        }
        let mut initially_done = false;
        match first_peek {
            FirstChunkPeek::Chunk(chunk) => {
                if let Some((done, total)) = parse_prefill_progress(&chunk) {
                    initial_events.push_back(sse_prefill_progress_event(done, total));
                } else {
                    let payload = json!({
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{ "text": chunk.text, "index": 0, "logprobs": Value::Null, "finish_reason": chunk.finish_reason }]
                    });
                    initial_events.push_back(Event::default().data(payload.to_string()));
                }
            }
            FirstChunkPeek::Closed => {
                initially_done = true;
                initial_events.push_back(Event::default().data("[DONE]"));
            }
            FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
        }

        let sse_stream = stream::unfold(
            (rx, req_id, created, model_name, initial_events, initially_done),
            |(mut rx, id, created, model, mut pending, mut done)| async move {
                loop {
                    if let Some(ev) = pending.pop_front() {
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (rx, id, created, model, pending, done),
                        ));
                    }
                    if done {
                        return None;
                    }
                    match rx.recv().await {
                        Some(Ok(chunk)) => {
                            if let Some((done, total)) = parse_prefill_progress(&chunk) {
                                pending.push_back(sse_prefill_progress_event(done, total));
                            } else {
                                let payload = json!({
                                    "id": id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model,
                                    "choices": [{ "text": chunk.text, "index": 0, "logprobs": Value::Null, "finish_reason": chunk.finish_reason }]
                                });
                                pending.push_back(Event::default().data(payload.to_string()));
                            }
                        }
                        Some(Err(err)) => {
                            done = true;
                            let payload = json!({ "error": { "message": format!("{err:#}"), "type": "server_error" } });
                            return Some((
                                Ok::<Event, Infallible>(Event::default().data(payload.to_string())),
                                (rx, id, created, model, pending, done),
                            ));
                        }
                        None => {
                            done = true;
                            pending.push_back(Event::default().data("[DONE]"));
                        }
                    }
                }
            },
        );
        proxy_safe_sse_response(sse_stream)
    } else {
        let mut full_text = if echo { prompt_str } else { String::new() };
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut tok_per_sec = 0.0f64;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                    if chunk.tok_per_sec > 0.0 {
                        tok_per_sec = chunk.tok_per_sec;
                    }
                }
                Err(err) => {
                    if is_context_overflow_error(&err) {
                        return error_response_with_code(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("context_length_exceeded"),
                            format!("{err:#}"),
                        );
                    }
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        format!("{err:#}"),
                    );
                }
            }
        }

        let elapsed_s = t0.elapsed().as_secs_f64();
        let body = json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "text": full_text,
                "index": 0,
                "logprobs": Value::Null,
                "finish_reason": finish_reason.unwrap_or_else(|| "stop".to_string()),
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "predicted_per_second": tok_per_sec,
                "elapsed_ms": elapsed_s * 1000.0,
            }
        });
        (StatusCode::OK, Json(body)).into_response()
    }
}

// =============================================================================
// OpenAI Responses API (`POST /v1/responses`, inspired by `ashhart/TensorFold`)
// =============================================================================

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    reasoning: Option<ResponsesReasoningCfg>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    think_leash: Option<bool>,
    #[serde(default)]
    use_dflash: Option<bool>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    text: Option<ResponsesTextConfig>,
}

#[derive(Debug, Deserialize)]
struct ResponsesTextConfig {
    #[serde(default)]
    format: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ResponsesReasoningCfg {
    #[serde(default)]
    effort: Option<String>,
}

/// Normalize OpenAI `/v1/responses` `text.format` (`json_object` / `json_schema`) into the
/// canonical OpenAI `response_format` JSON value for both grammar enforcement and Jinja templates
/// (`jundot/omlx` `d10b7c66`).
fn responses_raw_response_format(text: Option<&ResponsesTextConfig>) -> Option<Value> {
    let fmt = text?.format.as_ref()?;
    let obj = fmt.as_object()?;
    let kind = obj.get("type")?.as_str()?;
    match kind {
        "json_object" => Some(json!({ "type": "json_object" })),
        "json_schema" => {
            if obj.get("json_schema").is_some_and(|v| v.is_object()) {
                Some(fmt.clone())
            } else {
                let mut inner = serde_json::Map::new();
                if let Some(name) = obj.get("name") {
                    inner.insert("name".to_string(), name.clone());
                }
                if let Some(schema) = obj.get("schema") {
                    inner.insert("schema".to_string(), schema.clone());
                }
                if let Some(strict) = obj.get("strict") {
                    inner.insert("strict".to_string(), strict.clone());
                }
                if let Some(desc) = obj.get("description") {
                    inner.insert("description".to_string(), desc.clone());
                }
                Some(json!({
                    "type": "json_schema",
                    "json_schema": Value::Object(inner),
                }))
            }
        }
        _ => None,
    }
}

fn extract_responses_content_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                    continue;
                }
                let kind = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(kind, "" | "text" | "input_text" | "output_text")
                    && let Some(t) = p.get("text").and_then(|v| v.as_str())
                {
                    out.push_str(t);
                }
            }
            out
        }
        other => other.to_string(),
    }
}

/// Normalize OpenAI `/v1/responses` `instructions` + `input` (plain string OR array of
/// `{role, content}` / `{type: "message", role, content}` / `function_call` / `function_call_output`
/// items) into canonical OpenAI `(raw_messages, simple_messages)`.
pub fn normalize_responses_input(
    instructions: Option<&str>,
    input: Option<&Value>,
) -> std::result::Result<(Vec<Value>, Vec<(String, String)>), &'static str> {
    let mut raw: Vec<Value> = Vec::new();
    let mut simple: Vec<(String, String)> = Vec::new();

    if let Some(inst) = instructions
        && !inst.trim().is_empty()
    {
        raw.push(json!({ "role": "system", "content": inst }));
        simple.push(("system".to_string(), inst.to_string()));
    }

    let Some(inp) = input else {
        return Err("input is required");
    };

    match inp {
        Value::Null => return Err("input is required"),
        Value::String(s) => {
            if s.is_empty() {
                return Err("input must not be empty");
            }
            raw.push(json!({ "role": "user", "content": s }));
            simple.push(("user".to_string(), s.clone()));
        }
        Value::Object(_) => {
            normalize_single_response_item(inp, &mut raw, &mut simple);
        }
        Value::Array(items) => {
            for item in items {
                normalize_single_response_item(item, &mut raw, &mut simple);
            }
        }
        _ => return Err("input must be a string or an array of message items"),
    }

    if raw.is_empty() {
        return Err("input must contain at least one message");
    }
    let _ = populate_tool_call_names(&mut raw);
    Ok((raw, simple))
}

fn normalize_single_response_item(
    item: &Value,
    raw: &mut Vec<Value>,
    simple: &mut Vec<(String, String)>,
) {
    if let Some(s) = item.as_str() {
        if !s.is_empty() {
            raw.push(json!({ "role": "user", "content": s }));
            simple.push(("user".to_string(), s.to_string()));
        }
        return;
    }
    let Some(obj) = item.as_object() else {
        return;
    };
    let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match item_type {
        "function_call" => {
            let call_id = obj
                .get("call_id")
                .or_else(|| obj.get("id"))
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
                .unwrap_or_else(next_tool_call_id);
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let arguments = match obj.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(v) => v.to_string(),
                None => "{}".to_string(),
            };
            raw.push(json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    }
                }]
            }));
            simple.push(("assistant".to_string(), String::new()));
        }
        "function_call_output" => {
            let call_id = obj
                .get("call_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let out_text = obj
                .get("output")
                .map(extract_responses_content_text)
                .unwrap_or_default();
            let mut tool_msg = json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": out_text,
            });
            // Preserve explicit `"name"` on `function_call_output` (critical when `call_id.is_empty()`
            // for Codex Desktop / Muse Glimmer template compatibility, `jundot/omlx` `cf5d8be8`).
            if let Some(name) = obj
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && let Some(map) = tool_msg.as_object_mut()
            {
                map.insert("name".to_string(), Value::String(name.to_string()));
            }
            raw.push(tool_msg);
            simple.push(("tool".to_string(), out_text));
        }
        _ => {
            let raw_role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let role = if raw_role.eq_ignore_ascii_case("developer") {
                "system"
            } else {
                raw_role
            };
            let text = obj
                .get("content")
                .map(extract_responses_content_text)
                .unwrap_or_default();
            raw.push(json!({ "role": role, "content": text }));
            simple.push((role.to_string(), text));
        }
    }
}

/// Normalize OpenAI `/v1/responses` `tools` (accepting both flat Responses function tools
/// `{type: "function", name, description, parameters}` and Chat Completions nested tools
/// `{type: "function", function: {name, description, parameters}}`).
pub fn normalize_responses_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let ts = tools?;
    if ts.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(ts.len());
    for t in ts {
        let Some(obj) = t.as_object() else {
            continue;
        };
        if obj.get("function").is_some_and(|v| v.is_object()) {
            out.push(t.clone());
            continue;
        }
        let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let desc = obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let params = obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
        out.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": params,
            }
        }));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Build a compliant OpenAI `/v1/responses` JSON payload.
#[allow(clippy::too_many_arguments)]
pub fn build_responses_json(
    resp_id: &str,
    msg_id: &str,
    created_at: u64,
    model: &str,
    visible_text: &str,
    tool_calls: &[ParsedToolCall],
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Value {
    let mut output = Vec::new();
    if !visible_text.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": visible_text,
                "annotations": [],
            }],
        }));
    }
    for tc in tool_calls {
        let call_id = if tc.id.is_empty() {
            next_tool_call_id()
        } else {
            tc.id.clone()
        };
        output.push(json!({
            "id": format!("fc_{call_id}"),
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": model,
        "output": output,
        "output_text": visible_text,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    })
}

fn responses_sse_event(ev_type: &str, payload: Value) -> Event {
    Event::default().event(ev_type).data(payload.to_string())
}

struct ResponsesSseState {
    rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
    resp_id: String,
    msg_id: String,
    created_at: u64,
    model: String,
    tools_active: bool,
    effective_tools: Option<Vec<Value>>,
    enable_thinking: bool,
    seq: u64,
    in_think: bool,
    saw_first_non_ws: bool,
    suppress_after_tool: bool,
    pending: String,
    emitted_text: String,
    raw_full: String,
    finish_reason: Option<String>,
    prompt_tokens: usize,
    completion_tokens: usize,
    queue: VecDeque<Event>,
    finished: bool,
    done: bool,
}

impl ResponsesSseState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
        resp_id: String,
        msg_id: String,
        created_at: u64,
        model: String,
        tools_active: bool,
        effective_tools: Option<Vec<Value>>,
        enable_thinking: bool,
    ) -> Self {
        let mut st = Self {
            rx,
            resp_id,
            msg_id,
            created_at,
            model,
            tools_active,
            effective_tools,
            enable_thinking,
            seq: 0,
            in_think: enable_thinking,
            saw_first_non_ws: false,
            suppress_after_tool: false,
            pending: String::new(),
            emitted_text: String::new(),
            raw_full: String::new(),
            finish_reason: None,
            prompt_tokens: 0,
            completion_tokens: 0,
            queue: VecDeque::new(),
            finished: false,
            done: false,
        };
        let created_payload = json!({
            "type": "response.created",
            "sequence_number": st.next_seq(),
            "response": {
                "id": st.resp_id,
                "object": "response",
                "created_at": st.created_at,
                "status": "in_progress",
                "model": st.model,
                "output": [],
                "output_text": "",
            }
        });
        st.queue
            .push_back(responses_sse_event("response.created", created_payload));
        st
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    fn emit_delta(&mut self, piece: &str) {
        if piece.is_empty() {
            return;
        }
        self.emitted_text.push_str(piece);
        let payload = json!({
            "type": "response.output_text.delta",
            "sequence_number": self.next_seq(),
            "item_id": self.msg_id,
            "output_index": 0,
            "content_index": 0,
            "delta": piece,
        });
        self.queue
            .push_back(responses_sse_event("response.output_text.delta", payload));
    }

    fn push_chunk(&mut self, chunk: GenChunk) {
        if let Some((done, total)) = parse_prefill_progress(&chunk) {
            self.queue
                .push_back(sse_prefill_progress_event(done, total));
            return;
        }
        if chunk.prompt_tokens > 0 {
            self.prompt_tokens = chunk.prompt_tokens;
        }
        if chunk.completion_tokens > 0 {
            self.completion_tokens = chunk.completion_tokens;
        }
        if chunk.finish_reason.is_some() {
            self.finish_reason = chunk.finish_reason.clone();
        }
        if !chunk.text.is_empty() {
            self.raw_full.push_str(&chunk.text);
            if !self.suppress_after_tool {
                self.pending.push_str(&chunk.text);
                self.drain_pending();
            }
        }
        if self.finish_reason.is_some() {
            self.finish();
        }
    }

    fn drain_pending(&mut self) {
        loop {
            if self.pending.is_empty() || self.suppress_after_tool {
                return;
            }
            if self.in_think {
                if let Some(close_idx) = self.pending.find(THINK_CLOSE) {
                    let after = &self.pending[close_idx + THINK_CLOSE.len()..];
                    self.pending = after.trim_start_matches(['\r', '\n']).to_string();
                    self.in_think = false;
                    self.saw_first_non_ws = true;
                    continue;
                }
                // Keep only a small tail that could be a partial `</think>` tag.
                let keep = THINK_CLOSE.len().saturating_sub(1);
                if self.pending.len() > keep {
                    let mut cut = self.pending.len() - keep;
                    while cut < self.pending.len() && !self.pending.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.pending.drain(..cut);
                }
                return;
            }

            if !self.saw_first_non_ws {
                let trimmed = self.pending.trim_start();
                if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN) {
                    self.pending = after_open.to_string();
                    self.in_think = true;
                    continue;
                }
                if !trimmed.is_empty() && THINK_OPEN.starts_with(trimmed) {
                    return;
                }
                if !trimmed.is_empty() {
                    self.saw_first_non_ws = true;
                }
            }

            if self.tools_active {
                if let Some(tc_idx) = self.pending.find(TOOL_CALL_OPEN) {
                    let before = self.pending[..tc_idx].to_string();
                    self.emit_delta(&before);
                    self.pending.clear();
                    self.suppress_after_tool = true;
                    return;
                }
                let safe_end = safe_prefix_len_excluding_tag_tail(&self.pending, TOOL_CALL_OPEN);
                if safe_end > 0 {
                    let piece = self.pending[..safe_end].to_string();
                    self.pending.drain(..safe_end);
                    self.emit_delta(&piece);
                }
                return;
            }

            let piece = std::mem::take(&mut self.pending);
            self.emit_delta(&piece);
            return;
        }
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.done = true;

        if !self.in_think && !self.suppress_after_tool && !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.emit_delta(&rem);
        }

        let (final_text, tool_calls) = if self.tools_active {
            let parsed = parse_assistant_output_with_finish(
                &self.raw_full,
                self.effective_tools.as_deref(),
                self.enable_thinking,
                self.finish_reason.as_deref(),
            );
            let txt = if self.emitted_text.is_empty() {
                parsed.content
            } else {
                self.emitted_text.clone()
            };
            (txt, parsed.tool_calls)
        } else {
            let txt = if self.emitted_text.is_empty() {
                let (_, body) = extract_thinking(&self.raw_full, self.enable_thinking);
                body.to_string()
            } else {
                self.emitted_text.clone()
            };
            (txt, Vec::new())
        };

        let done_payload = json!({
            "type": "response.output_text.done",
            "sequence_number": self.next_seq(),
            "item_id": self.msg_id,
            "output_index": 0,
            "content_index": 0,
            "text": final_text,
        });
        self.queue
            .push_back(responses_sse_event("response.output_text.done", done_payload));

        let completed_resp = build_responses_json(
            &self.resp_id,
            &self.msg_id,
            self.created_at,
            &self.model,
            &final_text,
            &tool_calls,
            self.prompt_tokens,
            self.completion_tokens,
        );
        let completed_payload = json!({
            "type": "response.completed",
            "sequence_number": self.next_seq(),
            "response": completed_resp,
        });
        self.queue.push_back(responses_sse_event(
            "response.completed",
            completed_payload,
        ));
    }
}

fn safe_prefix_len_excluding_tag_tail(s: &str, tag: &str) -> usize {
    let max_hold = tag.len().saturating_sub(1);
    let check_from = s.len().saturating_sub(max_hold);
    for (idx, _) in s.char_indices() {
        if idx >= check_from && tag.starts_with(&s[idx..]) {
            return idx;
        }
    }
    s.len()
}

async fn handle_responses(
    State(state): State<ServerState>,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, false) {
        return resp;
    }

    let (mut raw_messages, mut messages) =
        match normalize_responses_input(req.instructions.as_deref(), req.input.as_ref()) {
            Ok(pair) => pair,
            Err(msg) => {
                return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
            }
        };

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());

    let reasoning_effort = normalize_reasoning_effort(
        req.reasoning
            .as_ref()
            .and_then(|r| r.effort.as_deref())
            .or(req.reasoning_effort.as_deref()),
    );
    let enable_thinking = req
        .enable_thinking
        .unwrap_or_else(|| reasoning_effort.as_deref().is_some_and(|e| e != "none"));

    let max_tokens = req.max_output_tokens.unwrap_or(DEFAULT_MAX_TOKENS).max(1);
    let temperature = match validate_temperature(req.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };
    let top_p = req.top_p.unwrap_or(DEFAULT_TOP_P);
    let is_stream = req.stream.unwrap_or(false);
    let stop = parse_stop_sequences(req.stop.as_ref());
    let raw_response_format = responses_raw_response_format(req.text.as_ref());
    let response_format = ResponseFormatSpec::from_openai_value(raw_response_format.as_ref());

    let mut effective_tools = normalize_responses_tools(req.tools.as_deref());
    let mut tools_active = effective_tools.is_some() && !is_tool_choice_none(req.tool_choice.as_ref());
    if !tools_active {
        effective_tools = None;
    }

    if tools_active && let Some(trip) = detect_stuck_loop(&raw_messages, &state.stuck_cfg) {
        state.stuck_stats.record(trip.kind);
        if state.stuck_cfg.mode == StuckDetectorMode::Enforce {
            tools_active = false;
            effective_tools = None;
            let note = format!(
                "[System notice: {} Tools are temporarily disabled for this turn. Do NOT repeat the same tool call; concisely diagnose the root cause and provide your final answer or concrete next step.]",
                trip.summary
            );
            raw_messages.push(json!({ "role": "user", "content": note }));
            messages.push(("user".to_string(), note));
        }
    }

    let is_aux_request = is_auxiliary_side_request(is_stream, tools_active, messages.len());
    let gen_req = GenRequest {
        messages,
        raw_messages,
        raw_prompt: None,
        tools: effective_tools.clone(),
        tool_choice: req.tool_choice,
        stop,
        max_tokens,
        temperature,
        top_p,
        penalties: SamplingPenalties::default(),
        enable_thinking,
        reasoning_effort,
        think_leash: req.think_leash.unwrap_or(state.think_leash_default),
        thinking_answer_room: None,
        logprobs: false,
        top_logprobs: 0,
        is_aux_request,
        use_dflash: req.use_dflash.unwrap_or(true),
        response_format,
        raw_response_format,
    };

    let resp_id = next_response_id();
    let msg_id = next_response_msg_id();
    let created_at = unix_timestamp();

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);

    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if is_stream {
        let first_peek = peek_first_chunk(&mut rx).await;
        if let FirstChunkPeek::Err(err) = first_peek {
            if is_memory_pressure_error(&err) {
                return memory_pressure_503_response(false, 0, 0);
            }
            if is_context_overflow_error(&err) {
                return error_response_with_code(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    Some("context_length_exceeded"),
                    format!("{err:#}"),
                );
            }
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{err:#}"),
            );
        }

        let mut init = ResponsesSseState::new(
            rx,
            resp_id,
            msg_id,
            created_at,
            model_name,
            tools_active,
            effective_tools,
            enable_thinking,
        );
        match first_peek {
            FirstChunkPeek::Chunk(chunk) => init.push_chunk(chunk),
            FirstChunkPeek::Closed => init.finish(),
            FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
        }

        let sse_stream = stream::unfold(init, |mut st| async move {
            loop {
                if let Some(ev) = st.queue.pop_front() {
                    return Some((Ok::<Event, Infallible>(ev), st));
                }
                if st.done {
                    return None;
                }
                match st.rx.recv().await {
                    Some(Ok(chunk)) => st.push_chunk(chunk),
                    Some(Err(err)) => {
                        st.done = true;
                        let ev = responses_sse_event(
                            "error",
                            json!({
                                "type": "error",
                                "message": format!("{err:#}"),
                            }),
                        );
                        return Some((Ok::<Event, Infallible>(ev), st));
                    }
                    None => st.finish(),
                }
            }
        });
        proxy_safe_sse_response(sse_stream)
    } else {
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                }
                Err(err) => {
                    if is_memory_pressure_error(&err) {
                        return memory_pressure_503_response(false, 0, 0);
                    }
                    if is_context_overflow_error(&err) {
                        return error_response_with_code(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("context_length_exceeded"),
                            format!("{err:#}"),
                        );
                    }
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        format!("{err:#}"),
                    );
                }
            }
        }

        let (visible_text, tool_calls) = if tools_active {
            let parsed = parse_assistant_output_with_finish(
                &full_text,
                effective_tools.as_deref(),
                enable_thinking,
                finish_reason.as_deref(),
            );
            (parsed.content, parsed.tool_calls)
        } else {
            let (_, body) = extract_thinking(&full_text, enable_thinking);
            (body.to_string(), Vec::new())
        };

        let body = build_responses_json(
            &resp_id,
            &msg_id,
            created_at,
            &model_name,
            &visible_text,
            &tool_calls,
            prompt_tokens,
            completion_tokens,
        );
        (StatusCode::OK, Json(body)).into_response()
    }
}

// =============================================================================
// Anthropic Messages API Compatibility (`POST /v1/messages` for Claude Code)
// =============================================================================

/// Threshold (`max_tokens <= 256`) below which Anthropic `/v1/messages` requests with thinking
/// enabled automatically receive answer-room headroom so short classifier / JSON calls never
/// exhaust `max_tokens` inside `<think>...</think>` with empty visible text.
pub const ANTHROPIC_SHORT_MAX_TOKENS_THRESHOLD: usize = 256;

/// Resolve effective `thinking_answer_room` for an Anthropic `/v1/messages` request.
///
/// - Preserves any explicit `requested_answer_room` override verbatim.
/// - Leaves non-thinking requests (including `thinking: {"type": "disabled"}`) and long
///   `max_tokens > 256` requests untouched.
/// - When `enable_thinking` is `true` and `max_tokens <= 256`, preserves existing
///   `--thinking-answer-room` / `PEWTER_THINKING_ANSWER_ROOM` configuration when already set
///   (clamping only if `env_answer_room >= max_tokens`), and otherwise reserves
///   `(max_tokens / 2).clamp(1, 128)` tokens so the model closes `</think>` with ample room
///   for its visible answer.
pub fn resolve_anthropic_thinking_headroom(
    max_tokens: usize,
    enable_thinking: bool,
    requested_answer_room: Option<usize>,
    env_answer_room: usize,
) -> Option<usize> {
    if requested_answer_room.is_some() {
        return requested_answer_room;
    }
    if !enable_thinking || max_tokens <= 1 || max_tokens > ANTHROPIC_SHORT_MAX_TOKENS_THRESHOLD {
        return None;
    }
    if env_answer_room > 0 {
        return if env_answer_room >= max_tokens {
            Some((max_tokens / 2).max(1))
        } else {
            None
        };
    }
    Some((max_tokens / 2).clamp(1, 128))
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageIn>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingCfg>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    output_config: Option<AnthropicOutputConfig>,
    #[serde(default)]
    thinking_answer_room: Option<usize>,
    #[serde(default)]
    pub cache_salt: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicCountTokensRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageIn>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingCfg>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    output_config: Option<AnthropicOutputConfig>,
}

#[derive(Debug, Deserialize)]
struct AnthropicThinkingCfg {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    budget_tokens: Option<usize>,
    #[serde(default)]
    effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicOutputConfig {
    #[serde(default)]
    effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessageIn {
    role: String,
    content: Value,
}

fn anthropic_error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    anthropic_error_response_with_code(status, err_type, None, message)
}

fn anthropic_error_response_with_code(
    status: StatusCode,
    err_type: &str,
    code: Option<&str>,
    message: impl Into<String>,
) -> Response {
    let mut err_obj = serde_json::Map::new();
    err_obj.insert("type".to_string(), Value::String(err_type.to_string()));
    if let Some(c) = code {
        err_obj.insert("code".to_string(), Value::String(c.to_string()));
    }
    err_obj.insert("message".to_string(), Value::String(message.into()));
    let body = json!({
        "type": "error",
        "error": Value::Object(err_obj),
    });
    (status, Json(body)).into_response()
}

fn extract_anthropic_system_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn extract_anthropic_tool_result_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                }
            }
            out
        }
        other => other.to_string(),
    }
}

/// Convert Anthropic `tools` (`{name, description, input_schema}`) into OpenAI-shaped function tools
/// so Qwen4's native `chat_template.jinja` renders them identically.
fn convert_anthropic_tools(tools: Option<&[Value]>) -> Option<Vec<Value>> {
    let ts = tools?;
    if ts.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(ts.len());
    for t in ts {
        let Some(obj) = t.as_object() else {
            continue;
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.contains_key("function")
        {
            out.push(t.clone());
            continue;
        }
        let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let desc = obj
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let params = obj
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        out.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": params,
            }
        }));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Translate Anthropic `system` + `messages` (including `thinking`, `tool_use`, `tool_result` blocks)
/// into our canonical OpenAI-shaped `(raw_messages, simple_messages)`.
fn convert_anthropic_messages(
    system: Option<&Value>,
    messages: &[AnthropicMessageIn],
) -> (Vec<Value>, Vec<(String, String)>) {
    let mut raw: Vec<Value> = Vec::new();
    let mut simple: Vec<(String, String)> = Vec::new();

    if let Some(sys) = system {
        let sys_text = extract_anthropic_system_text(sys);
        if !sys_text.is_empty() {
            raw.push(json!({ "role": "system", "content": sys_text }));
            simple.push(("system".to_string(), sys_text));
        }
    }

    for msg in messages {
        match &msg.content {
            Value::String(s) => {
                raw.push(json!({ "role": msg.role, "content": s }));
                simple.push((msg.role.clone(), s.clone()));
            }
            Value::Array(blocks) => {
                if msg.role == "assistant" {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();

                    for blk in blocks {
                        let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match btype {
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str())
                                    && !t.is_empty()
                                {
                                    text_parts.push(t.to_string());
                                }
                            }
                            "thinking" => {
                                if let Some(t) = blk.get("thinking").and_then(|v| v.as_str())
                                    && !t.is_empty()
                                {
                                    thinking_parts.push(t.to_string());
                                }
                            }
                            "tool_use" => {
                                let id = blk
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(str::to_string)
                                    .unwrap_or_else(next_tool_call_id);
                                let name = blk
                                    .get("name")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let input = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                                let args_str = serde_json::to_string(&input)
                                    .unwrap_or_else(|_| "{}".to_string());
                                tool_calls.push(json!({
                                    "id": id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": args_str,
                                    }
                                }));
                            }
                            _ => {}
                        }
                    }

                    let joined_text = text_parts.join("\n");
                    let mut obj = serde_json::Map::new();
                    obj.insert("role".to_string(), json!("assistant"));
                    if joined_text.is_empty() && !tool_calls.is_empty() {
                        obj.insert("content".to_string(), Value::Null);
                    } else {
                        obj.insert("content".to_string(), json!(joined_text));
                    }
                    if !thinking_parts.is_empty() {
                        obj.insert(
                            "reasoning_content".to_string(),
                            json!(thinking_parts.join("\n")),
                        );
                    }
                    if !tool_calls.is_empty() {
                        obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
                    }
                    raw.push(Value::Object(obj));
                    simple.push(("assistant".to_string(), joined_text));
                } else {
                    // User message may interleave `tool_result` blocks and `text` blocks.
                    let mut user_texts = Vec::new();
                    for blk in blocks {
                        let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match btype {
                            "tool_result" => {
                                let tc_id = blk
                                    .get("tool_use_id")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .to_string();
                                let is_err = blk
                                    .get("is_error")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                let mut res_text = blk
                                    .get("content")
                                    .map(extract_anthropic_tool_result_text)
                                    .unwrap_or_default();
                                if is_err && !res_text.to_ascii_lowercase().contains("error") {
                                    res_text = format!("Error: {res_text}");
                                }
                                raw.push(json!({
                                    "role": "tool",
                                    "tool_call_id": tc_id,
                                    "content": res_text,
                                }));
                                simple.push(("tool".to_string(), res_text));
                            }
                            "text" => {
                                if let Some(t) = blk.get("text").and_then(|v| v.as_str())
                                    && !t.is_empty()
                                {
                                    user_texts.push(t.to_string());
                                }
                            }
                            _ => {}
                        }
                    }
                    if !user_texts.is_empty() {
                        let joined = user_texts.join("\n");
                        raw.push(json!({ "role": msg.role, "content": joined }));
                        simple.push((msg.role.clone(), joined));
                    }
                }
            }
            _ => {}
        }
    }

    let _ = populate_tool_call_names(&mut raw);
    (raw, simple)
}

fn next_anthropic_msg_id() -> String {
    let seq = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("msg_pups_{}_{seq}", unix_timestamp())
}

fn anthropic_stop_reason(finish: &str, has_tools: bool) -> &'static str {
    if finish == "length" {
        "max_tokens"
    } else if has_tools {
        "tool_use"
    } else {
        "end_turn"
    }
}

fn anthropic_sse_event(ev_type: &str, payload: Value) -> Event {
    Event::default()
        .event(ev_type)
        .data(payload.to_string())
}

/// Anthropic Messages API `POST /v1/messages/count_tokens`:
/// computes exact `{"input_tokens": N}` using the backend's chat template + tools + tokenizer
/// without touching GPU/KV state.
async fn handle_anthropic_count_tokens(
    State(state): State<ServerState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Response {
    if req.messages.is_empty() {
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }

    let (enable_thinking, reasoning_effort) = anthropic_thinking_to_reasoning_effort(
        req.thinking.as_ref().map(|t| t.kind.as_str()),
        req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
        req.thinking.as_ref().and_then(|t| t.budget_tokens),
        req.reasoning_effort.as_deref(),
        req.output_config.as_ref().and_then(|o| o.effort.as_deref()),
    );

    let mut effective_tools = convert_anthropic_tools(req.tools.as_deref());
    let tools_active = effective_tools.is_some()
        && !is_tool_choice_none(req.tool_choice.as_ref())
        && req
            .tool_choice
            .as_ref()
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
            != Some("none");
    if !tools_active {
        effective_tools = None;
    }

    let (raw_messages, messages) = convert_anthropic_messages(req.system.as_ref(), &req.messages);
    let input = CountTokensInput {
        messages,
        raw_messages,
        tools: effective_tools,
        enable_thinking,
        reasoning_effort,
    };

    let backend = Arc::clone(&state.backend);
    match tokio::task::spawn_blocking(move || backend.count_tokens(&input)).await {
        Ok(Ok(input_tokens)) => {
            (StatusCode::OK, Json(json!({ "input_tokens": input_tokens }))).into_response()
        }
        Ok(Err(err)) => anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            format!("{err:#}"),
        ),
        Err(join_err) => anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            format!("token counting task failed: {join_err}"),
        ),
    }
}

async fn handle_anthropic_messages(
    State(state): State<ServerState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, true) {
        return resp;
    }
    if req.messages.is_empty() {
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages must not be empty",
        );
    }

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());

    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).max(1);
    let (enable_thinking, reasoning_effort) = anthropic_thinking_to_reasoning_effort(
        req.thinking.as_ref().map(|t| t.kind.as_str()),
        req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
        req.thinking.as_ref().and_then(|t| t.budget_tokens),
        req.reasoning_effort.as_deref(),
        req.output_config.as_ref().and_then(|o| o.effort.as_deref()),
    );

    let mut effective_tools = convert_anthropic_tools(req.tools.as_deref());
    let mut tools_active = effective_tools.is_some()
        && !is_tool_choice_none(req.tool_choice.as_ref())
        && req
            .tool_choice
            .as_ref()
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
            != Some("none");
    if !tools_active {
        effective_tools = None;
    }

    let (mut raw_messages, mut messages) =
        convert_anthropic_messages(req.system.as_ref(), &req.messages);

    if tools_active && let Some(trip) = detect_stuck_loop(&raw_messages, &state.stuck_cfg) {
        state.stuck_stats.record(trip.kind);
        if let Some(ref store) = state.telemetry {
            store.update_stuck(
                state.stuck_cfg.mode.as_str(),
                state.stuck_stats.total_trips.load(Ordering::Relaxed),
                state.stuck_stats.repeat_trips.load(Ordering::Relaxed),
                state.stuck_stats.alt_trips.load(Ordering::Relaxed),
                state.stuck_stats.error_trips.load(Ordering::Relaxed),
            );
            store.log_event(
                "STUCK",
                format!(
                    "[{}] {} ({}): {}",
                    state.stuck_cfg.mode.as_str(),
                    trip.kind.as_str(),
                    trip.tool,
                    trip.summary
                ),
                "warn",
            );
        }
        if !state.quiet_stderr {
            eprintln!(
                "{}",
                json!({
                    "event": "stuck_detector_trip",
                    "api": "anthropic",
                    "mode": state.stuck_cfg.mode.as_str(),
                    "kind": trip.kind.as_str(),
                    "tool": trip.tool,
                    "count": trip.count,
                    "summary": trip.summary,
                })
            );
        }
        if state.stuck_cfg.mode == StuckDetectorMode::Enforce {
            tools_active = false;
            effective_tools = None;
            let note = format!(
                "[System notice: {} Tools are temporarily disabled for this turn. Do NOT repeat the same tool call; concisely diagnose the root cause and provide your final answer or concrete next step.]",
                trip.summary
            );
            raw_messages.push(json!({ "role": "user", "content": note }));
            messages.push(("user".to_string(), note));
        }
    }

    let temperature = match validate_temperature(req.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg,
            );
        }
    };
    let is_stream = req.stream.unwrap_or(false);
    let cache_salt = req.cache_salt;
    let is_aux_request = is_auxiliary_side_request(is_stream, tools_active, messages.len());
    let thinking_answer_room = resolve_anthropic_thinking_headroom(
        max_tokens,
        enable_thinking,
        req.thinking_answer_room,
        crate::think_leash::thinking_answer_room_from_env(),
    );

    let gen_req = GenRequest {
        messages,
        raw_messages,
        raw_prompt: None,
        tools: effective_tools.clone(),
        tool_choice: req.tool_choice,
        stop: req.stop_sequences.unwrap_or_default(),
        max_tokens,
        temperature,
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        penalties: SamplingPenalties::default(),
        enable_thinking,
        reasoning_effort,
        think_leash: state.think_leash_default,
        thinking_answer_room,
        logprobs: false,
        top_logprobs: 0,
        is_aux_request,
        use_dflash: true,
        response_format: None,
        raw_response_format: None,
    };

    let cache_key = if is_result_cache_eligible(
        state.result_cache.is_enabled(),
        is_stream,
        temperature,
        cache_salt.as_deref(),
    ) {
        Some(compute_result_cache_key(
            "anthropic_messages",
            state.backend.model_id(),
            &model_name,
            &gen_req.raw_messages,
            gen_req.tools.as_deref(),
            gen_req.tool_choice.as_ref(),
            &gen_req.stop,
            gen_req.max_tokens,
            gen_req.enable_thinking,
            gen_req.reasoning_effort.as_deref(),
            None,
        ))
    } else {
        None
    };

    if let Some(key) = cache_key
        && let Some(cached_bytes) = state.result_cache.get(key)
    {
        return json_bytes_response(cached_bytes.to_vec());
    }

    let msg_id = next_anthropic_msg_id();
    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);

    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        if let Err(err) = backend.generate_stream(gen_req, tx.clone()) {
            let _ = tx.send(Err(err));
        }
    });

    if !is_stream {
        let mut full_text = String::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if let Some(fr) = chunk.finish_reason {
                        finish_reason = fr;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                }
                Err(err) => {
                    if is_memory_pressure_error(&err) {
                        return memory_pressure_503_response(true, 0, 0);
                    }
                    if is_context_overflow_error(&err) {
                        return anthropic_error_response_with_code(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            Some("context_length_exceeded"),
                            format!("{err:#}"),
                        );
                    }
                    return anthropic_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "api_error",
                        format!("{err:#}"),
                    );
                }
            }
        }

        let parsed = if tools_active {
            parse_assistant_output_with_finish(
                &full_text,
                effective_tools.as_deref(),
                enable_thinking,
                Some(finish_reason.as_str()),
            )
        } else {
            let (reasoning, body) = extract_thinking(&full_text, enable_thinking);
            ParsedAssistantOutput {
                reasoning_content: reasoning,
                content: body.to_string(),
                tool_calls: Vec::new(),
            }
        };

        let mut content_blocks: Vec<Value> = Vec::new();
        if let Some(ref think) = parsed.reasoning_content
            && !think.is_empty()
        {
            content_blocks.push(json!({
                "type": "thinking",
                "thinking": think,
            }));
        }
        if !parsed.content.is_empty() || parsed.tool_calls.is_empty() {
            content_blocks.push(json!({
                "type": "text",
                "text": parsed.content,
            }));
        }
        let has_tools = !parsed.tool_calls.is_empty();
        for tc in parsed.tool_calls {
            let input_val: Value =
                serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
            content_blocks.push(json!({
                "type": "tool_use",
                "id": next_tool_call_id(),
                "name": tc.name,
                "input": input_val,
            }));
        }

        let body = json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": content_blocks,
            "stop_reason": anthropic_stop_reason(&finish_reason, has_tools),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
            }
        });
        return match serde_json::to_vec(&body) {
            Ok(bytes) => {
                if let Some(key) = cache_key {
                    state.result_cache.insert(key, bytes.clone());
                }
                json_bytes_response(bytes)
            }
            Err(err) => anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                format!("Failed to serialize response: {err}"),
            ),
        };
    }

    // Streaming Anthropic SSE (`message_start` -> `content_block_*` -> `message_delta` -> `message_stop`)
    struct AnthSseState {
        rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
        msg_id: String,
        model: String,
        tools_active: bool,
        tools: Option<Vec<Value>>,
        enable_thinking: bool,
        started: bool,
        done: bool,
        block_index: usize,
        active_block_type: Option<&'static str>, // "thinking" | "text"
        mode: StreamMode,
        pending_text: String,
        tool_buf: String,
        emitted_tool_calls: usize,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
        queue: VecDeque<Event>,
    }

    impl AnthSseState {
        fn ensure_started(&mut self) {
            if !self.started {
                self.started = true;
                self.queue.push_back(anthropic_sse_event(
                    "message_start",
                    json!({
                        "type": "message_start",
                        "message": {
                            "id": self.msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": self.model,
                            "content": [],
                            "stop_reason": Value::Null,
                            "stop_sequence": Value::Null,
                            "usage": {
                                "input_tokens": self.prompt_tokens,
                                "output_tokens": 0,
                            }
                        }
                    }),
                ));
            }
        }

        fn close_active_block(&mut self) {
            if self.active_block_type.take().is_some() {
                self.queue.push_back(anthropic_sse_event(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop",
                        "index": self.block_index,
                    }),
                ));
                self.block_index += 1;
            }
        }

        fn emit_thinking(&mut self, text: &str) {
            if text.is_empty() {
                return;
            }
            self.ensure_started();
            if self.active_block_type != Some("thinking") {
                self.close_active_block();
                self.active_block_type = Some("thinking");
                self.queue.push_back(anthropic_sse_event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": self.block_index,
                        "content_block": { "type": "thinking", "thinking": "" }
                    }),
                ));
            }
            self.queue.push_back(anthropic_sse_event(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": self.block_index,
                    "delta": { "type": "thinking_delta", "thinking": text }
                }),
            ));
        }

        fn emit_text(&mut self, text: &str) {
            if text.is_empty() {
                return;
            }
            self.ensure_started();
            if self.active_block_type != Some("text") {
                self.close_active_block();
                self.active_block_type = Some("text");
                self.queue.push_back(anthropic_sse_event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": self.block_index,
                        "content_block": { "type": "text", "text": "" }
                    }),
                ));
            }
            self.queue.push_back(anthropic_sse_event(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": self.block_index,
                    "delta": { "type": "text_delta", "text": text }
                }),
            ));
        }

        fn emit_tool_calls(&mut self, calls: Vec<(String, String)>) {
            for (name, args_json) in calls {
                self.ensure_started();
                self.close_active_block();
                let idx = self.block_index;
                let id = next_tool_call_id();
                self.emitted_tool_calls += 1;
                self.queue.push_back(anthropic_sse_event(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": id,
                            "name": name,
                            "input": {}
                        }
                    }),
                ));
                self.queue.push_back(anthropic_sse_event(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": args_json
                        }
                    }),
                ));
                self.queue.push_back(anthropic_sse_event(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                ));
                self.block_index += 1;
            }
        }

        fn process_delta(&mut self, delta: &str) {
            if delta.is_empty() {
                return;
            }
            if !self.tools_active && !self.enable_thinking {
                self.emit_text(delta);
                return;
            }
            self.pending_text.push_str(delta);
            loop {
                match self.mode {
                    StreamMode::Thinking => {
                        if self.tools_active && !self.started {
                            let trimmed = self.pending_text.trim_start();
                            if trimmed.starts_with(TOOL_CALL_OPEN) {
                                self.mode = StreamMode::Normal;
                                continue;
                            }
                            if !trimmed.is_empty() && TOOL_CALL_OPEN.starts_with(trimmed) {
                                break;
                            }
                        }
                        if let Some(pos) = self.pending_text.find(THINK_CLOSE) {
                            let thought = self.pending_text[..pos].to_string();
                            self.pending_text.drain(..pos + THINK_CLOSE.len());
                            self.emit_thinking(&thought);
                            self.mode = StreamMode::Normal;
                        } else {
                            let hold = longest_suffix_prefix_len(&self.pending_text, THINK_CLOSE);
                            let safe = self.pending_text.len() - hold;
                            if safe > 0 {
                                let out = self.pending_text[..safe].to_string();
                                self.pending_text.drain(..safe);
                                self.emit_thinking(&out);
                            }
                            break;
                        }
                    }
                    StreamMode::Normal => {
                        if self.tools_active
                            && let Some(pos) = self.pending_text.find(TOOL_CALL_OPEN)
                        {
                            let before = self.pending_text[..pos].to_string();
                            self.pending_text.drain(..pos + TOOL_CALL_OPEN.len());
                            if !before.trim().is_empty() {
                                self.emit_text(&before);
                            }
                            self.tool_buf.clear();
                            self.mode = StreamMode::InToolCall;
                        } else if self.tools_active {
                            let hold =
                                longest_suffix_prefix_len(&self.pending_text, TOOL_CALL_OPEN);
                            let safe = self.pending_text.len() - hold;
                            if safe > 0 {
                                let out = self.pending_text[..safe].to_string();
                                self.pending_text.drain(..safe);
                                self.emit_text(&out);
                            }
                            break;
                        } else {
                            let out = std::mem::take(&mut self.pending_text);
                            self.emit_text(&out);
                            break;
                        }
                    }
                    StreamMode::InToolCall => {
                        self.tool_buf.push_str(&self.pending_text);
                        self.pending_text.clear();
                        if let Some(pos) = self.tool_buf.find(TOOL_CALL_CLOSE) {
                            let inner = self.tool_buf[..pos].to_string();
                            let rest = self.tool_buf[pos + TOOL_CALL_CLOSE.len()..].to_string();
                            self.tool_buf.clear();
                            let (calls, truncated) =
                                parse_tool_call_inner_checked(&inner, self.tools.as_deref());
                            if !truncated
                                && !calls.is_empty()
                                && calls.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                            {
                                self.emit_tool_calls(calls);
                            } else {
                                self.emit_text(&format!(
                                    "{TOOL_CALL_OPEN}{inner}{TOOL_CALL_CLOSE}"
                                ));
                            }
                            self.mode = StreamMode::Normal;
                            self.pending_text.push_str(&rest);
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        fn finish(&mut self) {
            if self.done {
                return;
            }
            self.done = true;
            match self.mode {
                StreamMode::Thinking => {
                    let rem = std::mem::take(&mut self.pending_text);
                    self.emit_thinking(&rem);
                }
                StreamMode::Normal => {
                    let rem = std::mem::take(&mut self.pending_text);
                    if !rem.trim().is_empty() {
                        self.emit_text(&rem);
                    }
                }
                StreamMode::InToolCall => {
                    let mut rem = std::mem::take(&mut self.tool_buf);
                    rem.push_str(&std::mem::take(&mut self.pending_text));
                    if self.finish_reason == "length" {
                        if !rem.trim().is_empty() {
                            self.emit_text(&format!("{TOOL_CALL_OPEN}{rem}"));
                        }
                    } else {
                        let (calls, truncated) = if rem
                            .rfind("</function>")
                            .is_some_and(|i| rem[i + "</function>".len()..].trim().is_empty())
                        {
                            parse_tool_call_inner_checked(&rem, self.tools.as_deref())
                        } else {
                            (Vec::new(), true)
                        };
                        if !truncated
                            && !calls.is_empty()
                            && calls.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                        {
                            self.emit_tool_calls(calls);
                        } else if !rem.trim().is_empty() {
                            self.emit_text(&format!("{TOOL_CALL_OPEN}{rem}"));
                        }
                    }
                }
            }
            self.ensure_started();
            self.close_active_block();
            let stop_reason =
                anthropic_stop_reason(&self.finish_reason, self.emitted_tool_calls > 0);
            self.queue.push_back(anthropic_sse_event(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": Value::Null,
                    },
                    "usage": {
                        "output_tokens": self.completion_tokens,
                    }
                }),
            ));
            self.queue.push_back(anthropic_sse_event(
                "message_stop",
                json!({ "type": "message_stop" }),
            ));
        }
    }

    let first_peek = peek_first_chunk(&mut rx).await;
    if let FirstChunkPeek::Err(err) = first_peek {
        if is_context_overflow_error(&err) {
            return anthropic_error_response_with_code(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("context_length_exceeded"),
                format!("{err:#}"),
            );
        }
        return anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            format!("{err:#}"),
        );
    }

    let mut init = AnthSseState {
        rx,
        msg_id,
        model: model_name,
        tools_active,
        tools: effective_tools,
        enable_thinking,
        started: false,
        done: false,
        block_index: 0,
        active_block_type: None,
        mode: if enable_thinking {
            StreamMode::Thinking
        } else {
            StreamMode::Normal
        },
        pending_text: String::new(),
        tool_buf: String::new(),
        emitted_tool_calls: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: "stop".to_string(),
        queue: VecDeque::new(),
    };
    match first_peek {
        FirstChunkPeek::Chunk(chunk) => {
            if let Some((done, total)) = parse_prefill_progress(&chunk) {
                init.queue
                    .push_back(sse_prefill_progress_event(done, total));
            } else {
                if chunk.prompt_tokens > 0 {
                    init.prompt_tokens = chunk.prompt_tokens;
                }
                if chunk.completion_tokens > 0 {
                    init.completion_tokens = chunk.completion_tokens;
                }
                if let Some(fr) = chunk.finish_reason {
                    init.finish_reason = fr;
                }
                init.process_delta(&chunk.text);
            }
        }
        FirstChunkPeek::Closed => init.finish(),
        FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
    }

    let sse_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(ev) = st.queue.pop_front() {
                return Some((Ok::<Event, Infallible>(ev), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(Ok(chunk)) => {
                    if let Some((done, total)) = parse_prefill_progress(&chunk) {
                        st.queue.push_back(sse_prefill_progress_event(done, total));
                        continue;
                    }
                    if chunk.prompt_tokens > 0 {
                        st.prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        st.completion_tokens = chunk.completion_tokens;
                    }
                    if let Some(fr) = chunk.finish_reason {
                        st.finish_reason = fr;
                    }
                    st.process_delta(&chunk.text);
                }
                Some(Err(err)) => {
                    st.done = true;
                    let payload = if is_context_overflow_error(&err) {
                        json!({
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "code": "context_length_exceeded",
                                "message": format!("{err:#}")
                            }
                        })
                    } else {
                        json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": format!("{err:#}")
                            }
                        })
                    };
                    return Some((
                        Ok::<Event, Infallible>(anthropic_sse_event("error", payload)),
                        st,
                    ));
                }
                None => {
                    st.finish();
                }
            }
        }
    });

    proxy_safe_sse_response(sse_stream)
}

// =============================================================================
// Ollama-Compatible API (`/api/version`, `/api/tags`, `/api/chat`, `/api/generate`)
// =============================================================================

/// Format Unix seconds as an RFC3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) without extra crates.
fn format_rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let sod = unix_secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    // Howard Hinnant civil-from-days algorithm (exact proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[derive(Debug, Default, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    num_predict: Option<i64>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageIn>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    think: Option<bool>,
    #[serde(default)]
    options: Option<OllamaOptions>,
}

fn ollama_response_format(fmt: Option<&Value>) -> Option<ResponseFormatSpec> {
    let val = fmt?;
    if val.as_str() == Some("json") {
        return Some(ResponseFormatSpec::JsonObject);
    }
    if val.is_object() {
        return ResponseFormatSpec::from_openai_value(Some(&json!({
            "type": "json_schema",
            "json_schema": { "schema": val }
        })));
    }
    None
}

fn ollama_raw_response_format(fmt: Option<&Value>) -> Option<Value> {
    let val = fmt?;
    if val.as_str() == Some("json") {
        return Some(json!({ "type": "json_object" }));
    }
    if val.is_object() {
        return Some(json!({
            "type": "json_schema",
            "json_schema": { "schema": val }
        }));
    }
    None
}

fn ollama_tool_calls_value(calls: &[ParsedToolCall]) -> Value {
    let arr: Vec<Value> = calls
        .iter()
        .map(|tc| {
            let args_val = serde_json::from_str::<Value>(&tc.arguments)
                .unwrap_or_else(|_| json!({}));
            json!({
                "function": {
                    "name": tc.name,
                    "arguments": args_val,
                }
            })
        })
        .collect();
    Value::Array(arr)
}

fn ollama_error_response(status: StatusCode, message: impl Into<String>) -> Response {
    (status, Json(json!({ "error": message.into() }))).into_response()
}

fn ollama_context_overflow_response(message: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": message.into(),
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
        })),
    )
        .into_response()
}

fn ndjson_stream_response<S>(s: S) -> Response
where
    S: futures::Stream<Item = std::result::Result<String, Infallible>> + Send + 'static,
{
    let mut resp = (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "application/x-ndjson")],
        Body::from_stream(s),
    )
        .into_response();
    let headers = resp.headers_mut();
    headers.insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-cache, no-transform"),
    );
    headers.insert(
        axum::http::header::HeaderName::from_static("x-accel-buffering"),
        axum::http::HeaderValue::from_static("no"),
    );
    resp
}

async fn handle_ollama_version() -> Json<Value> {
    Json(json!({
        "version": format!("{}-pewter", env!("CARGO_PKG_VERSION")),
    }))
}

async fn handle_ollama_tags(State(state): State<ServerState>) -> Json<Value> {
    let model_id = state.backend.model_id();
    let modified_at = format_rfc3339_utc(state.started_unix);
    Json(json!({
        "models": [
            {
                "name": model_id,
                "model": model_id,
                "modified_at": modified_at,
                "size": 0,
                "digest": "pewter-local",
                "details": {
                    "parent_model": "",
                    "format": "pewter",
                    "family": "pewter",
                    "families": ["pewter"],
                    "parameter_size": "",
                    "quantization_level": ""
                }
            }
        ]
    }))
}

async fn handle_ollama_chat(
    State(state): State<ServerState>,
    Json(req): Json<OllamaChatRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, false) {
        return resp;
    }
    if req.messages.is_empty() {
        return ollama_error_response(StatusCode::BAD_REQUEST, "messages must not be empty");
    }

    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());
    let opts = req.options.unwrap_or_default();
    let is_stream = req.stream.unwrap_or(true);
    let enable_thinking = req.think.unwrap_or(false);
    let max_tokens = match opts.num_predict {
        Some(n) if n > 0 => n as usize,
        _ => DEFAULT_MAX_TOKENS,
    };
    let temperature = match validate_temperature(opts.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": msg,
                    "type": "invalid_request_error",
                })),
            )
                .into_response();
        }
    };
    let top_p = opts.top_p.unwrap_or(DEFAULT_TOP_P);
    let stop = parse_stop_sequences(opts.stop.as_ref());

    let mut tools_active = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let mut effective_tools = if tools_active { req.tools.clone() } else { None };

    let mut raw_messages: Vec<Value> = req
        .messages
        .iter()
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();
    let _ = populate_tool_call_names(&mut raw_messages);
    let mut messages: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| {
            let text = m.content.as_text();
            (m.role, text)
        })
        .collect();

    if tools_active && let Some(trip) = detect_stuck_loop(&raw_messages, &state.stuck_cfg) {
        state.stuck_stats.record(trip.kind);
        if state.stuck_cfg.mode == StuckDetectorMode::Enforce {
            tools_active = false;
            effective_tools = None;
            let note = format!(
                "[System notice: {} Tools are temporarily disabled for this turn. Do NOT repeat the same tool call; concisely diagnose the root cause and provide your final answer or concrete next step.]",
                trip.summary
            );
            raw_messages.push(json!({ "role": "user", "content": note }));
            messages.push(("user".to_string(), note));
        }
    }

    let is_aux_request = is_auxiliary_side_request(is_stream, tools_active, messages.len());
    let gen_req = GenRequest {
        messages,
        raw_messages,
        raw_prompt: None,
        tools: effective_tools.clone(),
        tool_choice: None,
        stop,
        max_tokens,
        temperature,
        top_p,
        penalties: SamplingPenalties::default(),
        enable_thinking,
        reasoning_effort: None,
        think_leash: state.think_leash_default,
        thinking_answer_room: None,
        logprobs: false,
        top_logprobs: 0,
        is_aux_request,
        use_dflash: true,
        response_format: ollama_response_format(req.format.as_ref()),
        raw_response_format: ollama_raw_response_format(req.format.as_ref()),
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();
    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if !is_stream {
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                }
                Err(err) => {
                    if is_context_overflow_error(&err) {
                        return ollama_context_overflow_response(format!("{err:#}"));
                    }
                    return ollama_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("{err:#}"),
                    );
                }
            }
        }

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let created_at = format_rfc3339_utc(unix_timestamp());
        let mut msg = json!({
            "role": "assistant",
            "content": "",
        });
        let done_reason;
        if tools_active {
            let parsed = parse_assistant_output_with_finish(
                &full_text,
                effective_tools.as_deref(),
                enable_thinking,
                finish_reason.as_deref(),
            );
            msg["content"] = Value::String(parsed.content);
            if let Some(thinking) = parsed.reasoning_content {
                msg["thinking"] = Value::String(thinking);
            }
            if !parsed.tool_calls.is_empty() {
                msg["tool_calls"] = ollama_tool_calls_value(&parsed.tool_calls);
            }
            if finish_reason.as_deref() == Some("length") {
                done_reason = "length".to_string();
            } else if !parsed.tool_calls.is_empty() {
                done_reason = "stop".to_string();
            } else {
                done_reason = finish_reason.unwrap_or_else(|| "stop".to_string());
            }
        } else {
            let (thinking, body) = extract_thinking(&full_text, enable_thinking);
            msg["content"] = Value::String(body.to_string());
            if let Some(th) = thinking {
                msg["thinking"] = Value::String(th);
            }
            done_reason = finish_reason.unwrap_or_else(|| "stop".to_string());
        }

        return Json(json!({
            "model": model_name,
            "created_at": created_at,
            "message": msg,
            "done": true,
            "done_reason": done_reason,
            "total_duration": elapsed_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": 0,
            "eval_count": completion_tokens,
            "eval_duration": elapsed_ns,
        }))
        .into_response();
    }

    // Streaming NDJSON (`application/x-ndjson`)
    struct OllamaChatStreamState {
        rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
        model: String,
        tools_active: bool,
        tools: Option<Vec<Value>>,
        enable_thinking: bool,
        mode: StreamMode,
        pending_text: String,
        tool_buf: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
        t0: Instant,
        done: bool,
        queue: VecDeque<String>,
    }

    impl OllamaChatStreamState {
        fn push_delta(&mut self, content: &str, thinking: Option<&str>) {
            if content.is_empty() && thinking.is_none_or(|t| t.is_empty()) {
                return;
            }
            let created_at = format_rfc3339_utc(unix_timestamp());
            let mut msg = json!({
                "role": "assistant",
                "content": content,
            });
            if let Some(th) = thinking
                && !th.is_empty()
            {
                msg["thinking"] = Value::String(th.to_string());
            }
            let mut line = json!({
                "model": self.model,
                "created_at": created_at,
                "message": msg,
                "done": false,
            })
            .to_string();
            line.push('\n');
            self.queue.push_back(line);
        }

        fn push_tool_calls(&mut self, calls: Vec<(String, String)>) {
            if calls.is_empty() {
                return;
            }
            let parsed: Vec<ParsedToolCall> = calls
                .into_iter()
                .map(|(name, arguments)| ParsedToolCall {
                    id: next_tool_call_id(),
                    name,
                    arguments,
                })
                .collect();
            let created_at = format_rfc3339_utc(unix_timestamp());
            let mut line = json!({
                "model": self.model,
                "created_at": created_at,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": ollama_tool_calls_value(&parsed),
                },
                "done": false,
            })
            .to_string();
            line.push('\n');
            self.queue.push_back(line);
        }

        fn process_delta(&mut self, delta: &str) {
            if delta.is_empty() {
                return;
            }
            if !self.tools_active && !self.enable_thinking {
                self.push_delta(delta, None);
                return;
            }
            self.pending_text.push_str(delta);
            loop {
                match self.mode {
                    StreamMode::Thinking => {
                        if self.tools_active && self.queue.is_empty() && self.completion_tokens <= 1 {
                            let trimmed = self.pending_text.trim_start();
                            if trimmed.starts_with(TOOL_CALL_OPEN) {
                                self.mode = StreamMode::Normal;
                                continue;
                            }
                            if !trimmed.is_empty() && TOOL_CALL_OPEN.starts_with(trimmed) {
                                break;
                            }
                        }
                        if let Some(pos) = self.pending_text.find(THINK_CLOSE) {
                            let thought = self.pending_text[..pos].to_string();
                            self.pending_text.drain(..pos + THINK_CLOSE.len());
                            self.push_delta("", Some(&thought));
                            self.mode = StreamMode::Normal;
                        } else {
                            let hold = longest_suffix_prefix_len(&self.pending_text, THINK_CLOSE);
                            let safe = self.pending_text.len() - hold;
                            if safe > 0 {
                                let out = self.pending_text[..safe].to_string();
                                self.pending_text.drain(..safe);
                                self.push_delta("", Some(&out));
                            }
                            break;
                        }
                    }
                    StreamMode::Normal => {
                        if self.tools_active
                            && let Some(pos) = self.pending_text.find(TOOL_CALL_OPEN)
                        {
                            let before = self.pending_text[..pos].to_string();
                            self.pending_text.drain(..pos + TOOL_CALL_OPEN.len());
                            if !before.trim().is_empty() {
                                self.push_delta(&before, None);
                            }
                            self.tool_buf.clear();
                            self.mode = StreamMode::InToolCall;
                        } else if self.tools_active {
                            let hold =
                                longest_suffix_prefix_len(&self.pending_text, TOOL_CALL_OPEN);
                            let safe = self.pending_text.len() - hold;
                            if safe > 0 {
                                let out = self.pending_text[..safe].to_string();
                                self.pending_text.drain(..safe);
                                self.push_delta(&out, None);
                            }
                            break;
                        } else {
                            let out = std::mem::take(&mut self.pending_text);
                            self.push_delta(&out, None);
                            break;
                        }
                    }
                    StreamMode::InToolCall => {
                        self.tool_buf.push_str(&self.pending_text);
                        self.pending_text.clear();
                        if let Some(pos) = self.tool_buf.find(TOOL_CALL_CLOSE) {
                            let inner = self.tool_buf[..pos].to_string();
                            let rest = self.tool_buf[pos + TOOL_CALL_CLOSE.len()..].to_string();
                            self.tool_buf.clear();
                            let (calls, truncated) =
                                parse_tool_call_inner_checked(&inner, self.tools.as_deref());
                            if !truncated
                                && !calls.is_empty()
                                && calls.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                            {
                                self.push_tool_calls(calls);
                            } else {
                                self.push_delta(&format!("{TOOL_CALL_OPEN}{inner}{TOOL_CALL_CLOSE}"), None);
                            }
                            self.pending_text = rest;
                            self.mode = StreamMode::Normal;
                        } else {
                            break;
                        }
                    }
                }
            }
        }

        fn finish(&mut self) {
            if self.done {
                return;
            }
            self.done = true;
            if self.mode == StreamMode::InToolCall {
                let mut buf = std::mem::take(&mut self.tool_buf);
                buf.push_str(&std::mem::take(&mut self.pending_text));
                if self.finish_reason == "length" {
                    if !buf.is_empty() {
                        self.push_delta(&format!("{TOOL_CALL_OPEN}{buf}"), None);
                    }
                } else {
                    let (calls, truncated) = if buf
                        .rfind("</function>")
                        .is_some_and(|i| buf[i + "</function>".len()..].trim().is_empty())
                    {
                        parse_tool_call_inner_checked(&buf, self.tools.as_deref())
                    } else {
                        (Vec::new(), true)
                    };
                    if !truncated
                        && !calls.is_empty()
                        && calls.iter().all(|(_, a)| is_valid_tool_call_arguments(a))
                    {
                        self.push_tool_calls(calls);
                    } else if !buf.is_empty() {
                        self.push_delta(&format!("{TOOL_CALL_OPEN}{buf}"), None);
                    }
                }
            } else if !self.pending_text.is_empty() {
                let tail = std::mem::take(&mut self.pending_text);
                match self.mode {
                    StreamMode::Thinking => self.push_delta("", Some(&tail)),
                    StreamMode::Normal | StreamMode::InToolCall => self.push_delta(&tail, None),
                }
            }
            let elapsed_ns = self.t0.elapsed().as_nanos() as u64;
            let created_at = format_rfc3339_utc(unix_timestamp());
            let mut done_line = json!({
                "model": self.model,
                "created_at": created_at,
                "message": {
                    "role": "assistant",
                    "content": "",
                },
                "done": true,
                "done_reason": self.finish_reason,
                "total_duration": elapsed_ns,
                "load_duration": 0,
                "prompt_eval_count": self.prompt_tokens,
                "prompt_eval_duration": 0,
                "eval_count": self.completion_tokens,
                "eval_duration": elapsed_ns,
            })
            .to_string();
            done_line.push('\n');
            self.queue.push_back(done_line);
        }
    }

    let first_peek = peek_first_chunk(&mut rx).await;
    if let FirstChunkPeek::Err(err) = first_peek {
        if is_context_overflow_error(&err) {
            return ollama_context_overflow_response(format!("{err:#}"));
        }
        return ollama_error_response(StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}"));
    }

    let mut init = OllamaChatStreamState {
        rx,
        model: model_name,
        tools_active,
        tools: effective_tools,
        enable_thinking,
        mode: if enable_thinking {
            StreamMode::Thinking
        } else {
            StreamMode::Normal
        },
        pending_text: String::new(),
        tool_buf: String::new(),
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: "stop".to_string(),
        t0,
        done: false,
        queue: VecDeque::new(),
    };
    match first_peek {
        FirstChunkPeek::Chunk(chunk) => {
            if parse_prefill_progress(&chunk).is_none() {
                if chunk.prompt_tokens > 0 {
                    init.prompt_tokens = chunk.prompt_tokens;
                }
                if chunk.completion_tokens > 0 {
                    init.completion_tokens = chunk.completion_tokens;
                }
                if let Some(fr) = chunk.finish_reason {
                    init.finish_reason = fr;
                }
                init.process_delta(&chunk.text);
            }
        }
        FirstChunkPeek::Closed => init.finish(),
        FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
    }

    let ndjson = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(line) = st.queue.pop_front() {
                return Some((Ok::<String, Infallible>(line), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(Ok(chunk)) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    if chunk.prompt_tokens > 0 {
                        st.prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        st.completion_tokens = chunk.completion_tokens;
                    }
                    if let Some(fr) = chunk.finish_reason {
                        st.finish_reason = fr;
                    }
                    st.process_delta(&chunk.text);
                }
                Some(Err(err)) => {
                    st.done = true;
                    let mut line = if is_context_overflow_error(&err) {
                        json!({
                            "error": format!("{err:#}"),
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                        })
                        .to_string()
                    } else {
                        json!({ "error": format!("{err:#}") }).to_string()
                    };
                    line.push('\n');
                    return Some((Ok::<String, Infallible>(line), st));
                }
                None => {
                    st.finish();
                }
            }
        }
    });

    ndjson_stream_response(ndjson)
}

async fn handle_ollama_generate(
    State(state): State<ServerState>,
    Json(req): Json<OllamaGenerateRequest>,
) -> Response {
    if let Some(resp) = check_memory_pressure_admission(&state, false) {
        return resp;
    }
    let model_name = req
        .model
        .filter(|m| !m.trim().is_empty())
        .unwrap_or_else(|| state.backend.model_id().to_string());
    let opts = req.options.unwrap_or_default();
    let is_stream = req.stream.unwrap_or(true);
    let enable_thinking = req.think.unwrap_or(false);
    let max_tokens = match opts.num_predict {
        Some(n) if n > 0 => n as usize,
        _ => DEFAULT_MAX_TOKENS,
    };
    let temperature = match validate_temperature(opts.temperature) {
        Ok(t) => t,
        Err(msg) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": msg,
                    "type": "invalid_request_error",
                })),
            )
                .into_response();
        }
    };
    let top_p = opts.top_p.unwrap_or(DEFAULT_TOP_P);
    let stop = parse_stop_sequences(opts.stop.as_ref());

    let mut messages = Vec::new();
    let mut raw_messages = Vec::new();
    if let Some(sys) = req.system
        && !sys.trim().is_empty()
    {
        raw_messages.push(json!({ "role": "system", "content": sys }));
        messages.push(("system".to_string(), sys));
    }
    raw_messages.push(json!({ "role": "user", "content": req.prompt }));
    messages.push(("user".to_string(), req.prompt));

    let is_aux_request = is_auxiliary_side_request(is_stream, false, messages.len());
    let gen_req = GenRequest {
        messages,
        raw_messages,
        raw_prompt: None,
        tools: None,
        tool_choice: None,
        stop,
        max_tokens,
        temperature,
        top_p,
        penalties: SamplingPenalties::default(),
        enable_thinking,
        reasoning_effort: None,
        think_leash: state.think_leash_default,
        thinking_answer_room: None,
        logprobs: false,
        top_logprobs: 0,
        is_aux_request,
        use_dflash: true,
        response_format: ollama_response_format(req.format.as_ref()),
        raw_response_format: ollama_raw_response_format(req.format.as_ref()),
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();
    tokio::task::spawn_blocking(move || {
        let _ = crate::sysmon::elevate_inference_qos();
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if !is_stream {
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    full_text.push_str(&chunk.text);
                    if chunk.finish_reason.is_some() {
                        finish_reason = chunk.finish_reason;
                    }
                    if chunk.prompt_tokens > 0 {
                        prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        completion_tokens = chunk.completion_tokens;
                    }
                }
                Err(err) => {
                    if is_context_overflow_error(&err) {
                        return ollama_context_overflow_response(format!("{err:#}"));
                    }
                    return ollama_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("{err:#}"),
                    );
                }
            }
        }

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let created_at = format_rfc3339_utc(unix_timestamp());
        let (thinking, body) = extract_thinking(&full_text, enable_thinking);
        let mut out = json!({
            "model": model_name,
            "created_at": created_at,
            "response": body,
            "done": true,
            "done_reason": finish_reason.unwrap_or_else(|| "stop".to_string()),
            "total_duration": elapsed_ns,
            "load_duration": 0,
            "prompt_eval_count": prompt_tokens,
            "prompt_eval_duration": 0,
            "eval_count": completion_tokens,
            "eval_duration": elapsed_ns,
        });
        if let Some(th) = thinking {
            out["thinking"] = Value::String(th);
        }
        return Json(out).into_response();
    }

    let first_peek = peek_first_chunk(&mut rx).await;
    if let FirstChunkPeek::Err(err) = first_peek {
        if is_context_overflow_error(&err) {
            return ollama_context_overflow_response(format!("{err:#}"));
        }
        return ollama_error_response(StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}"));
    }

    struct OllamaGenStreamState {
        rx: mpsc::UnboundedReceiver<Result<GenChunk>>,
        model: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
        t0: Instant,
        done: bool,
        queue: VecDeque<String>,
    }

    let mut init = OllamaGenStreamState {
        rx,
        model: model_name,
        prompt_tokens: 0,
        completion_tokens: 0,
        finish_reason: "stop".to_string(),
        t0,
        done: false,
        queue: VecDeque::new(),
    };
    match first_peek {
        FirstChunkPeek::Chunk(chunk) => {
            if parse_prefill_progress(&chunk).is_none() {
                if chunk.prompt_tokens > 0 {
                    init.prompt_tokens = chunk.prompt_tokens;
                }
                if chunk.completion_tokens > 0 {
                    init.completion_tokens = chunk.completion_tokens;
                }
                if let Some(fr) = chunk.finish_reason {
                    init.finish_reason = fr;
                }
                if !chunk.text.is_empty() {
                    let created_at = format_rfc3339_utc(unix_timestamp());
                    let mut line = json!({
                        "model": init.model,
                        "created_at": created_at,
                        "response": chunk.text,
                        "done": false,
                    })
                    .to_string();
                    line.push('\n');
                    init.queue.push_back(line);
                }
            }
        }
        FirstChunkPeek::Closed => {
            init.done = true;
            let elapsed_ns = init.t0.elapsed().as_nanos() as u64;
            let created_at = format_rfc3339_utc(unix_timestamp());
            let mut line = json!({
                "model": init.model,
                "created_at": created_at,
                "response": "",
                "done": true,
                "done_reason": init.finish_reason,
                "total_duration": elapsed_ns,
                "load_duration": 0,
                "prompt_eval_count": init.prompt_tokens,
                "prompt_eval_duration": 0,
                "eval_count": init.completion_tokens,
                "eval_duration": elapsed_ns,
            })
            .to_string();
            line.push('\n');
            init.queue.push_back(line);
        }
        FirstChunkPeek::Pending | FirstChunkPeek::Err(_) => {}
    }

    let ndjson = stream::unfold(init, |mut st| async move {
        if let Some(line) = st.queue.pop_front() {
            return Some((Ok::<String, Infallible>(line), st));
        }
        if st.done {
            return None;
        }
        loop {
            match st.rx.recv().await {
                Some(Ok(chunk)) => {
                    if parse_prefill_progress(&chunk).is_some() {
                        continue;
                    }
                    if chunk.prompt_tokens > 0 {
                        st.prompt_tokens = chunk.prompt_tokens;
                    }
                    if chunk.completion_tokens > 0 {
                        st.completion_tokens = chunk.completion_tokens;
                    }
                    if let Some(fr) = chunk.finish_reason {
                        st.finish_reason = fr;
                    }
                    if !chunk.text.is_empty() {
                        let created_at = format_rfc3339_utc(unix_timestamp());
                        let mut line = json!({
                            "model": st.model,
                            "created_at": created_at,
                            "response": chunk.text,
                            "done": false,
                        })
                        .to_string();
                        line.push('\n');
                        return Some((Ok::<String, Infallible>(line), st));
                    }
                }
                Some(Err(err)) => {
                    st.done = true;
                    let mut line = if is_context_overflow_error(&err) {
                        json!({
                            "error": format!("{err:#}"),
                            "type": "invalid_request_error",
                            "code": "context_length_exceeded",
                        })
                        .to_string()
                    } else {
                        json!({ "error": format!("{err:#}") }).to_string()
                    };
                    line.push('\n');
                    return Some((Ok::<String, Infallible>(line), st));
                }
                None => {
                    st.done = true;
                    let elapsed_ns = st.t0.elapsed().as_nanos() as u64;
                    let created_at = format_rfc3339_utc(unix_timestamp());
                    let mut line = json!({
                        "model": st.model,
                        "created_at": created_at,
                        "response": "",
                        "done": true,
                        "done_reason": st.finish_reason,
                        "total_duration": elapsed_ns,
                        "load_duration": 0,
                        "prompt_eval_count": st.prompt_tokens,
                        "prompt_eval_duration": 0,
                        "eval_count": st.completion_tokens,
                        "eval_duration": elapsed_ns,
                    })
                    .to_string();
                    line.push('\n');
                    return Some((Ok::<String, Infallible>(line), st));
                }
            }
        }
    });

    ndjson_stream_response(ndjson)
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        chunks: Vec<String>,
    }

    impl InferenceBackend for MockBackend {
        fn model_id(&self) -> &str {
            "LoyalAI/Pack-of-Pups"
        }

        fn generate_stream(
            &self,
            _req: GenRequest,
            tx: mpsc::UnboundedSender<Result<GenChunk>>,
        ) -> Result<()> {
            for (i, text) in self.chunks.iter().enumerate() {
                let _ = tx.send(Ok(GenChunk {
                    text: text.clone(),
                    finish_reason: None,
                    prompt_tokens: 42,
                    completion_tokens: i + 1,
                    tok_per_sec: 120.0,
                    token_logprobs: None,
                }));
            }
            let _ = tx.send(Ok(GenChunk {
                text: String::new(),
                finish_reason: Some("stop".to_string()),
                prompt_tokens: 42,
                completion_tokens: self.chunks.len(),
                tok_per_sec: 120.0,
                token_logprobs: None,
            }));
            Ok(())
        }
    }

    #[test]
    fn parse_single_qwen4_tool_call() {
        let raw = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n100\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse_qwen4_tool_calls(raw);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_pups_1");
        assert_eq!(calls[0].name, "read_file");
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, json!({"path": "src/main.rs", "limit": 100}));
    }

    #[test]
    fn parse_multiple_tool_calls_with_think_and_prose() {
        let raw = "<think>I should inspect both files first.</think>\nLet me check those files.\n<tool_call>\n<function=read_file>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=grep>\n<parameter=pattern>\nfn main\n</parameter>\n<parameter=case_sensitive>\ntrue\n</parameter>\n<parameter=globs>\n[\"*.rs\", \"*.toml\"]\n</parameter>\n</function>\n</tool_call>";
        let parsed = parse_assistant_output(raw, None, false);
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("I should inspect both files first.")
        );
        assert_eq!(parsed.content, "Let me check those files.");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].id, "call_pups_1");
        assert_eq!(parsed.tool_calls[0].name, "read_file");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
            json!({"path": "a.rs"})
        );
        assert_eq!(parsed.tool_calls[1].id, "call_pups_2");
        assert_eq!(parsed.tool_calls[1].name, "grep");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
            json!({"pattern": "fn main", "case_sensitive": true, "globs": ["*.rs", "*.toml"]})
        );
    }

    #[test]
    fn parse_multiline_code_parameter_preserves_indentation_and_special_chars() {
        let code = "def greet(name: str) -> str:\n    if len(name) < 3 and name != \"\":\n        return f\"Hi {name}!\"\n    return \"</parameter>\"\n";
        let raw = format!(
            "<tool_call>\n<function=write_file>\n<parameter=path>\nhello.py\n</parameter>\n<parameter=content>\n{code}\n</parameter>\n</function>\n</tool_call>"
        );
        let (content, calls) = parse_qwen4_tool_calls(&raw);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["path"], "hello.py");
        assert_eq!(args["content"], code);
    }

    #[test]
    fn parse_schema_aware_type_coercion_and_json_fallback() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_entry",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string" },
                        "count": { "type": "integer" },
                        "ratio": { "type": "number" },
                        "dry_run": { "type": "boolean" },
                        "meta": { "type": "object" }
                    }
                }
            }
        })];

        // `id` looks numeric ("12345") but schema says `string`, so it MUST stay a JSON string!
        let raw = "<tool_call>\n<function=edit_entry>\n<parameter=id>\n12345\n</parameter>\n<parameter=count>\n7\n</parameter>\n<parameter=ratio>\n0.25\n</parameter>\n<parameter=dry_run>\nfalse\n</parameter>\n<parameter=meta>\n{\"a\": 1, \"b\": [2, 3]}\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_qwen4_tool_calls_with_tools(raw, Some(&tools));
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(
            args,
            json!({
                "id": "12345",
                "count": 7,
                "ratio": 0.25,
                "dry_run": false,
                "meta": {"a": 1, "b": [2, 3]}
            })
        );

        // Standard JSON fallback inside `<tool_call>...</tool_call>`.
        let json_raw = "Calling tool:\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"San Francisco\", \"days\": 3}}\n</tool_call>";
        let (vis, jcalls) = parse_qwen4_tool_calls(json_raw);
        assert_eq!(vis, "Calling tool:");
        assert_eq!(jcalls.len(), 1);
        assert_eq!(jcalls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&jcalls[0].arguments).unwrap(),
            json!({"city": "San Francisco", "days": 3})
        );
    }

    #[tokio::test]
    async fn streaming_sse_emits_text_then_tool_calls_and_finish_reason() {
        // Deliberately split `<tool_call>` right across chunk boundaries (`<`, `tool_`, `call>`)!
        let backend = Arc::new(MockBackend {
            chunks: vec![
                "Let me read ".to_string(),
                "that file.<".to_string(),
                "tool_".to_string(),
                "call>\n<function=read>\n<parameter=path>\nfoo.py\n</parameter>\n<parameter=offset>\n10\n</parameter>\n</function>\n</tool_call>".to_string(),
                "\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>".to_string(),
            ],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let req_json = json!({
            "model": "LoyalAI/Pack-of-Pups",
            "stream": true,
            "stream_options": { "include_usage": true },
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "offset": { "type": "integer" }
                        }
                    }
                }
            }, {
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {
                        "type": "object",
                        "properties": { "command": { "type": "string" } }
                    }
                }
            }],
            "messages": [
                { "role": "user", "content": "Check foo.py and list files" }
            ]
        });
        let req: ChatCompletionsRequest = serde_json::from_value(req_json).unwrap();
        let resp = handle_chat_completions(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);

        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body_str = String::from_utf8(body_bytes.to_vec()).unwrap();

        let mut content_acc = String::new();
        let mut tool_calls_seen: Vec<Value> = Vec::new();
        let mut final_finish_reason: Option<String> = None;
        let mut saw_done = false;
        let mut saw_usage = false;

        for line in body_str.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                saw_done = true;
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            if chunk.get("usage").is_some() {
                saw_usage = true;
            }
            let choice = &chunk["choices"][0];
            if let Some(c) = choice["delta"]["content"].as_str() {
                content_acc.push_str(c);
            }
            if let Some(tcs) = choice["delta"]["tool_calls"].as_array() {
                tool_calls_seen.extend(tcs.iter().cloned());
            }
            if let Some(fr) = choice["finish_reason"].as_str() {
                final_finish_reason = Some(fr.to_string());
            }
        }

        assert!(saw_done, "SSE stream must terminate with [DONE]");
        assert!(saw_usage, "SSE stream must include usage when requested");
        assert_eq!(content_acc, "Let me read that file.");
        assert_eq!(final_finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(tool_calls_seen.len(), 2);

        assert_eq!(tool_calls_seen[0]["index"], 0);
        assert_eq!(tool_calls_seen[0]["type"], "function");
        assert!(tool_calls_seen[0]["id"].as_str().unwrap().starts_with("call_pups_"));
        assert_eq!(tool_calls_seen[0]["function"]["name"], "read");
        assert_eq!(
            serde_json::from_str::<Value>(
                tool_calls_seen[0]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"path": "foo.py", "offset": 10})
        );

        assert_eq!(tool_calls_seen[1]["index"], 1);
        assert_eq!(tool_calls_seen[1]["type"], "function");
        assert_ne!(tool_calls_seen[0]["id"], tool_calls_seen[1]["id"]);
        assert_eq!(tool_calls_seen[1]["function"]["name"], "bash");
        assert_eq!(
            serde_json::from_str::<Value>(
                tool_calls_seen[1]["function"]["arguments"].as_str().unwrap()
            )
            .unwrap(),
            json!({"command": "ls -la"})
        );
    }

    #[tokio::test]
    async fn non_streaming_tool_calls_and_no_tools_passthrough() {
        let backend = Arc::new(MockBackend {
            chunks: vec![
                "<think>Checking path</think>\n<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>".to_string(),
            ],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };
        let req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
                }
            }],
            "messages": [{ "role": "user", "content": "Read README.md" }]
        }))
        .unwrap();

        let resp = handle_chat_completions(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert!(body["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"],
            "Checking path"
        );
        let tc = &body["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "read");
        assert_eq!(
            serde_json::from_str::<Value>(tc["function"]["arguments"].as_str().unwrap()).unwrap(),
            json!({"path": "README.md"})
        );
    }

    #[tokio::test]
    async fn streaming_thinking_with_tools_and_gen_request_forwarding() {
        use std::sync::Mutex;

        struct CaptureBackend {
            chunks: Vec<String>,
            captured: Arc<Mutex<Option<GenRequest>>>,
        }

        impl InferenceBackend for CaptureBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }

            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured.lock().unwrap() = Some(req);
                for text in &self.chunks {
                    let _ = tx.send(Ok(GenChunk {
                        text: text.clone(),
                        finish_reason: None,
                        prompt_tokens: 20,
                        completion_tokens: 5,
                        tok_per_sec: 90.0,
                        token_logprobs: None,
                    }));
                }
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 20,
                    completion_tokens: 10,
                    tok_per_sec: 90.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(None));
        let backend = Arc::new(CaptureBackend {
            chunks: vec![
                "Let me think".to_string(),
                " carefully.</th".to_string(),
                "ink>\n<tool_call>\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>".to_string(),
            ],
            captured: Arc::clone(&captured),
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": true,
            "enable_thinking": true,
            "stop": ["<|im_end|>", "\nUser:"],
            "tool_choice": "auto",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": { "type": "object", "properties": { "command": { "type": "string" } } }
                }
            }],
            "messages": [
                { "role": "user", "content": "Run echo hi" },
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_prev",
                        "type": "function",
                        "function": { "name": "bash", "arguments": "{\"command\":\"pwd\"}" }
                    }]
                },
                { "role": "tool", "tool_call_id": "call_prev", "name": "bash", "content": "/tmp" }
            ]
        }))
        .unwrap();

        let resp = handle_chat_completions(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body_str = String::from_utf8(bytes.to_vec()).unwrap();

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tcs = Vec::new();
        let mut finish = None;
        for line in body_str.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            let ch = &chunk["choices"][0];
            if let Some(r) = ch["delta"]["reasoning_content"].as_str() {
                reasoning.push_str(r);
            }
            if let Some(c) = ch["delta"]["content"].as_str() {
                content.push_str(c);
            }
            if let Some(arr) = ch["delta"]["tool_calls"].as_array() {
                tcs.extend(arr.iter().cloned());
            }
            if let Some(fr) = ch["finish_reason"].as_str() {
                finish = Some(fr.to_string());
            }
        }

        assert_eq!(reasoning, "Let me think carefully.");
        assert_eq!(content, "");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0]["function"]["name"], "bash");
        assert_eq!(finish.as_deref(), Some("tool_calls"));

        let gen_req = captured.lock().unwrap().clone().unwrap();
        assert_eq!(gen_req.raw_messages.len(), 3);
        assert_eq!(gen_req.raw_messages[1]["tool_calls"][0]["id"], "call_prev");
        assert_eq!(gen_req.raw_messages[2]["role"], "tool");
        assert_eq!(gen_req.raw_messages[2]["tool_call_id"], "call_prev");
        assert_eq!(gen_req.stop, vec!["<|im_end|>", "\nUser:"]);
        assert!(gen_req.tools.is_some());
    }

    #[tokio::test]
    async fn streaming_without_tools_streams_immediately_without_buffering() {
        let backend = Arc::new(MockBackend {
            chunks: vec!["Hello ".to_string(), "<tool_call>".to_string(), " world".to_string()],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };
        let req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": true,
            "messages": [{ "role": "user", "content": "Say hi" }]
        }))
        .unwrap();

        let resp = handle_chat_completions(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body_str = String::from_utf8(bytes.to_vec()).unwrap();

        let mut deltas = Vec::new();
        let mut finish = None;
        for line in body_str.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            let ch = &chunk["choices"][0];
            if let Some(c) = ch["delta"]["content"].as_str() {
                deltas.push(c.to_string());
            }
            if let Some(fr) = ch["finish_reason"].as_str() {
                finish = Some(fr.to_string());
            }
        }
        assert_eq!(deltas, vec!["Hello ", "<tool_call>", " world"]);
        assert_eq!(finish.as_deref(), Some("stop"));
    }

    #[test]
    fn parse_qwen4_tool_calls_preserves_parameter_key_order() {
        let raw = "<tool_call>\n<function=edit>\n<parameter=path>\nlimiter.py\n</parameter>\n<parameter=oldText>\nfoo\n</parameter>\n<parameter=newText>\nbar\n</parameter>\n</function>\n</tool_call>";
        let (_content, calls) = parse_qwen4_tool_calls(raw);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments,
            r#"{"path":"limiter.py","oldText":"foo","newText":"bar"}"#,
            "JSON argument keys must preserve exact emission order for 100% multi-turn prefix cache reuse"
        );
    }

    #[tokio::test]
    async fn stuck_detector_trips_on_repeat_alternating_and_errors_and_enforces() {
        let cfg = StuckDetectorConfig::default();

        // 1. Repeat identical call (3x)
        let repeat_msgs = vec![
            json!({"role": "user", "content": "fix bug"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "ok"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a.py\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c3", "content": "ok"}),
        ];
        let trip = detect_stuck_loop(&repeat_msgs, &cfg).expect("expected repeat trip");
        assert_eq!(trip.kind, StuckTripKind::Repeat);
        assert_eq!(trip.tool, "read");
        assert_eq!(trip.count, 3);

        // 2. Auto-whitelisted poll/status tool must NOT trip
        let poll_msgs = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "p1", "type": "function", "function": {"name": "poll_job_status", "arguments": "{\"id\":1}"}}]}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "p2", "type": "function", "function": {"name": "poll_job_status", "arguments": "{\"id\":1}"}}]}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "p3", "type": "function", "function": {"name": "poll_job_status", "arguments": "{\"id\":1}"}}]}),
        ];
        assert!(detect_stuck_loop(&poll_msgs, &cfg).is_none());

        // 3. Alternating A-B-A-B-A-B (6 calls)
        let alt_msgs = vec![
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}},
                {"id": "2", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}},
                {"id": "3", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}},
                {"id": "4", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}},
                {"id": "5", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"a\"}"}},
                {"id": "6", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}}
            ]}),
        ];
        let alt_cfg = StuckDetectorConfig { repeat_limit: 99, ..StuckDetectorConfig::default() };
        let trip_alt = detect_stuck_loop(&alt_msgs, &alt_cfg).expect("expected alternating trip");
        assert_eq!(trip_alt.kind, StuckTripKind::Alternating);

        // 4. Consecutive identical tool errors (2x) + Enforce mode strips tools & increments /health
        let err_msgs = vec![
            json!({"role": "user", "content": "edit"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "e1", "type": "function", "function": {"name": "edit", "arguments": "{\"path\":\"x.py\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "e1", "content": "Error: oldText not found in x.py"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "e2", "type": "function", "function": {"name": "edit", "arguments": "{\"path\":\"x.py\",\"oldText\":\"b\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "e2", "content": "Error: oldText not found in x.py"}),
        ];
        let trip_err = detect_stuck_loop(&err_msgs, &cfg).expect("expected repeated error trip");
        assert_eq!(trip_err.kind, StuckTripKind::RepeatedError);
        assert_eq!(trip_err.tool, "edit");

        struct StuckCaptureBackend {
            chunks: Vec<String>,
            captured: Arc<std::sync::Mutex<Option<GenRequest>>>,
        }
        impl InferenceBackend for StuckCaptureBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured.lock().unwrap() = Some(req);
                for (i, text) in self.chunks.iter().enumerate() {
                    let _ = tx.send(Ok(GenChunk {
                        text: text.clone(),
                        finish_reason: None,
                        prompt_tokens: 10,
                        completion_tokens: i + 1,
                        tok_per_sec: 50.0,
                        token_logprobs: None,
                    }));
                }
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 10,
                    completion_tokens: self.chunks.len(),
                    tok_per_sec: 50.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let captured = Arc::new(std::sync::Mutex::new(None));
        let backend = Arc::new(StuckCaptureBackend {
            chunks: vec!["Diagnosed: oldText did not match.".to_string()],
            captured: Arc::clone(&captured),
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };
        let req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "tools": [{"type": "function", "function": {"name": "edit", "parameters": {"type": "object"}}}],
            "messages": err_msgs
        }))
        .unwrap();
        let resp = handle_chat_completions(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let seen_req = captured.lock().unwrap().take().unwrap();
        assert!(seen_req.tools.is_none(), "Enforce mode must disable tools on stuck trip");
        assert!(seen_req.messages.last().unwrap().1.contains("Tools are temporarily disabled"));

        let Json(health) = handle_health(State(state)).await;
        assert_eq!(health["stuck_detector"]["trips"], 1);
        assert_eq!(health["stuck_detector"]["error_trips"], 1);
    }

    #[tokio::test]
    async fn anthropic_messages_non_streaming_and_streaming_tool_use() {
        let backend = Arc::new(MockBackend {
            chunks: vec![
                "Let me inspect that file.\n<tool_call>\n<function=Read>\n<parameter=file_path>\n".to_string(),
                "src/main.rs\n</parameter>\n</function>\n</tool_call>".to_string(),
            ],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // 1. Non-streaming Anthropic `/v1/messages`
        let req_non_stream: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "system": [{"type": "text", "text": "You are Claude Code."}],
            "tools": [{
                "name": "Read",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": { "file_path": { "type": "string" } },
                    "required": ["file_path"]
                }
            }],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Read src/main.rs"}]}
            ],
            "stream": false
        }))
        .unwrap();

        let resp = handle_anthropic_messages(State(state.clone()), Json(req_non_stream)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert_eq!(body["stop_reason"], "tool_use");
        let blocks = body["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "Let me inspect that file.");
        assert_eq!(blocks[1]["type"], "tool_use");
        assert_eq!(blocks[1]["name"], "Read");
        assert_eq!(blocks[1]["input"]["file_path"], "src/main.rs");

        // 2. Streaming Anthropic `/v1/messages` SSE
        let req_stream: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "tools": [{
                "name": "Read",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": { "file_path": { "type": "string" } }
                }
            }],
            "messages": [
                {"role": "user", "content": "Read src/main.rs"}
            ],
            "stream": true
        }))
        .unwrap();

        let sse_resp = handle_anthropic_messages(State(state), Json(req_stream)).await;
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_text = String::from_utf8(sse_bytes.to_vec()).unwrap();
        assert!(sse_text.contains("event: message_start"), "SSE:\n{sse_text}");
        assert!(sse_text.contains("\"type\":\"text_delta\""), "SSE:\n{sse_text}");
        assert!(sse_text.contains("\"type\":\"tool_use\""), "SSE:\n{sse_text}");
        assert!(sse_text.contains("\"type\":\"input_json_delta\""), "SSE:\n{sse_text}");
        assert!(sse_text.contains("\"stop_reason\":\"tool_use\""), "SSE:\n{sse_text}");
        assert!(sse_text.contains("event: message_stop"), "SSE:\n{sse_text}");
    }

    #[test]
    fn sha256_matches_nist_test_vectors() {
        let to_hex = |d: [u8; 32]| -> String { ResultCacheKey(d).to_hex() };
        assert_eq!(
            to_hex(sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex(sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex(sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn result_cache_key_distinguishes_tools_response_format_thinking_and_endpoint() {
        let msgs = vec![json!({"role": "user", "content": "Hello"})];
        let base = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            false,
            None,
            None,
        );

        // Equivalent nested JSON objects with different key order MUST produce the identical key.
        let rf_a = json!({"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}}});
        let rf_b = json!({"json_schema": {"schema": {"properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "type": "object"}, "name": "out"}, "type": "json_schema"});
        let key_rf_a = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            false,
            None,
            Some(&rf_a),
        );
        let key_rf_b = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            false,
            None,
            Some(&rf_b),
        );
        assert_eq!(key_rf_a, key_rf_b);
        assert_ne!(base, key_rf_a);

        // Different response_format schema
        let rf_obj = json!({"type": "json_object"});
        let key_rf_obj = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            false,
            None,
            Some(&rf_obj),
        );
        assert_ne!(key_rf_a, key_rf_obj);

        // Different tools
        let tools_a = vec![json!({"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}})];
        let tools_b = vec![json!({"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}})];
        let key_tools_a = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            Some(&tools_a),
            None,
            &[],
            256,
            false,
            None,
            None,
        );
        let key_tools_b = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            Some(&tools_b),
            None,
            &[],
            256,
            false,
            None,
            None,
        );
        assert_ne!(base, key_tools_a);
        assert_ne!(key_tools_a, key_tools_b);

        // Different enable_thinking
        let key_thinking = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            true,
            None,
            None,
        );
        assert_ne!(base, key_thinking);

        // Different reasoning_effort levels
        let key_eff_low = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            true,
            Some("low"),
            None,
        );
        let key_eff_high = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            true,
            Some("high"),
            None,
        );
        assert_ne!(key_thinking, key_eff_low);
        assert_ne!(key_eff_low, key_eff_high);

        // Different endpoint tag
        let key_anthropic = compute_result_cache_key(
            "anthropic_messages",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            256,
            false,
            None,
            None,
        );
        assert_ne!(base, key_anthropic);

        // Different max_tokens / stop / tool_choice
        let key_max = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &[],
            512,
            false,
            None,
            None,
        );
        let key_stop = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            None,
            &["STOP".to_string()],
            256,
            false,
            None,
            None,
        );
        let tc = json!("required");
        let key_tc = compute_result_cache_key(
            "openai_chat",
            "LoyalAI/Pack-of-Pups",
            "LoyalAI/Pack-of-Pups",
            &msgs,
            None,
            Some(&tc),
            &[],
            256,
            false,
            None,
            None,
        );
        assert_ne!(base, key_max);
        assert_ne!(base, key_stop);
        assert_ne!(base, key_tc);
    }

    #[test]
    fn result_cache_lru_eviction_entries_bytes_and_oversized_rejection() {
        let mk_key = |tag: &str| ResultCacheKey(sha256(tag.as_bytes()));

        // 1. LRU eviction under max_entries cap (verifying touch promotes to MRU)
        let cache = ResultCache::new(ResultCacheConfig {
            enabled: true,
            max_entries: 2,
            max_bytes: 1024,
            max_value_bytes: 512,
        });
        let k1 = mk_key("k1");
        let k2 = mk_key("k2");
        let k3 = mk_key("k3");

        assert!(cache.insert(k1, b"aaaa".to_vec()));
        assert!(cache.insert(k2, b"bbbb".to_vec()));
        // Touch k1 so k2 becomes the LRU entry
        assert_eq!(cache.get(k1).as_deref(), Some(&b"aaaa"[..]));
        // Inserting k3 must evict k2 (not k1)
        assert!(cache.insert(k3, b"cccc".to_vec()));
        assert_eq!(cache.get(k1).as_deref(), Some(&b"aaaa"[..]));
        assert_eq!(cache.get(k3).as_deref(), Some(&b"cccc"[..]));
        assert!(cache.get(k2).is_none());

        let st = cache.stats();
        assert!(st.enabled);
        assert_eq!(st.entries, 2);
        assert_eq!(st.bytes, 8);
        assert_eq!(st.evictions, 1);
        assert_eq!(st.hits, 3);
        assert_eq!(st.misses, 1);
        assert_eq!(st.max_entries, 2);
        assert_eq!(st.max_bytes, 1024);

        // 2. LRU eviction under max_bytes cap + oversized value rejection
        let byte_cache = ResultCache::new(ResultCacheConfig {
            enabled: true,
            max_entries: 16,
            max_bytes: 10,
            max_value_bytes: 8,
        });
        let b1 = mk_key("b1");
        let b2 = mk_key("b2");
        let b3 = mk_key("b3");
        let b_big = mk_key("b_big");

        assert!(byte_cache.insert(b1, vec![1u8; 5]));
        assert!(byte_cache.insert(b2, vec![2u8; 5]));
        assert_eq!(byte_cache.stats().bytes, 10);
        assert_eq!(byte_cache.stats().entries, 2);

        // Oversized (> max_value_bytes = 8) MUST be rejected cleanly without evicting b1/b2
        assert!(!byte_cache.insert(b_big, vec![9u8; 9]));
        assert_eq!(byte_cache.stats().entries, 2);
        assert_eq!(byte_cache.stats().bytes, 10);
        assert_eq!(byte_cache.stats().evictions, 0);

        // Touch b1 so b2 is LRU; inserting 6 bytes requires evicting b2 (leaving 5+6=11 > 10),
        // so BOTH b2 and b1 must be evicted to fit 6 bytes? Wait: 5 + 6 = 11 > 10 -> evicts b2 (rem 5),
        // still 5 + 6 = 11 > 10 -> evicts b1 (rem 0), then inserts 6 bytes!
        assert!(byte_cache.get(b1).is_some());
        assert!(byte_cache.insert(b3, vec![3u8; 6]));
        assert_eq!(byte_cache.stats().entries, 1);
        assert_eq!(byte_cache.stats().bytes, 6);
        assert_eq!(byte_cache.stats().evictions, 2);
        assert!(byte_cache.get(b1).is_none());
        assert!(byte_cache.get(b2).is_none());
        assert_eq!(byte_cache.get(b3).as_deref(), Some(&[3u8; 6][..]));
    }

    #[tokio::test]
    async fn result_cache_openai_hit_miss_byte_identical_replay_and_bypass_rules() {
        struct CountingBackend {
            calls: Arc<AtomicU64>,
            fail_next: Arc<std::sync::atomic::AtomicBool>,
        }

        impl InferenceBackend for CountingBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }

            fn generate_stream(
                &self,
                _req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                if self.fail_next.swap(false, Ordering::SeqCst) {
                    anyhow::bail!("simulated backend failure");
                }
                let _ = tx.send(Ok(GenChunk {
                    text: format!("answer-{n}"),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 12,
                    completion_tokens: 3,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let calls = Arc::new(AtomicU64::new(0));
        let fail_next = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let backend = Arc::new(CountingBackend {
            calls: Arc::clone(&calls),
            fail_next: Arc::clone(&fail_next),
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig {
                enabled: true,
                max_entries: 16,
                max_bytes: 1024 * 1024,
                max_value_bytes: 256 * 1024,
            })),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let base_json = json!({
            "stream": false,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        });

        // 1. First greedy request: cache MISS, calls backend once
        let req1: ChatCompletionsRequest = serde_json::from_value(base_json.clone()).unwrap();
        let resp1 = handle_chat_completions(State(state.clone()), Json(req1)).await;
        assert_eq!(resp1.status(), StatusCode::OK);
        let bytes1 = axum::body::to_bytes(resp1.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // 2. Identical greedy request: cache HIT, byte-identical replay, backend NOT called again
        let req2: ChatCompletionsRequest = serde_json::from_value(base_json.clone()).unwrap();
        let resp2 = handle_chat_completions(State(state.clone()), Json(req2)).await;
        assert_eq!(resp2.status(), StatusCode::OK);
        let bytes2 = axum::body::to_bytes(resp2.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(bytes1, bytes2, "Cached replay must be byte-for-byte identical");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let Json(stats_after_hit) = handle_result_cache_stats(State(state.clone())).await;
        assert!(stats_after_hit.enabled);
        assert_eq!(stats_after_hit.hits, 1);
        assert_eq!(stats_after_hit.misses, 1);
        assert_eq!(stats_after_hit.entries, 1);
        assert_eq!(stats_after_hit.bytes, bytes1.len());

        // 3. Non-greedy (temperature > 0.0) MUST strictly bypass cache (neither hit nor miss)
        let req_temp: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "temperature": 0.7,
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .unwrap();
        let resp_temp = handle_chat_completions(State(state.clone()), Json(req_temp)).await;
        assert_eq!(resp_temp.status(), StatusCode::OK);
        let body_temp: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp_temp.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(body_temp["choices"][0]["message"]["content"], "answer-2");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let Json(stats_after_temp) = handle_result_cache_stats(State(state.clone())).await;
        assert_eq!(stats_after_temp.hits, 1);
        assert_eq!(stats_after_temp.misses, 1);

        // 4. Non-empty `cache_salt` MUST strictly bypass cache
        let req_salt: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "temperature": 0.0,
            "cache_salt": "fresh-run-1",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .unwrap();
        let resp_salt = handle_chat_completions(State(state.clone()), Json(req_salt)).await;
        assert_eq!(resp_salt.status(), StatusCode::OK);
        let body_salt: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp_salt.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(body_salt["choices"][0]["message"]["content"], "answer-3");
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        let Json(stats_after_salt) = handle_result_cache_stats(State(state.clone())).await;
        assert_eq!(stats_after_salt.hits, 1);
        assert_eq!(stats_after_salt.misses, 1);

        // 5. Empty `cache_salt: ""` is treated as unset and hits the cached entry
        let req_empty_salt: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "temperature": 0.0,
            "cache_salt": "",
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .unwrap();
        let resp_empty_salt =
            handle_chat_completions(State(state.clone()), Json(req_empty_salt)).await;
        let bytes_empty_salt = axum::body::to_bytes(resp_empty_salt.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(bytes_empty_salt, bytes1);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // 6. Streaming request (`stream: true`) MUST bypass cache
        let req_stream: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": true,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "What is 2+2?"}]
        }))
        .unwrap();
        let resp_stream = handle_chat_completions(State(state.clone()), Json(req_stream)).await;
        assert_eq!(resp_stream.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(resp_stream.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4);

        // 7. Backend error MUST NOT be cached; retry succeeds and caches cleanly
        fail_next.store(true, Ordering::SeqCst);
        let err_json = json!({
            "stream": false,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Flaky prompt"}]
        });
        let req_err: ChatCompletionsRequest = serde_json::from_value(err_json.clone()).unwrap();
        let resp_err = handle_chat_completions(State(state.clone()), Json(req_err)).await;
        assert_eq!(resp_err.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(state.result_cache.stats().entries, 1);

        let req_retry: ChatCompletionsRequest = serde_json::from_value(err_json).unwrap();
        let resp_retry = handle_chat_completions(State(state.clone()), Json(req_retry)).await;
        assert_eq!(resp_retry.status(), StatusCode::OK);
        assert_eq!(state.result_cache.stats().entries, 2);
    }

    #[tokio::test]
    async fn result_cache_anthropic_replay_and_salt_bypass_and_disabled_default() {
        struct CountingAnthropicBackend {
            calls: Arc<AtomicU64>,
        }

        impl InferenceBackend for CountingAnthropicBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }

            fn generate_stream(
                &self,
                _req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
                let _ = tx.send(Ok(GenChunk {
                    text: format!("anth-{n}"),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 10,
                    completion_tokens: 2,
                    tok_per_sec: 80.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        // Default config MUST have result cache disabled (opt-in)
        assert!(!ResultCacheConfig::default().enabled);

        // Strict fail-closed predicate checks
        assert!(is_result_cache_eligible(true, false, 0.0, None));
        assert!(is_result_cache_eligible(true, false, 0.0, Some("")));
        assert!(!is_result_cache_eligible(false, false, 0.0, None));
        assert!(!is_result_cache_eligible(true, true, 0.0, None));
        assert!(!is_result_cache_eligible(true, false, 0.01, None));
        assert!(!is_result_cache_eligible(true, false, -0.1, None));
        assert!(!is_result_cache_eligible(true, false, f32::NAN, None));
        assert!(!is_result_cache_eligible(true, false, 0.0, Some("salt")));

        let calls = Arc::new(AtomicU64::new(0));
        let backend = Arc::new(CountingAnthropicBackend {
            calls: Arc::clone(&calls),
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig {
                enabled: true,
                max_entries: 8,
                max_bytes: 1024 * 1024,
                max_value_bytes: 256 * 1024,
            })),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let anth_payload = json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": false,
            "messages": [{"role": "user", "content": "Say hi"}]
        });

        let r1 = handle_anthropic_messages(
            State(state.clone()),
            Json(serde_json::from_value(anth_payload.clone()).unwrap()),
        )
        .await;
        let b1 = axum::body::to_bytes(r1.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Identical Anthropic request -> byte-identical replay
        let r2 = handle_anthropic_messages(
            State(state.clone()),
            Json(serde_json::from_value(anth_payload.clone()).unwrap()),
        )
        .await;
        let b2 = axum::body::to_bytes(r2.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(b1, b2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // cache_salt bypass on Anthropic
        let mut salted = anth_payload;
        salted["cache_salt"] = json!("bypass-me");
        let r3 = handle_anthropic_messages(
            State(state.clone()),
            Json(serde_json::from_value(salted).unwrap()),
        )
        .await;
        let b3 = axum::body::to_bytes(r3.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_ne!(b1, b3);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Same message on OpenAI endpoint MUST NOT collide with Anthropic cached entry
        let oai_req: ChatCompletionsRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": false,
            "messages": [{"role": "user", "content": "Say hi"}]
        }))
        .unwrap();
        let r_oai = handle_chat_completions(State(state.clone()), Json(oai_req)).await;
        assert_eq!(r_oai.status(), StatusCode::OK);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        let stats = state.result_cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.entries, 2);
    }

    #[tokio::test]
    async fn ollama_version_tags_chat_and_generate_endpoints() {
        let backend = Arc::new(MockBackend {
            chunks: vec![
                "Let me ".to_string(),
                "think.</think>Hello ".to_string(),
                "world!".to_string(),
            ],
        });
        let state = ServerState {
            backend: backend.clone(),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // 1. GET /api/version
        let Json(ver) = handle_ollama_version().await;
        assert!(ver["version"].as_str().unwrap().contains("pewter"));

        // 2. GET /api/tags
        let Json(tags) = handle_ollama_tags(State(state.clone())).await;
        assert_eq!(tags["models"][0]["name"], "LoyalAI/Pack-of-Pups");
        assert_eq!(tags["models"][0]["modified_at"], "2023-11-14T22:13:20Z");

        // 3. POST /api/chat (non-streaming + thinking)
        let chat_req: OllamaChatRequest = serde_json::from_value(json!({
            "model": "LoyalAI/Pack-of-Pups",
            "stream": false,
            "think": true,
            "messages": [{"role": "user", "content": "Hi"}]
        }))
        .unwrap();
        let resp = handle_ollama_chat(State(state.clone()), Json(chat_req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["done"], true);
        assert_eq!(v["message"]["role"], "assistant");
        assert_eq!(v["message"]["content"], "Hello world!");
        assert_eq!(v["message"]["thinking"], "Let me think.");
        assert_eq!(v["prompt_eval_count"], 42);
        assert_eq!(v["eval_count"], 3);

        // 4. POST /api/chat (streaming NDJSON default)
        let stream_req: OllamaChatRequest = serde_json::from_value(json!({
            "model": "LoyalAI/Pack-of-Pups",
            "think": true,
            "messages": [{"role": "user", "content": "Hi"}]
        }))
        .unwrap();
        let resp_s = handle_ollama_chat(State(state.clone()), Json(stream_req)).await;
        assert_eq!(resp_s.status(), StatusCode::OK);
        assert_eq!(
            resp_s
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .unwrap(),
            "application/x-ndjson"
        );
        let raw_s = axum::body::to_bytes(resp_s.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let lines: Vec<Value> = String::from_utf8(raw_s.to_vec())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();
        assert!(lines.len() >= 3);
        assert_eq!(lines.last().unwrap()["done"], true);
        let mut combined_content = String::new();
        let mut combined_thinking = String::new();
        for l in &lines {
            if let Some(c) = l["message"]["content"].as_str() {
                combined_content.push_str(c);
            }
            if let Some(t) = l["message"]["thinking"].as_str() {
                combined_thinking.push_str(t);
            }
        }
        assert_eq!(combined_content, "Hello world!");
        assert_eq!(combined_thinking, "Let me think.");

        // 5. POST /api/generate (streaming NDJSON)
        let gen_backend = Arc::new(MockBackend {
            chunks: vec!["4".to_string(), "2".to_string()],
        });
        let gen_state = ServerState {
            backend: gen_backend,
            ..state.clone()
        };
        let gen_req: OllamaGenerateRequest = serde_json::from_value(json!({
            "prompt": "Answer?",
            "system": "Be concise."
        }))
        .unwrap();
        let resp_g = handle_ollama_generate(State(gen_state), Json(gen_req)).await;
        assert_eq!(resp_g.status(), StatusCode::OK);
        let raw_g = axum::body::to_bytes(resp_g.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let glines: Vec<Value> = String::from_utf8(raw_g.to_vec())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .collect();
        assert_eq!(glines.len(), 3);
        assert_eq!(glines[0]["response"], "4");
        assert_eq!(glines[1]["response"], "2");
        assert_eq!(glines[2]["done"], true);
    }

    #[tokio::test]
    async fn truncated_tool_call_length_guard_demotes_and_preserves_length_stop_reasons() {
        struct LengthBackend {
            chunks: Vec<String>,
        }
        impl InferenceBackend for LengthBackend {
            fn model_id(&self) -> &str {
                "FermionResearch/Neutrino-2"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                for (i, text) in self.chunks.iter().enumerate() {
                    let _ = tx.send(Ok(GenChunk {
                        text: text.clone(),
                        finish_reason: None,
                        prompt_tokens: 30,
                        completion_tokens: i + 1,
                        tok_per_sec: 100.0,
                        token_logprobs: None,
                    }));
                }
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("length".to_string()),
                    prompt_tokens: 30,
                    completion_tokens: self.chunks.len(),
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        // 1. Direct parser check: unclosed `<tool_call>` with `</function>` is demoted on `length`
        let unclosed_xml = "Working...\n<tool_call>\n<function=write_file>\n<parameter=path>\na.rs\n</parameter>\n</function>";
        let parsed_len = parse_assistant_output_with_finish(unclosed_xml, None, false, Some("length"));
        assert!(parsed_len.tool_calls.is_empty());
        assert!(parsed_len.content.contains("<tool_call>"));

        // 2. Closed `<tool_call>` with truncated / non-object JSON arguments is demoted on `length`
        let bad_json_args = r#"<tool_call>{"name":"write_file","arguments":"{\"path\":\"a.rs\""}</tool_call>"#;
        let parsed_bad = parse_assistant_output_with_finish(bad_json_args, None, false, Some("length"));
        assert!(parsed_bad.tool_calls.is_empty());
        assert!(parsed_bad.content.contains("write_file"));

        let backend = Arc::new(LengthBackend {
            chunks: vec![
                "Writing file...\n<tool_call>\n<function=write_file>\n<parameter=path>\n".to_string(),
                "src/lib.rs\n</parameter>\n<parameter=content>\nfn main() {".to_string(),
            ],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let tools_oai = json!([{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": { "type": "object", "properties": { "path": {"type": "string"}, "content": {"type": "string"} } }
            }
        }]);

        // OpenAI non-streaming: demoted to content, finish_reason == "length"
        let oai_req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "tools": tools_oai,
            "messages": [{"role": "user", "content": "Write lib.rs"}]
        }))
        .unwrap();
        let resp = handle_chat_completions(State(state.clone()), Json(oai_req)).await;
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert!(body["choices"][0]["message"]["tool_calls"].is_null());
        assert!(
            body["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .contains("<tool_call>")
        );

        // OpenAI streaming SSE: proxy-safe headers + demoted content + finish_reason == "length"
        let oai_stream_req: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": true,
            "tools": tools_oai,
            "messages": [{"role": "user", "content": "Write lib.rs"}]
        }))
        .unwrap();
        let sse_resp = handle_chat_completions(State(state.clone()), Json(oai_stream_req)).await;
        assert_eq!(
            sse_resp.headers().get("x-accel-buffering").unwrap(),
            "no"
        );
        assert_eq!(
            sse_resp
                .headers()
                .get(axum::http::header::CACHE_CONTROL)
                .unwrap(),
            "no-cache, no-transform"
        );
        let sse_text = String::from_utf8(
            axum::body::to_bytes(sse_resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(sse_text.contains("\"finish_reason\":\"length\""), "SSE:\n{sse_text}");
        assert!(!sse_text.contains("\"tool_calls\""), "SSE:\n{sse_text}");

        // Anthropic non-streaming & streaming: stop_reason == "max_tokens" + proxy-safe headers
        let anth_tools = json!([{
            "name": "write_file",
            "input_schema": { "type": "object", "properties": { "path": {"type": "string"} } }
        }]);
        let anth_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "stream": false,
            "max_tokens": 64,
            "tools": anth_tools,
            "messages": [{"role": "user", "content": "Write lib.rs"}]
        }))
        .unwrap();
        let anth_resp = handle_anthropic_messages(State(state.clone()), Json(anth_req)).await;
        let anth_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(anth_resp.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(anth_body["stop_reason"], "max_tokens");
        assert!(
            anth_body["content"]
                .as_array()
                .unwrap()
                .iter()
                .all(|b| b["type"] != "tool_use")
        );

        let anth_stream_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "stream": true,
            "max_tokens": 64,
            "tools": anth_tools,
            "messages": [{"role": "user", "content": "Write lib.rs"}]
        }))
        .unwrap();
        let anth_sse = handle_anthropic_messages(State(state.clone()), Json(anth_stream_req)).await;
        assert_eq!(anth_sse.headers().get("x-accel-buffering").unwrap(), "no");
        assert_eq!(
            anth_sse
                .headers()
                .get(axum::http::header::CACHE_CONTROL)
                .unwrap(),
            "no-cache, no-transform"
        );
        let anth_sse_str = String::from_utf8(
            axum::body::to_bytes(anth_sse.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(
            anth_sse_str.contains("\"stop_reason\":\"max_tokens\""),
            "Anthropic SSE:\n{anth_sse_str}"
        );
        assert!(!anth_sse_str.contains("\"type\":\"tool_use\""), "Anthropic SSE:\n{anth_sse_str}");

        // Ollama non-streaming: done_reason == "length" and no broken tool_calls
        let ollama_req: OllamaChatRequest = serde_json::from_value(json!({
            "stream": false,
            "tools": tools_oai,
            "messages": [{"role": "user", "content": "Write lib.rs"}]
        }))
        .unwrap();
        let ollama_resp = handle_ollama_chat(State(state), Json(ollama_req)).await;
        let ollama_body: Value = serde_json::from_slice(
            &axum::body::to_bytes(ollama_resp.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(ollama_body["done_reason"], "length");
        assert!(ollama_body["message"]["tool_calls"].is_null());
    }

    #[tokio::test]
    async fn reasoning_effort_and_aux_side_request_forwarding_and_cache_keys() {
        struct CaptureBackend {
            captured: Arc<std::sync::Mutex<Option<GenRequest>>>,
        }
        impl InferenceBackend for CaptureBackend {
            fn model_id(&self) -> &str {
                "FermionResearch/Neutrino-2"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured.lock().unwrap() = Some(req);
                let _ = tx.send(Ok(GenChunk {
                    text: "ok".to_string(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 10,
                    completion_tokens: 1,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        // Helper mapping checks
        assert_eq!(normalize_reasoning_effort(Some("NONE")), Some("none".into()));
        assert_eq!(normalize_reasoning_effort(Some("low")), Some("low".into()));
        assert_eq!(normalize_reasoning_effort(Some("medium")), Some("medium".into()));
        assert_eq!(normalize_reasoning_effort(Some("high")), Some("high".into()));
        assert_eq!(normalize_reasoning_effort(Some("xhigh")), Some("xhigh".into()));
        assert_eq!(normalize_reasoning_effort(Some("invalid")), None);

        assert_eq!(
            anthropic_thinking_to_reasoning_effort(Some("enabled"), None, Some(1024), None, None),
            (true, Some("low".into()))
        );
        assert_eq!(
            anthropic_thinking_to_reasoning_effort(Some("enabled"), None, Some(4096), None, None),
            (true, Some("medium".into()))
        );
        assert_eq!(
            anthropic_thinking_to_reasoning_effort(Some("enabled"), None, Some(12000), None, None),
            (true, Some("high".into()))
        );
        assert_eq!(
            anthropic_thinking_to_reasoning_effort(Some("enabled"), None, Some(32000), None, None),
            (true, Some("xhigh".into()))
        );
        assert_eq!(
            anthropic_thinking_to_reasoning_effort(Some("disabled"), None, None, None, None),
            (false, Some("none".into()))
        );

        // Auxiliary side-request predicate checks
        assert!(is_auxiliary_side_request(false, false, 1));
        assert!(is_auxiliary_side_request(false, false, 2));
        assert!(!is_auxiliary_side_request(true, false, 1));
        assert!(!is_auxiliary_side_request(false, true, 1));
        assert!(!is_auxiliary_side_request(false, false, 3));

        // Cache keys differentiate all 5 reasoning_effort levels
        let msgs = vec![json!({"role": "user", "content": "Solve"})];
        let keys: Vec<ResultCacheKey> = ["none", "low", "medium", "high", "xhigh"]
            .iter()
            .map(|eff| {
                compute_result_cache_key(
                    "openai_chat",
                    "FermionResearch/Neutrino-2",
                    "FermionResearch/Neutrino-2",
                    &msgs,
                    None,
                    None,
                    &[],
                    512,
                    *eff != "none",
                    Some(eff),
                    None,
                )
            })
            .collect();
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i], keys[j]);
            }
        }

        let captured = Arc::new(std::sync::Mutex::new(None));
        let state = ServerState {
            backend: Arc::new(CaptureBackend {
                captured: Arc::clone(&captured),
            }),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // OpenAI side-check with reasoning_effort="high"
        let req_oai: ChatCompletionsRequest = serde_json::from_value(json!({
            "stream": false,
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "Summarize title"}]
        }))
        .unwrap();
        let _ = handle_chat_completions(State(state.clone()), Json(req_oai)).await;
        let seen = captured.lock().unwrap().take().unwrap();
        assert_eq!(seen.reasoning_effort.as_deref(), Some("high"));
        assert!(seen.enable_thinking);
        assert!(seen.is_aux_request);

        // Anthropic main agent request with thinking budget + tools + stream=true -> NOT aux
        let req_anth: AnthropicMessagesRequest = serde_json::from_value(json!({
            "stream": true,
            "max_tokens": 512,
            "thinking": {"type": "enabled", "budget_tokens": 20000},
            "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Run tests"}]
        }))
        .unwrap();
        let _ = handle_anthropic_messages(State(state), Json(req_anth)).await;
        let seen_anth = captured.lock().unwrap().take().unwrap();
        assert_eq!(seen_anth.reasoning_effort.as_deref(), Some("xhigh"));
        assert!(seen_anth.enable_thinking);
        assert!(!seen_anth.is_aux_request);
    }

    #[tokio::test]
    async fn context_overflow_returns_structured_400_across_all_endpoints() {
        struct OverflowBackend;
        impl InferenceBackend for OverflowBackend {
            fn model_id(&self) -> &str {
                "FermionResearch/Neutrino-2"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                anyhow::bail!("Prompt length 40000 exceeds active context window 32768")
            }
        }

        // Helper matcher coverage
        assert!(is_context_overflow_error(&anyhow::anyhow!(
            "Prompt length 40000 exceeds active context window 32768"
        )));
        assert!(is_context_overflow_error(&anyhow::anyhow!(
            "context_length exceeded"
        )));
        assert!(is_context_overflow_error(&anyhow::anyhow!(
            "Prompt length 40000 exceeds max_seq (32768)"
        )));
        assert!(is_context_overflow_error(&anyhow::anyhow!(
            "Prompt length 40000 exceeds Neutrino-2 max_seq 32768"
        )));
        assert!(!is_context_overflow_error(&anyhow::anyhow!(
            "GGUF data_start exceeds file size"
        )));

        let state = ServerState {
            backend: Arc::new(OverflowBackend),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // 1. OpenAI non-streaming & streaming -> HTTP 400 + invalid_request_error + context_length_exceeded
        for stream in [false, true] {
            let req: ChatCompletionsRequest = serde_json::from_value(json!({
                "stream": stream,
                "messages": [{"role": "user", "content": "Huge prompt"}]
            }))
            .unwrap();
            let resp = handle_chat_completions(State(state.clone()), Json(req)).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let body: Value = serde_json::from_slice(
                &axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap(),
            )
            .unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(body["error"]["code"], "context_length_exceeded");
        }

        // 2. Anthropic non-streaming & streaming -> HTTP 400 + invalid_request_error + context_length_exceeded
        for stream in [false, true] {
            let req: AnthropicMessagesRequest = serde_json::from_value(json!({
                "stream": stream,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Huge prompt"}]
            }))
            .unwrap();
            let resp = handle_anthropic_messages(State(state.clone()), Json(req)).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let body: Value = serde_json::from_slice(
                &axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap(),
            )
            .unwrap();
            assert_eq!(body["type"], "error");
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(body["error"]["code"], "context_length_exceeded");
        }

        // 3. Ollama chat & generate (non-streaming & streaming) -> HTTP 400 + context_length_exceeded
        for stream in [false, true] {
            let req: OllamaChatRequest = serde_json::from_value(json!({
                "stream": stream,
                "messages": [{"role": "user", "content": "Huge prompt"}]
            }))
            .unwrap();
            let resp = handle_ollama_chat(State(state.clone()), Json(req)).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let body: Value = serde_json::from_slice(
                &axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap(),
            )
            .unwrap();
            assert_eq!(body["type"], "invalid_request_error");
            assert_eq!(body["code"], "context_length_exceeded");

            let greq: OllamaGenerateRequest = serde_json::from_value(json!({
                "stream": stream,
                "prompt": "Huge prompt"
            }))
            .unwrap();
            let gresp = handle_ollama_generate(State(state.clone()), Json(greq)).await;
            assert_eq!(gresp.status(), StatusCode::BAD_REQUEST);
            let gbody: Value = serde_json::from_slice(
                &axum::body::to_bytes(gresp.into_body(), 1024 * 1024).await.unwrap(),
            )
            .unwrap();
            assert_eq!(gbody["type"], "invalid_request_error");
            assert_eq!(gbody["code"], "context_length_exceeded");
        }
    }

    #[test]
    fn generated_turns_cache_canonicalizes_and_evicts_lru() {
        let cache = GeneratedTurnsCache::new(2);
        assert!(cache.is_empty());

        // Rejects empty text or empty tokens
        assert!(!cache.insert("   ", vec![1, 2]));
        assert!(!cache.insert("hello", vec![]));

        // Insert two turns; CRLF / outer whitespace canonicalizes cleanly on lookup
        assert!(cache.insert("Line 1\r\nLine 2  ", vec![10, 20, 30]));
        assert!(cache.insert("Second reply", vec![40, 50]));
        assert_eq!(cache.len(), 2);

        // Touch first entry (promotes to MRU, makes "Second reply" LRU)
        assert_eq!(cache.get("  Line 1\nLine 2\n"), Some(vec![10, 20, 30]));
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 0);

        // Insert third entry -> evicts "Second reply", keeps "Line 1\nLine 2"
        assert!(cache.insert("Third reply", vec![60, 70]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evictions(), 1);
        assert_eq!(cache.get("Line 1\nLine 2"), Some(vec![10, 20, 30]));
        assert_eq!(cache.get("Third reply"), Some(vec![60, 70]));
        assert_eq!(cache.get("Second reply"), None);
        assert_eq!(cache.hits(), 3);
        assert_eq!(cache.misses(), 1);

        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn compute_token_logprob_exact_log_softmax_and_topk() {
        let logits = [1.0f32, 3.0, 2.0, 0.0];
        let vocab = ["a", "b", "c", "d"];
        let lp = compute_token_logprob(&logits, 1, 3, |id| vocab[id as usize].to_string());
        assert_eq!(lp.token, "b");
        assert_eq!(lp.bytes, b"b");
        let denom = (1.0f64.exp() + 3.0f64.exp() + 2.0f64.exp() + 0.0f64.exp()).ln();
        let expected_b = (3.0f64 - denom) as f32;
        assert!((lp.logprob - expected_b).abs() < 1e-5);
        assert_eq!(lp.top_logprobs.len(), 3);
        assert_eq!(lp.top_logprobs[0].token, "b");
        assert_eq!(lp.top_logprobs[1].token, "c");
        assert_eq!(lp.top_logprobs[2].token, "a");
        assert!(lp.top_logprobs[0].logprob > lp.top_logprobs[1].logprob);
        assert!(lp.top_logprobs[1].logprob > lp.top_logprobs[2].logprob);
    }

    #[tokio::test]
    async fn openai_chat_logprobs_and_top_logprobs_non_streaming_and_streaming() {
        struct LogprobBackend;
        impl InferenceBackend for LogprobBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                assert!(req.logprobs);
                assert_eq!(req.top_logprobs, 2);
                let lp = compute_token_logprob(&[0.5, 2.5, 1.5], 1, req.top_logprobs, |id| {
                    ["No", "Yes", "Maybe"][id as usize].to_string()
                });
                let _ = tx.send(Ok(GenChunk {
                    text: "Yes".to_string(),
                    finish_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 1,
                    tok_per_sec: 50.0,
                    token_logprobs: Some(vec![lp]),
                }));
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 4,
                    completion_tokens: 1,
                    tok_per_sec: 50.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let state = ServerState {
            backend: Arc::new(LogprobBackend),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // Reject top_logprobs > 20 with HTTP 400.
        let bad_req: ChatCompletionsRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 25
        }))
        .unwrap();
        let bad_resp = handle_chat_completions(State(state.clone()), Json(bad_req)).await;
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        // Non-streaming returns OpenAI choices[0].logprobs.content.
        let req: ChatCompletionsRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Is 2+2=4?"}],
            "logprobs": true,
            "top_logprobs": 2,
            "stream": false
        }))
        .unwrap();
        let resp = handle_chat_completions(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let content = body["choices"][0]["logprobs"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["token"], "Yes");
        assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 2);

        // Streaming SSE emits choices[0].logprobs.content inline on the token delta.
        let sreq: ChatCompletionsRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "Is 2+2=4?"}],
            "logprobs": true,
            "top_logprobs": 2,
            "stream": true
        }))
        .unwrap();
        let sresp = handle_chat_completions(State(state), Json(sreq)).await;
        assert_eq!(sresp.status(), StatusCode::OK);
        let sbytes = axum::body::to_bytes(sresp.into_body(), 1024 * 1024).await.unwrap();
        let sse = String::from_utf8_lossy(&sbytes);
        assert!(sse.contains("\"logprobs\":{\"content\":[{\"token\":\"Yes\""));
    }

    #[tokio::test]
    async fn openai_completions_and_fim_suffix_endpoint() {
        struct FimCaptureBackend;
        impl InferenceBackend for FimCaptureBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                let raw = req.raw_prompt.expect("raw_prompt must be set on /v1/completions");
                assert!(raw.contains("<|fim_prefix|>fn add(a: i32, b: i32) -> i32 {\n"));
                assert!(raw.contains("<|fim_suffix|>\n}<|fim_middle|>"));
                let _ = tx.send(Ok(GenChunk {
                    text: "    a + b".to_string(),
                    finish_reason: None,
                    prompt_tokens: 12,
                    completion_tokens: 3,
                    tok_per_sec: 65.0,
                    token_logprobs: None,
                }));
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 12,
                    completion_tokens: 3,
                    tok_per_sec: 65.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let state = ServerState {
            backend: Arc::new(FimCaptureBackend),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let req: CompletionsRequest = serde_json::from_value(json!({
            "prompt": "fn add(a: i32, b: i32) -> i32 {\n",
            "suffix": "\n}",
            "max_tokens": 32,
            "stream": false
        }))
        .unwrap();
        let resp = handle_completions(State(state), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["object"], "text_completion");
        assert_eq!(body["choices"][0]["text"], "    a + b");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn tool_call_whole_number_coercion_emits_integer_not_float() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "run_command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" },
                        "timeout_ms": { "type": ["number", "null"] },
                        "retries": {
                            "anyOf": [
                                { "type": "number" },
                                { "type": "null" }
                            ]
                        },
                        "temperature": { "type": "number" },
                        "nested": {
                            "type": "object",
                            "properties": {
                                "limit": { "type": "number" },
                                "scale": { "type": "number" }
                            }
                        }
                    }
                }
            }
        })];

        // 1. XML `<parameter=timeout_ms>120000</parameter>` + union schema `["number", "null"]`
        let xml_int = "<tool_call>\n<function=run_command>\n<parameter=cmd>\ncargo test\n</parameter>\n<parameter=timeout_ms>\n120000\n</parameter>\n<parameter=temperature>\n0.75\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_qwen4_tool_calls_with_tools(xml_int, Some(&tools));
        assert_eq!(calls.len(), 1);
        assert!(calls[0].arguments.contains("\"timeout_ms\":120000"));
        assert!(!calls[0].arguments.contains("120000.0"));
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["timeout_ms"].as_i64(), Some(120000));
        assert_eq!(args["temperature"].as_f64(), Some(0.75));
        assert!(args["temperature"].as_i64().is_none());

        // 2. XML `<parameter=timeout_ms>120000.0</parameter>` + `anyOf` whole float -> exact integer
        let xml_float_whole = "<tool_call>\n<function=run_command>\n<parameter=timeout_ms>\n120000.0\n</parameter>\n<parameter=retries>\n3.0\n</parameter>\n<parameter=temperature>\n0.75\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_qwen4_tool_calls_with_tools(xml_float_whole, Some(&tools));
        assert_eq!(calls.len(), 1);
        assert!(calls[0].arguments.contains("\"timeout_ms\":120000"));
        assert!(calls[0].arguments.contains("\"retries\":3"));
        assert!(!calls[0].arguments.contains("120000.0"));
        assert!(!calls[0].arguments.contains("3.0"));
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["timeout_ms"].as_i64(), Some(120000));
        assert_eq!(args["retries"].as_i64(), Some(3));
        assert_eq!(args["temperature"].as_f64(), Some(0.75));

        // 3. JSON tool-call object arguments: recursive `120000.0 -> 120000` while preserving `0.75`
        let json_tc = "<tool_call>{\"name\":\"run_command\",\"arguments\":{\"timeout_ms\":120000.0,\"retries\":5.0,\"temperature\":0.75,\"nested\":{\"limit\":64.0,\"scale\":3.14}}}</tool_call>";
        let (_, jcalls) = parse_qwen4_tool_calls_with_tools(json_tc, Some(&tools));
        assert_eq!(jcalls.len(), 1);
        assert!(jcalls[0].arguments.contains("\"timeout_ms\":120000"));
        assert!(jcalls[0].arguments.contains("\"limit\":64"));
        assert!(!jcalls[0].arguments.contains("120000.0"));
        assert!(!jcalls[0].arguments.contains("64.0"));
        let jargs: Value = serde_json::from_str(&jcalls[0].arguments).unwrap();
        assert_eq!(jargs["timeout_ms"].as_i64(), Some(120000));
        assert_eq!(jargs["retries"].as_i64(), Some(5));
        assert_eq!(jargs["temperature"].as_f64(), Some(0.75));
        assert_eq!(jargs["nested"]["limit"].as_i64(), Some(64));
        assert_eq!(jargs["nested"]["scale"].as_f64(), Some(3.14));

        // 4. Stringified JSON arguments inside JSON tool call also normalize cleanly.
        let json_str_tc = r#"<tool_call>{"name":"run_command","arguments":"{\"timeout_ms\": 120000.0, \"temperature\": 0.75}"}</tool_call>"#;
        let (_, scalls) = parse_qwen4_tool_calls_with_tools(json_str_tc, Some(&tools));
        assert_eq!(scalls.len(), 1);
        assert!(scalls[0].arguments.contains("\"timeout_ms\":120000"));
        assert!(!scalls[0].arguments.contains("120000.0"));
        let sargs: Value = serde_json::from_str(&scalls[0].arguments).unwrap();
        assert_eq!(sargs["timeout_ms"].as_i64(), Some(120000));
        assert_eq!(sargs["temperature"].as_f64(), Some(0.75));
    }

    #[tokio::test]
    async fn server_config_session_dir_attaches_on_startup_and_persists_on_shutdown() {
        use std::sync::atomic::AtomicUsize;

        struct SessionHookBackend {
            attached_dir: std::sync::Mutex<Option<PathBuf>>,
            persisted_calls: AtomicUsize,
        }

        impl InferenceBackend for SessionHookBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                Ok(())
            }
            fn attach_session_dir(
                &self,
                dir: PathBuf,
            ) -> Result<Option<crate::checkpoint::SessionRestoreReport>> {
                *self.attached_dir.lock().unwrap() = Some(dir);
                Ok(Some(crate::checkpoint::SessionRestoreReport {
                    loaded: 2,
                    skipped_other_model: 1,
                    quarantined_corrupt: 0,
                    restore_ms: 4.2,
                }))
            }
            fn persist_sessions(&self) -> Result<usize> {
                self.persisted_calls.fetch_add(1, Ordering::SeqCst);
                Ok(2)
            }
        }

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/scratch/test_server_session_dir_hook");
        let _ = std::fs::remove_dir_all(&dir);

        let backend = Arc::new(SessionHookBackend {
            attached_dir: std::sync::Mutex::new(None),
            persisted_calls: AtomicUsize::new(0),
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (tx_stop, rx_stop) = tokio::sync::oneshot::channel::<()>();
        let cfg = ServerConfig {
            session_dir: Some(dir.clone()),
            quiet_stderr: true,
            ..Default::default()
        };

        let srv_backend: Arc<dyn InferenceBackend> = backend.clone();
        let handle = tokio::spawn(async move {
            serve_on_listener_with_server_config(listener, srv_backend, cfg, None, Some(rx_stop))
                .await
        });

        // Give the server task a moment to attach session_dir and start serving, then shut down.
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        let _ = tx_stop.send(());
        handle.await.unwrap().unwrap();

        assert_eq!(*backend.attached_dir.lock().unwrap(), Some(dir.clone()));
        assert_eq!(backend.persisted_calls.load(Ordering::SeqCst), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn responses_input_and_tools_normalization_covers_strings_messages_and_tools() {
        // 1. Plain string input + instructions.
        let (raw, simple) =
            normalize_responses_input(Some("Be concise."), Some(&json!("Hello world"))).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[0], json!({"role": "system", "content": "Be concise."}));
        assert_eq!(raw[1], json!({"role": "user", "content": "Hello world"}));
        assert_eq!(simple[0], ("system".to_string(), "Be concise.".to_string()));
        assert_eq!(simple[1], ("user".to_string(), "Hello world".to_string()));

        // 2. Array of `{role, content}` and `{type: "message", role, content: [parts]}` items.
        let arr_input = json!([
            {"role": "developer", "content": "Follow rules."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Part A "}, {"type": "input_text", "text": "Part B"}]},
            {"type": "function_call", "call_id": "call_1", "name": "ls", "arguments": "{\"path\":\".\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "Cargo.toml"}
        ]);
        let (raw2, _) = normalize_responses_input(None, Some(&arr_input)).unwrap();
        assert_eq!(raw2.len(), 4);
        assert_eq!(raw2[0]["role"], "system");
        assert_eq!(raw2[1]["content"], "Part A Part B");
        assert_eq!(raw2[2]["role"], "assistant");
        assert_eq!(raw2[2]["tool_calls"][0]["function"]["name"], "ls");
        assert_eq!(raw2[3]["role"], "tool");
        assert_eq!(raw2[3]["tool_call_id"], "call_1");
        assert_eq!(raw2[3]["content"], "Cargo.toml");

        // 3. Flat and nested tools both normalize cleanly.
        let tools = vec![
            json!({"type": "function", "name": "read_file", "description": "Read", "parameters": {"type": "object"}}),
            json!({"type": "function", "function": {"name": "bash", "description": "Run", "parameters": {"type": "object"}}}),
        ];
        let norm_tools = normalize_responses_tools(Some(&tools)).unwrap();
        assert_eq!(norm_tools.len(), 2);
        assert_eq!(norm_tools[0]["function"]["name"], "read_file");
        assert_eq!(norm_tools[1]["function"]["name"], "bash");

        // 4. Missing or empty input returns an error.
        assert!(normalize_responses_input(None, None).is_err());
        assert!(normalize_responses_input(None, Some(&json!(""))).is_err());
    }

    #[tokio::test]
    async fn responses_endpoint_non_streaming_and_streaming_sse() {
        let backend = Arc::new(MockBackend {
            chunks: vec!["Hello ".to_string(), "from Responses!".to_string()],
        });
        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // Non-streaming JSON response
        let req_json = json!({
            "model": "LoyalAI/Pack-of-Pups",
            "instructions": "You are helpful.",
            "input": "Say hi",
            "max_output_tokens": 64,
            "temperature": 0.0,
            "stream": false
        });
        let req: ResponsesRequest = serde_json::from_value(req_json).unwrap();
        let resp = handle_responses(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(val["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(val["object"], "response");
        assert_eq!(val["status"], "completed");
        assert_eq!(val["model"], "LoyalAI/Pack-of-Pups");
        assert_eq!(val["output_text"], "Hello from Responses!");
        assert_eq!(val["output"][0]["type"], "message");
        assert_eq!(val["output"][0]["status"], "completed");
        assert_eq!(val["output"][0]["role"], "assistant");
        assert_eq!(val["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(val["output"][0]["content"][0]["text"], "Hello from Responses!");
        assert_eq!(val["output"][0]["content"][0]["annotations"], json!([]));
        assert!(val["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(val["usage"]["output_tokens"].as_u64().unwrap() > 0);
        assert_eq!(
            val["usage"]["total_tokens"].as_u64().unwrap(),
            val["usage"]["input_tokens"].as_u64().unwrap()
                + val["usage"]["output_tokens"].as_u64().unwrap()
        );

        // Streaming SSE response
        let req_stream_json = json!({
            "model": "LoyalAI/Pack-of-Pups",
            "input": [{"type": "message", "role": "user", "content": "Say hi"}],
            "stream": true
        });
        let req_stream: ResponsesRequest = serde_json::from_value(req_stream_json).unwrap();
        let sse_resp = handle_responses(State(state), Json(req_stream)).await;
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body_str = String::from_utf8(sse_bytes.to_vec()).unwrap();
        let mut event_names: Vec<String> = Vec::new();
        let mut deltas = String::new();
        let mut completed_text = String::new();
        let mut cur_ev = String::new();
        for line in body_str.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                cur_ev = ev.trim().to_string();
                event_names.push(cur_ev.clone());
            } else if let Some(data) = line.strip_prefix("data:") {
                if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                    if cur_ev == "response.output_text.delta"
                        && let Some(d) = v["delta"].as_str()
                    {
                        deltas.push_str(d);
                    } else if cur_ev == "response.completed"
                        && let Some(t) = v["response"]["output_text"].as_str()
                    {
                        completed_text = t.to_string();
                    }
                }
            }
        }
        assert_eq!(event_names.first().map(String::as_str), Some("response.created"));
        assert!(event_names.iter().any(|e| e == "response.output_text.delta"));
        assert!(event_names.iter().any(|e| e == "response.output_text.done"));
        assert_eq!(event_names.last().map(String::as_str), Some("response.completed"));
        assert_eq!(deltas, "Hello from Responses!");
        assert_eq!(completed_text, "Hello from Responses!");
    }

    #[tokio::test]
    async fn critical_memory_pressure_guard_returns_503_retry_after_and_trims_checkpoints() {
        use std::sync::atomic::AtomicUsize;

        struct TrimHookBackend {
            trim_calls: AtomicUsize,
        }

        impl InferenceBackend for TrimHookBackend {
            fn model_id(&self) -> &str {
                "LoyalAI/Pack-of-Pups"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                Ok(())
            }
            fn trim_idle_checkpoints(&self, critical: bool) -> (usize, usize) {
                if critical {
                    self.trim_calls.fetch_add(1, Ordering::SeqCst);
                    (2, 64 * 1024 * 1024)
                } else {
                    (0, 0)
                }
            }
        }

        // Pure decision + env override parser checks.
        assert!(!should_reject_for_memory_pressure(0, false));
        assert!(!should_reject_for_memory_pressure(1, false));
        assert!(should_reject_for_memory_pressure(2, false));
        assert!(!should_reject_for_memory_pressure(2, true));
        assert!(is_pressure_guard_disabled_str(Some("1")));
        assert!(is_pressure_guard_disabled_str(Some("true")));
        assert!(!is_pressure_guard_disabled_str(Some("0")));
        assert!(!is_pressure_guard_disabled_str(None));

        let backend = Arc::new(TrimHookBackend {
            trim_calls: AtomicUsize::new(0),
        });
        let state = ServerState {
            backend: backend.clone(),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // Normal & Warn pressure pass admission without trimming.
        assert!(check_memory_pressure_admission_with_level(&state, 0, false, false).is_none());
        assert!(check_memory_pressure_admission_with_level(&state, 1, false, false).is_none());
        assert_eq!(backend.trim_calls.load(Ordering::SeqCst), 0);

        // Critical pressure when override is enabled passes admission.
        assert!(check_memory_pressure_admission_with_level(&state, 2, true, false).is_none());
        assert_eq!(backend.trim_calls.load(Ordering::SeqCst), 0);

        // Critical pressure without override triggers checkpoint trim and returns 503 + Retry-After: 5.
        let resp = check_memory_pressure_admission_with_level(&state, 2, false, false)
            .expect("Critical pressure must return 503");
        assert_eq!(backend.trim_calls.load(Ordering::SeqCst), 1);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp.headers()
                .get(axum::http::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("5")
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "memory_pressure_critical");
        assert!(body["error"]["message"].as_str().unwrap().contains("trimmed 2 idle checkpoint"));

        // Anthropic format uses `overloaded_error` + Retry-After: 5.
        let anth_resp = check_memory_pressure_admission_with_level(&state, 2, false, true)
            .expect("Critical pressure must return 503 for Anthropic");
        assert_eq!(anth_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            anth_resp
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok()),
            Some("5")
        );
        let anth_bytes = axum::body::to_bytes(anth_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let anth_body: Value = serde_json::from_slice(&anth_bytes).unwrap();
        assert_eq!(anth_body["type"], "error");
        assert_eq!(anth_body["error"]["type"], "overloaded_error");
    }

    #[test]
    fn session_bank_safeguard_helpers_gate_pressure_and_classify_turns() {
        let base_req = GenRequest {
            messages: vec![
                ("system".to_string(), "You are helpful.".to_string()),
                ("user".to_string(), "Hello".to_string()),
            ],
            raw_messages: vec![],
            raw_prompt: None,
            tools: None,
            tool_choice: None,
            stop: vec![],
            max_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            penalties: SamplingPenalties::default(),
            enable_thinking: false,
            reasoning_effort: None,
            think_leash: false,
            thinking_answer_room: None,
            logprobs: false,
            top_logprobs: 0,
            is_aux_request: false,
            use_dflash: true,
            response_format: None,
            raw_response_format: None,
        };

        // Multi-turn chat request: allowed under Normal, marked as completed turn.
        assert!(is_completed_multi_turn_request(&base_req));
        assert_eq!(classify_checkpoint_turn_eligibility(&base_req, 0, true), (true, true));
        // Warn (1) and Critical (2) skip optional checkpoint copy when guard is enabled.
        assert_eq!(classify_checkpoint_turn_eligibility(&base_req, 1, true), (false, true));
        assert_eq!(classify_checkpoint_turn_eligibility(&base_req, 2, true), (false, true));
        // PEWTER_PREFIX_PRESSURE_GUARD=0 re-enables saves under Warn/Critical.
        assert_eq!(classify_checkpoint_turn_eligibility(&base_req, 1, false), (true, true));
        assert_eq!(classify_checkpoint_turn_eligibility(&base_req, 2, false), (true, true));

        // Short auxiliary side-request: never marked as completed turn and skipped for prefix save.
        let mut aux_req = base_req.clone();
        aux_req.is_aux_request = true;
        assert!(!is_completed_multi_turn_request(&aux_req));
        assert_eq!(classify_checkpoint_turn_eligibility(&aux_req, 0, true), (false, false));

        // Raw completion prompt: not a completed multi-turn chat conversation.
        let mut raw_req = base_req;
        raw_req.raw_prompt = Some("def fib(n):".to_string());
        assert!(!is_completed_multi_turn_request(&raw_req));
        assert_eq!(classify_checkpoint_turn_eligibility(&raw_req, 0, true), (true, false));
    }

    #[tokio::test]
    async fn global_sam_server_wiring_defaults_off_attaches_and_resets_cleanly() {
        struct SamHookBackend {
            sam: std::sync::Mutex<Option<Arc<GlobalSamCache>>>,
        }

        impl InferenceBackend for SamHookBackend {
            fn model_id(&self) -> &str {
                "test-sam"
            }

            fn attach_global_sam(&self, sam: Arc<GlobalSamCache>) {
                *self.sam.lock().unwrap() = Some(sam);
            }

            fn generate_stream(
                &self,
                _req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                let _ = tx.send(Ok(GenChunk {
                    text: "ok".to_string(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 4,
                    completion_tokens: 1,
                    tok_per_sec: 10.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        // 1. Default config keeps Global SAM OFF for strict per-request isolation.
        let default_backend = Arc::new(SamHookBackend {
            sam: std::sync::Mutex::new(None),
        });
        let _default_router = build_router_with_server_config(
            default_backend.clone(),
            ServerConfig {
                global_sam_cfg: GlobalSamConfig::default(),
                quiet_stderr: true,
                ..Default::default()
            },
            None,
        );
        let default_sam = default_backend
            .sam
            .lock()
            .unwrap()
            .clone()
            .expect("router should attach GlobalSamCache handle");
        assert!(!default_sam.is_enabled());
        default_sam.ingest_request(&[10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(default_sam.propose_suffix(&[10, 20, 30, 40], 7), None);

        // 2. Opt-in enabled config shares repeated bursts across turns and clears on cache reset.
        let enabled_backend = Arc::new(SamHookBackend {
            sam: std::sync::Mutex::new(None),
        });
        let _enabled_router = build_router_with_server_config(
            enabled_backend.clone(),
            ServerConfig {
                global_sam_cfg: GlobalSamConfig {
                    enabled: true,
                    capacity: 65_536,
                    min_match_len: 4,
                },
                quiet_stderr: true,
                ..Default::default()
            },
            None,
        );
        let attached = enabled_backend
            .sam
            .lock()
            .unwrap()
            .clone()
            .expect("router should attach enabled GlobalSamCache");
        assert!(attached.is_enabled());

        // Turn 1 ingests a tool schema / code block; Turn 2 recalls it!
        attached.ingest_request(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]);
        assert_eq!(
            attached.propose_suffix(&[100, 101, 102, 103], 7),
            Some(vec![104, 105, 106, 107, 108, 109, 110])
        );

        // Resetting server caches via handle_cache_reset clears both ResultCache and GlobalSamCache.
        let state = ServerState {
            backend: enabled_backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig {
                enabled: true,
                ..ResultCacheConfig::default()
            })),
            global_sam: Arc::clone(&attached),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };
        let key = ResultCacheKey(sha256(b"test-cache-entry"));
        assert!(state.result_cache.insert(key, b"{}".to_vec()));
        assert_eq!(state.result_cache.stats().entries, 1);

        let stats_before = handle_global_sam_stats(State(state.clone())).await;
        assert!(stats_before.0.enabled);
        assert_eq!(stats_before.0.hits, 1);
        assert!(stats_before.0.tokens > 0);

        let reset_resp = handle_cache_reset(State(state.clone())).await;
        assert_eq!(reset_resp.0["status"], "ok");
        assert_eq!(state.result_cache.stats().entries, 0);
        assert!(attached.is_empty());
        assert_eq!(attached.propose_suffix(&[100, 101, 102, 103], 7), None);
        assert_eq!(attached.stats().resets, 1);
    }

    #[tokio::test]
    async fn anthropic_count_tokens_endpoint_uses_exact_backend_without_gpu() {
        struct ExactCountBackend {
            generate_calls: Arc<std::sync::atomic::AtomicUsize>,
            captured: Arc<std::sync::Mutex<Option<CountTokensInput>>>,
        }

        impl InferenceBackend for ExactCountBackend {
            fn model_id(&self) -> &str {
                "test-count"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                self.generate_calls.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            fn count_tokens(&self, req: &CountTokensInput) -> Result<usize> {
                *self.captured.lock().unwrap() = Some(req.clone());
                let base = req.raw_messages.len() * 10;
                let tool_bonus = req.tools.as_ref().map(|t| t.len() * 25).unwrap_or(0);
                let think_bonus = usize::from(req.enable_thinking) * 3;
                Ok(base + tool_bonus + think_bonus)
            }
        }

        let generate_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let captured = Arc::new(std::sync::Mutex::new(None));
        let backend: Arc<dyn InferenceBackend> = Arc::new(ExactCountBackend {
            generate_calls: Arc::clone(&generate_calls),
            captured: Arc::clone(&captured),
        });
        // Ensure the router wires `/v1/messages/count_tokens` without panicking.
        let _router = build_router(Arc::clone(&backend));

        let state = ServerState {
            backend,
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let payload = json!({
            "model": "test-count",
            "system": "You are a precise assistant.",
            "messages": [{"role": "user", "content": "Count these tokens."}],
            "tools": [{
                "name": "get_weather",
                "description": "Lookup weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "thinking": {"type": "enabled", "budget_tokens": 1024}
        });
        let resp = handle_anthropic_count_tokens(
            State(state.clone()),
            Json(serde_json::from_value(payload).unwrap()),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        // 2 raw_messages (system + user) * 10 + 1 tool * 25 + thinking * 3 = 48
        assert_eq!(val, json!({"input_tokens": 48}));
        assert_eq!(
            generate_calls.load(Ordering::Relaxed),
            0,
            "count_tokens must not invoke generate_stream / touch GPU state"
        );
        let cap = captured.lock().unwrap().clone().expect("captured CountTokensInput");
        assert_eq!(cap.raw_messages.len(), 2);
        assert_eq!(cap.tools.as_ref().map(|t| t.len()), Some(1));
        assert!(cap.enable_thinking);

        // Empty messages must return 400 invalid_request_error.
        let bad_resp = handle_anthropic_count_tokens(
            State(state),
            Json(serde_json::from_value(json!({"messages": []})).unwrap()),
        )
        .await;
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        // Default `InferenceBackend::count_tokens` heuristic returns a sensible non-zero count.
        let mock = MockBackend { chunks: Vec::new() };
        let est = mock.count_tokens(&cap).unwrap();
        assert!(est > 0);
    }

    #[tokio::test]
    async fn chat_completions_wires_raw_response_format_and_cancels_on_disconnect() {
        struct DisconnectCaptureBackend {
            captured_rf: Arc<std::sync::Mutex<Option<Value>>>,
            observed_closed: Arc<std::sync::atomic::AtomicBool>,
        }

        impl InferenceBackend for DisconnectCaptureBackend {
            fn model_id(&self) -> &str {
                "test-rf-cancel"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured_rf.lock().unwrap() = req.raw_response_format.clone();
                // Stream chunks until the client drops `rx` (simulating disconnect).
                for i in 0..200 {
                    if tx.is_closed() {
                        self.observed_closed.store(true, Ordering::Release);
                        return Ok(());
                    }
                    let res = tx.send(Ok(GenChunk {
                        text: format!("tok{i} "),
                        finish_reason: None,
                        prompt_tokens: 8,
                        completion_tokens: i + 1,
                        tok_per_sec: 100.0,
                        token_logprobs: None,
                    }));
                    if res.is_err() {
                        self.observed_closed.store(true, Ordering::Release);
                        return Ok(());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Ok(())
            }
        }

        let captured_rf = Arc::new(std::sync::Mutex::new(None));
        let observed_closed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let state = ServerState {
            backend: Arc::new(DisconnectCaptureBackend {
                captured_rf: Arc::clone(&captured_rf),
                observed_closed: Arc::clone(&observed_closed),
            }),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"]
                }
            }
        });
        let req_body = json!({
            "model": "test-rf-cancel",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": rf
        });

        let resp = handle_chat_completions(
            State(state),
            Json(serde_json::from_value(req_body).unwrap()),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        // Simulate immediate client disconnect by dropping the streaming response body!
        drop(resp);

        for _ in 0..100 {
            if observed_closed.load(Ordering::Acquire) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            observed_closed.load(Ordering::Acquire),
            "backend must observe tx.is_closed()/send Err when streaming client disconnects"
        );
        assert_eq!(
            captured_rf.lock().unwrap().as_ref(),
            Some(&rf),
            "raw_response_format must be forwarded intact onto GenRequest"
        );
    }

    #[test]
    fn utf8_stream_buffer_flushes_split_multibyte_sequences_safely() {
        let mut buf = Utf8StreamBuffer::new();
        assert!(buf.is_empty());

        // Split 2-byte (`é` = C3 A9), 3-byte (`中` = E4 B8 AD), and 4-byte (`🚀` = F0 9F 9A 80)
        // UTF-8 sequences across individual bytes & chunks.
        let src = "Hi é 中 🚀!";
        let bytes = src.as_bytes();
        let mut out = String::new();
        for &b in bytes {
            out.push_str(&buf.push_bytes(&[b]));
        }
        out.push_str(&buf.finish());
        assert_eq!(out, src);
        assert!(buf.is_empty());

        // Partial 4-byte emoji held cleanly until final byte arrives.
        let rocket = "🚀".as_bytes();
        assert_eq!(buf.push_bytes(&rocket[..2]), "");
        assert_eq!(buf.pending_len(), 2);
        assert_eq!(buf.push_bytes(&rocket[2..3]), "");
        assert_eq!(buf.pending_len(), 3);
        assert_eq!(buf.push_bytes(&rocket[3..]), "🚀");
        assert!(buf.is_empty());

        // Invalid byte emits U+FFFD without stalling valid following UTF-8.
        assert_eq!(buf.push_bytes(&[0xFF, b'o', b'k']), "\u{FFFD}ok");
        // Trailing incomplete sequence flushes lossily on finish().
        assert_eq!(buf.push_bytes(&[0xF0, 0x9F]), "");
        assert_eq!(buf.finish(), "\u{FFFD}");
    }

    #[test]
    fn tool_call_id_name_map_populates_500_calls_in_linear_pass() {
        let mut msgs: Vec<Value> = Vec::with_capacity(1001);
        msgs.push(json!({"role": "user", "content": "Run 500 tool calls"}));
        let mut tcs = Vec::with_capacity(500);
        for i in 0..500usize {
            let name = format!("tool_{}", i % 17);
            tcs.push(json!({
                "id": format!("call_{i}"),
                "type": "function",
                "function": { "name": name, "arguments": "{}" }
            }));
        }
        msgs.push(json!({
            "role": "assistant",
            "content": Value::Null,
            "tool_calls": tcs,
        }));
        for i in 0..500usize {
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{i}"),
                "content": format!("result_{i}")
            }));
        }

        let map = populate_tool_call_names(&mut msgs);
        assert_eq!(map.len(), 500);
        for i in 0..500usize {
            let expected = format!("tool_{}", i % 17);
            assert_eq!(map.get(&format!("call_{i}")).map(String::as_str), Some(expected.as_str()));
            assert_eq!(msgs[2 + i]["name"], expected);
        }
    }

    #[test]
    fn dotted_tool_name_normalization_resolves_unambiguous_and_rejects_collisions() {
        let tools_unambiguous = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": { "line": { "type": "integer" } }
                    }
                }
            }),
            json!({
                "type": "function",
                "function": { "name": "read", "parameters": { "type": "object" } }
            }),
        ];
        // Unambiguous prefix/suffix dotted forms normalize to `write`.
        assert_eq!(
            normalize_dotted_tool_name("write.command", Some(&tools_unambiguous)),
            "write"
        );
        assert_eq!(
            normalize_dotted_tool_name("functions.write", Some(&tools_unambiguous)),
            "write"
        );
        // Unknown dotted name stays untouched.
        assert_eq!(
            normalize_dotted_tool_name("unknown.command", Some(&tools_unambiguous)),
            "unknown.command"
        );

        // Collision: both `write` AND `command` are declared -> ambiguous, stay unchanged!
        let tools_collision = vec![
            json!({ "type": "function", "function": { "name": "write" } }),
            json!({ "type": "function", "function": { "name": "command" } }),
        ];
        assert_eq!(
            normalize_dotted_tool_name("write.command", Some(&tools_collision)),
            "write.command"
        );

        // Exact declared dotted tool name stays unchanged even if prefix is also declared.
        let tools_exact = vec![
            json!({ "type": "function", "function": { "name": "write" } }),
            json!({ "type": "function", "function": { "name": "write.command" } }),
        ];
        assert_eq!(
            normalize_dotted_tool_name("write.command", Some(&tools_exact)),
            "write.command"
        );

        // End-to-end XML & JSON tool-call parsing normalizes `write.command` -> `write` AND
        // coerces integer parameter `line` using `write`'s schema!
        let xml = "<tool_call><function=write.command><parameter=line>42</parameter></function></tool_call>";
        let (_, xml_calls) = parse_qwen4_tool_calls_with_tools(xml, Some(&tools_unambiguous));
        assert_eq!(xml_calls.len(), 1);
        assert_eq!(xml_calls[0].name, "write");
        assert_eq!(xml_calls[0].arguments, "{\"line\":42}");

        let json_tc = "<tool_call>{\"name\":\"write.command\",\"arguments\":{\"line\":42.0}}</tool_call>";
        let (_, json_calls) = parse_qwen4_tool_calls_with_tools(json_tc, Some(&tools_unambiguous));
        assert_eq!(json_calls.len(), 1);
        assert_eq!(json_calls[0].name, "write");
        assert_eq!(json_calls[0].arguments, "{\"line\":42}");
    }

    #[tokio::test]
    async fn chat_completions_parses_penalties_logit_bias_and_streams_prefill_progress() {
        struct CapturePenaltiesAndProgressBackend {
            captured: Arc<std::sync::Mutex<Option<GenRequest>>>,
        }

        impl InferenceBackend for CapturePenaltiesAndProgressBackend {
            fn model_id(&self) -> &str {
                "test-penalties"
            }

            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured.lock().unwrap() = Some(req);
                let _ = tx.send(Ok(prefill_progress_chunk(512, 2048)));
                let _ = tx.send(Ok(prefill_progress_chunk(1024, 2048)));
                let _ = tx.send(Ok(GenChunk {
                    text: "hello".to_string(),
                    finish_reason: None,
                    prompt_tokens: 2048,
                    completion_tokens: 1,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 2048,
                    completion_tokens: 1,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let captured = Arc::new(std::sync::Mutex::new(None));
        let state = ServerState {
            backend: Arc::new(CapturePenaltiesAndProgressBackend {
                captured: Arc::clone(&captured),
            }),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let req_body = json!({
            "model": "test-penalties",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
            "frequency_penalty": 0.4,
            "presence_penalty": 0.2,
            "repetition_penalty": 1.15,
            "logit_bias": { "42": -100.0, "7": 2.5 },
            "thinking_answer_room": 128
        });
        let resp = handle_chat_completions(
            State(state.clone()),
            Json(serde_json::from_value(req_body).unwrap()),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            body.contains(": prefill 512/2048"),
            "expected SSE prefill progress comment in body:\n{body}"
        );
        assert!(
            body.contains(": prefill 1024/2048"),
            "expected second SSE prefill progress comment in body:\n{body}"
        );
        assert!(body.contains("hello"));
        assert!(!body.contains(PREFILL_PROGRESS_MARKER));

        let gen_req = captured.lock().unwrap().clone().unwrap();
        assert!(gen_req.penalties.is_active());
        assert!((gen_req.penalties.frequency_penalty - 0.4).abs() < 1e-6);
        assert!((gen_req.penalties.presence_penalty - 0.2).abs() < 1e-6);
        assert!((gen_req.penalties.repetition_penalty - 1.15).abs() < 1e-6);
        assert_eq!(gen_req.penalties.logit_bias, vec![(7, 2.5), (42, -100.0)]);
        assert_eq!(gen_req.thinking_answer_room, Some(128));

        // Non-streaming path ignores prefill progress chunks cleanly and preserves finish_reason="stop".
        let req_non_stream = json!({
            "model": "test-penalties",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let resp2 = handle_chat_completions(
            State(state),
            Json(serde_json::from_value(req_non_stream).unwrap()),
        )
        .await;
        assert_eq!(resp2.status(), StatusCode::OK);
        let bytes2 = axum::body::to_bytes(resp2.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let val2: Value = serde_json::from_slice(&bytes2).unwrap();
        assert_eq!(val2["choices"][0]["message"]["content"], "hello");
        assert_eq!(val2["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn sessions_fork_endpoint_returns_ok_and_maps_errors() {
        struct ForkBackend;
        impl InferenceBackend for ForkBackend {
            fn model_id(&self) -> &str {
                "test-fork"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                Ok(())
            }
            fn fork_session(
                &self,
                src_id: &str,
                dst_id: &str,
            ) -> Result<crate::checkpoint::SessionForkResult> {
                if src_id == "missing" {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "source session 'missing' not found",
                    )
                    .into());
                }
                if src_id == "encrypted" {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "cannot fork session via APFS clonefile while --encrypt-cache is enabled",
                    )
                    .into());
                }
                Ok(crate::checkpoint::SessionForkResult {
                    src_id: src_id.to_string(),
                    dst_id: dst_id.to_string(),
                    dst_path: PathBuf::from(format!("{dst_id}.pupcp")),
                    cow_cloned: true,
                    file_bytes: 4096,
                    token_count: 512,
                })
            }
        }

        let state = ServerState {
            backend: Arc::new(ForkBackend),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let ok_resp = handle_session_fork(
            State(state.clone()),
            Json(serde_json::from_value(json!({"src_id": "base", "dst_id": "fork1"})).unwrap()),
        )
        .await;
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_bytes = axum::body::to_bytes(ok_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let ok_val: Value = serde_json::from_slice(&ok_bytes).unwrap();
        assert_eq!(ok_val["status"], "ok");
        assert_eq!(ok_val["src_id"], "base");
        assert_eq!(ok_val["dst_id"], "fork1");
        assert_eq!(ok_val["cow_cloned"], true);
        assert_eq!(ok_val["token_count"], 512);

        let nf_resp = handle_session_fork(
            State(state.clone()),
            Json(serde_json::from_value(json!({"src_id": "missing", "dst_id": "fork2"})).unwrap()),
        )
        .await;
        assert_eq!(nf_resp.status(), StatusCode::NOT_FOUND);

        let enc_resp = handle_session_fork(
            State(state),
            Json(serde_json::from_value(json!({"src_id": "encrypted", "dst_id": "fork3"})).unwrap()),
        )
        .await;
        assert_eq!(enc_resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn handle_models_exposes_prefill_precision_and_two_point_prefix_metadata() {
        struct PrecisionBackend {
            precision: &'static str,
            shallow: usize,
        }
        impl InferenceBackend for PrecisionBackend {
            fn model_id(&self) -> &str {
                "pewter-test-model"
            }
            fn generate_stream(
                &self,
                _req: GenRequest,
                _tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                Ok(())
            }
            fn prefill_precision(&self) -> &str {
                self.precision
            }
            fn shallow_prefix_tokens(&self) -> usize {
                self.shallow
            }
        }

        for (prec, shallow) in [("bf16", 2048usize), ("int8", 1024usize)] {
            let state = ServerState {
                backend: Arc::new(PrecisionBackend {
                    precision: prec,
                    shallow,
                }),
                started_unix: 1_700_000_000,
                stuck_cfg: StuckDetectorConfig::default(),
                stuck_stats: Arc::new(StuckStats::default()),
                result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
                global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
                think_leash_default: false,
                telemetry: None,
                sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
                quiet_stderr: true,
            };
            let Json(val) = handle_models(State(state)).await;
            assert_eq!(val["object"], "list");
            assert_eq!(val["data"][0]["id"], "pewter-test-model");
            assert_eq!(val["data"][0]["prefill_precision"], prec);
            assert_eq!(val["data"][0]["pewter"]["prefill_precision"], prec);
            assert_eq!(val["data"][0]["pewter"]["shallow_prefix_tokens"], shallow);
        }

        assert_eq!(plan_two_point_prefix_checkpoint(6000, 0, 2048), Some(2048));
        assert_eq!(plan_two_point_prefix_checkpoint(3000, 0, 2048), None);
        assert_eq!(plan_two_point_prefix_checkpoint(6000, 2048, 2048), None);
        assert_eq!(plan_two_point_prefix_checkpoint(6000, 0, 0), None);
    }

    #[test]
    fn think_tags_inside_tool_call_arguments_are_not_split_into_reasoning() {
        // 1. JSON tool call whose payload contains literal `<think>...</think>` with enable_thinking=true
        //    (e.g. prompt ended with `<think>` and model immediately emitted a tool call).
        let raw_immediate_tc = r#"<tool_call>{"name":"write_file","arguments":{"path":"notes.md","content":"Example <think>internal</think> text"}}</tool_call>"#;
        let parsed = parse_assistant_output(raw_immediate_tc, None, true);
        assert_eq!(
            parsed.reasoning_content, None,
            "literal </think> inside <tool_call> must not split tool call into reasoning"
        );
        assert_eq!(parsed.content, "");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "write_file");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["content"], "Example <think>internal</think> text");

        // 2. Genuine reasoning followed by `</think>` AND a subsequent tool call containing `<think>...</think>`.
        let raw_with_real_think = "Plan first.</think>\n<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<think>quoted</think>\"}}</tool_call>";
        let parsed2 = parse_assistant_output(raw_with_real_think, None, true);
        assert_eq!(parsed2.reasoning_content.as_deref(), Some("Plan first."));
        assert_eq!(parsed2.tool_calls.len(), 1);
        let args2: Value = serde_json::from_str(&parsed2.tool_calls[0].arguments).unwrap();
        assert_eq!(args2["content"], "<think>quoted</think>");

        // 3. Explicit `<think>...</think>` followed by a tool call containing `</think>`.
        let raw_explicit_think = "<think>Check args</think>\n<tool_call>{\"name\":\"edit\",\"arguments\":{\"body\":\"foo </think> bar\"}}</tool_call>";
        let parsed3 = parse_assistant_output(raw_explicit_think, None, false);
        assert_eq!(parsed3.reasoning_content.as_deref(), Some("Check args"));
        assert_eq!(parsed3.tool_calls.len(), 1);
        let args3: Value = serde_json::from_str(&parsed3.tool_calls[0].arguments).unwrap();
        assert_eq!(args3["body"], "foo </think> bar");
    }

    #[tokio::test]
    async fn anthropic_short_max_tokens_auto_headroom_and_soft_pressure_session_protection() {
        // 1. Pure headroom helper checks.
        assert_eq!(resolve_anthropic_thinking_headroom(128, true, None, 0), Some(64));
        assert_eq!(resolve_anthropic_thinking_headroom(256, true, None, 0), Some(128));
        assert_eq!(resolve_anthropic_thinking_headroom(32, true, None, 0), Some(16));
        assert_eq!(resolve_anthropic_thinking_headroom(512, true, None, 0), None);
        assert_eq!(resolve_anthropic_thinking_headroom(128, false, None, 0), None);
        // Explicit per-request override wins.
        assert_eq!(resolve_anthropic_thinking_headroom(128, true, Some(48), 0), Some(48));
        // Existing `--thinking-answer-room` / env reserve is preserved when < max_tokens, clamped if >= max_tokens.
        assert_eq!(resolve_anthropic_thinking_headroom(128, true, None, 32), None);
        assert_eq!(resolve_anthropic_thinking_headroom(128, true, None, 256), Some(64));

        // 2. End-to-end `/v1/messages` wiring verifies short thinking call receives auto-headroom
        //    while explicit thinking-disabled call leaves `thinking_answer_room: None`.
        struct HeadroomCaptureBackend {
            captured: Arc<std::sync::Mutex<Option<GenRequest>>>,
            trim_flags: Arc<std::sync::Mutex<Vec<bool>>>,
        }
        impl InferenceBackend for HeadroomCaptureBackend {
            fn model_id(&self) -> &str {
                "test-anthropic-headroom"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured.lock().unwrap() = Some(req);
                let _ = tx.send(Ok(GenChunk {
                    text: "{\"label\":\"ok\"}".to_string(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 12,
                    completion_tokens: 4,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
            fn trim_idle_checkpoints(&self, critical: bool) -> (usize, usize) {
                self.trim_flags.lock().unwrap().push(critical);
                if critical { (3, 96 * 1024 * 1024) } else { (2, 64 * 1024 * 1024) }
            }
        }

        let captured = Arc::new(std::sync::Mutex::new(None));
        let trim_flags = Arc::new(std::sync::Mutex::new(Vec::new()));
        let backend = Arc::new(HeadroomCaptureBackend {
            captured: Arc::clone(&captured),
            trim_flags: Arc::clone(&trim_flags),
        });
        let state = ServerState {
            backend: backend.clone(),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        let short_think_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "max_tokens": 128,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "Classify JSON"}]
        }))
        .unwrap();
        let resp = handle_anthropic_messages(State(state.clone()), Json(short_think_req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let seen = captured.lock().unwrap().take().unwrap();
        assert!(seen.enable_thinking);
        assert_eq!(seen.thinking_answer_room, Some(64));

        let disabled_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "max_tokens": 128,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Classify JSON"}]
        }))
        .unwrap();
        let resp2 = handle_anthropic_messages(State(state), Json(disabled_req)).await;
        assert_eq!(resp2.status(), StatusCode::OK);
        let seen2 = captured.lock().unwrap().take().unwrap();
        assert!(!seen2.enable_thinking);
        assert_eq!(seen2.thinking_answer_room, None);

        // 3. Soft vs Warn/Critical memory-pressure hot-session protection (`Strata` #12554).
        assert_eq!(SessionMemoryPressure::Normal.sessions_to_evict(3), 0);
        assert_eq!(SessionMemoryPressure::Soft.min_protected_hot_sessions(), 1);
        assert_eq!(SessionMemoryPressure::Soft.sessions_to_evict(3), 2);
        assert_eq!(SessionMemoryPressure::Soft.sessions_to_evict(1), 0);
        assert_eq!(SessionMemoryPressure::Warn.min_protected_hot_sessions(), 0);
        assert_eq!(SessionMemoryPressure::Warn.sessions_to_evict(3), 3);
        assert_eq!(SessionMemoryPressure::Critical.min_protected_hot_sessions(), 0);
        assert_eq!(SessionMemoryPressure::Critical.sessions_to_evict(3), 3);

        assert_eq!(
            SessionMemoryPressure::from_os_level_and_avail(0, Some(6.0), 4.0),
            SessionMemoryPressure::Normal
        );
        assert_eq!(
            SessionMemoryPressure::from_os_level_and_avail(0, Some(2.5), 4.0),
            SessionMemoryPressure::Soft
        );
        assert_eq!(
            SessionMemoryPressure::from_os_level_and_avail(1, Some(8.0), 4.0),
            SessionMemoryPressure::Warn
        );
        assert_eq!(
            SessionMemoryPressure::from_os_level_and_avail(2, Some(8.0), 4.0),
            SessionMemoryPressure::Critical
        );

        assert_eq!(trim_sessions_for_pressure_tier(backend.as_ref(), SessionMemoryPressure::Normal), (0, 0));
        assert_eq!(trim_sessions_for_pressure_tier(backend.as_ref(), SessionMemoryPressure::Soft).0, 2);
        assert_eq!(trim_sessions_for_pressure_tier(backend.as_ref(), SessionMemoryPressure::Warn).0, 3);
        assert_eq!(trim_sessions_for_pressure_tier(backend.as_ref(), SessionMemoryPressure::Critical).0, 3);
        assert_eq!(*trim_flags.lock().unwrap(), vec![false, true, true]);
    }

    #[test]
    fn speculative_stop_block_preservation_refill_pause_gate_and_volatile_stuck_loop() {
        // 1. Mid-speculative-block stop sequence & `</tool_call>` detection (`antirez/ds4` `6cb09362`).
        let tool_block = [
            "<tool_call>",
            "{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}",
            "</tool_call>",
            "\nTrailing",
            " hallucinated",
        ];
        let m_tool = find_stop_in_speculative_block("", &tool_block, &[], true)
            .expect("must catch </tool_call> inside speculative block");
        assert!(m_tool.is_tool_close);
        assert_eq!(m_tool.matched_stop, "</tool_call>");
        assert_eq!(m_tool.valid_tokens, 3);
        assert_eq!(m_tool.stop_token_index, 2);
        assert_eq!(m_tool.rollback_tokens, 2);

        let user_stop_block = ["Hello", " world", "\n", "User:", " extra1", " extra2"];
        let m_stop = find_stop_in_speculative_block(
            "",
            &user_stop_block,
            &["\nUser:".to_string()],
            false,
        )
        .expect("must catch multi-token user stop sequence inside speculative block");
        assert!(!m_stop.is_tool_close);
        assert_eq!(m_stop.matched_stop, "\nUser:");
        assert_eq!(m_stop.valid_tokens, 2);
        assert_eq!(m_stop.stop_token_index, 3);
        assert_eq!(m_stop.rollback_tokens, 4);

        // Stop sequence spanning previous emitted text + token 0 of the speculative block.
        let m_boundary = find_stop_in_speculative_block(
            "prefix\nUs",
            &["er:", " tail"],
            &["\nUser:".to_string()],
            false,
        )
        .expect("must catch stop spanning emitted_before and block[0]");
        assert_eq!(m_boundary.valid_tokens, 0);
        assert_eq!(m_boundary.rollback_tokens, 2);

        // Stop sequence starting mid-piece inside block[1] (" world\n") -> rolls back from block[1].
        let m_mid_piece = find_stop_in_speculative_block(
            "",
            &["Hello", " world\n", "User:", " tail"],
            &["\nUser:".to_string()],
            false,
        )
        .expect("must catch stop starting mid-piece");
        assert_eq!(m_mid_piece.valid_tokens, 1);
        assert_eq!(m_mid_piece.stop_token_index, 2);
        assert_eq!(m_mid_piece.rollback_tokens, 3);

        // 2. Post-release RefillPauseGate cooldown (`gufo-org/gufo` PR #2756 & #2757).
        let gate = RefillPauseGate::new(5);
        assert!(!gate.is_paused_at_ms(10_000));
        assert!(gate.allow_refill_at_ms(10_000));

        gate.trigger_at_ms(10_000);
        assert!(gate.is_paused_at_ms(10_000));
        assert!(gate.is_paused_at_ms(14_999));
        assert_eq!(gate.remaining_ms_at(12_000), 3_000);
        assert!(!gate.allow_refill_at_ms(12_000));
        assert_eq!(gate.refill_skips(), 1);
        assert_eq!(gate.pause_triggers(), 1);
        assert!(!gate.is_paused_at_ms(15_000));
        assert!(gate.allow_refill_at_ms(15_000));

        // 3. `detect_stuck_loop` strips volatile shell metadata (timestamps, PIDs, durations, hex)
        //    so repeated failed shell calls with changing runtime metadata trip reliably!
        let cfg = StuckDetectorConfig::default();
        let volatile_err_msgs = vec![
            json!({"role": "user", "content": "run tests"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"cargo test\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "2026-04-19T12:00:01Z pid=11111 error at 0x7fff12340000: exit code 1 (elapsed=142ms)"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"cargo test --quiet\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "2026-04-19T12:00:09Z pid=22222 error at 0x7fff98760000: exit code 1 (elapsed=389ms)"}),
        ];
        let err_trip = detect_stuck_loop(&volatile_err_msgs, &cfg)
            .expect("volatile shell errors with different timestamps/PIDs/durations must trip");
        assert_eq!(err_trip.kind, StuckTripKind::RepeatedError);
        assert_eq!(err_trip.tool, "bash");
        assert_eq!(err_trip.count, 2);

        // 4. Cross-tool loop detection trips when tool arguments differ only in volatile metadata.
        let volatile_call_msgs = vec![
            json!({"role": "assistant", "reasoning_content": "Retry 2026-04-19T12:00:01Z pid=100", "content": "Running", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"echo 2026-04-19T12:00:01Z elapsed=10ms\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "a1", "content": "ok 1"}),
            json!({"role": "assistant", "reasoning_content": "Retry 2026-04-19T12:00:05Z pid=200", "content": "Running", "tool_calls": [{"id": "a2", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"echo 2026-04-19T12:00:05Z elapsed=25ms\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "a2", "content": "ok 2"}),
            json!({"role": "assistant", "reasoning_content": "Retry 2026-04-19T12:00:09Z pid=300", "content": "Running", "tool_calls": [{"id": "a3", "type": "function", "function": {"name": "bash", "arguments": "{\"cmd\":\"echo 2026-04-19T12:00:09Z elapsed=40ms\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "a3", "content": "ok 3"}),
        ];
        let cross_trip = detect_stuck_loop(&volatile_call_msgs, &cfg)
            .expect("cross-tool loop with volatile args must trip");
        assert_eq!(cross_trip.kind, StuckTripKind::Repeat);
        assert_eq!(cross_trip.tool, "bash");
        assert_eq!(cross_trip.count, 3);
    }

    #[tokio::test]
    async fn responses_text_format_wires_response_format_and_raw_response_format() {
        struct CaptureBackend {
            captured_rf: std::sync::Mutex<Option<ResponseFormatSpec>>,
            captured_raw_rf: std::sync::Mutex<Option<Value>>,
        }
        impl InferenceBackend for CaptureBackend {
            fn model_id(&self) -> &str {
                "capture-model"
            }
            fn generate_stream(
                &self,
                req: GenRequest,
                tx: mpsc::UnboundedSender<Result<GenChunk>>,
            ) -> Result<()> {
                *self.captured_rf.lock().unwrap() = req.response_format.clone();
                *self.captured_raw_rf.lock().unwrap() = req.raw_response_format.clone();
                let _ = tx.send(Ok(GenChunk {
                    text: "{\"answer\":42}".to_string(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 8,
                    completion_tokens: 4,
                    tok_per_sec: 100.0,
                    token_logprobs: None,
                }));
                Ok(())
            }
        }

        let backend = Arc::new(CaptureBackend {
            captured_rf: std::sync::Mutex::new(None),
            captured_raw_rf: std::sync::Mutex::new(None),
        });
        let state = ServerState {
            backend: backend.clone(),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // 1. `text.format` with `json_schema` (flat Responses API format)
        let req_schema: ResponsesRequest = serde_json::from_value(json!({
            "model": "capture-model",
            "input": "Give answer",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer_schema",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": { "answer": { "type": "integer" } },
                        "required": ["answer"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .unwrap();
        let resp = handle_responses(State(state.clone()), Json(req_schema)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let rf = backend.captured_rf.lock().unwrap().clone();
        assert!(matches!(rf, Some(ResponseFormatSpec::JsonSchema { .. })));
        let raw_rf = backend.captured_raw_rf.lock().unwrap().clone().unwrap();
        assert_eq!(raw_rf["type"], "json_schema");
        assert_eq!(raw_rf["json_schema"]["name"], "answer_schema");

        // 2. `text.format` with `json_object`
        let req_obj: ResponsesRequest = serde_json::from_value(json!({
            "model": "capture-model",
            "input": "Give JSON",
            "text": { "format": { "type": "json_object" } }
        }))
        .unwrap();
        let resp2 = handle_responses(State(state), Json(req_obj)).await;
        assert_eq!(resp2.status(), StatusCode::OK);
        assert_eq!(
            *backend.captured_rf.lock().unwrap(),
            Some(ResponseFormatSpec::JsonObject)
        );
        assert_eq!(
            backend.captured_raw_rf.lock().unwrap().clone().unwrap()["type"],
            "json_object"
        );
    }

    #[test]
    fn normalize_responses_input_preserves_name_when_call_id_empty() {
        let input = json!([
            { "role": "user", "content": "run search" },
            {
                "type": "function_call_output",
                "call_id": "",
                "name": "search_files",
                "output": "found 3 files"
            }
        ]);
        let (raw, simple) = normalize_responses_input(None, Some(&input)).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[1]["role"], "tool");
        assert_eq!(raw[1]["tool_call_id"], "");
        assert_eq!(raw[1]["name"], "search_files");
        assert_eq!(raw[1]["content"], "found 3 files");
        assert_eq!(simple[1], ("tool".to_string(), "found 3 files".to_string()));
    }

    #[tokio::test]
    async fn negative_and_non_finite_temperature_rejected_across_all_endpoints() {
        assert!(validate_temperature(Some(0.0)).is_ok());
        assert!(validate_temperature(Some(0.7)).is_ok());
        assert!(validate_temperature(Some(-0.1)).is_err());
        assert!(validate_temperature(Some(f32::NAN)).is_err());
        assert!(validate_temperature(Some(f32::INFINITY)).is_err());
        assert!(validate_temperature(Some(f32::NEG_INFINITY)).is_err());

        let state = ServerState {
            backend: Arc::new(MockBackend {
                chunks: vec!["ok".to_string()],
            }),
            started_unix: 1_700_000_000,
            stuck_cfg: StuckDetectorConfig::default(),
            stuck_stats: Arc::new(StuckStats::default()),
            result_cache: Arc::new(ResultCache::new(ResultCacheConfig::default())),
            global_sam: Arc::new(GlobalSamCache::new(GlobalSamConfig::default())),
            think_leash_default: false,
            telemetry: None,
            sysmon: Arc::new(std::sync::Mutex::new(SysMonitor::new())),
            quiet_stderr: true,
        };

        // /v1/chat/completions
        let chat_req: ChatCompletionsRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -0.5
        }))
        .unwrap();
        let r_chat = handle_chat_completions(State(state.clone()), Json(chat_req)).await;
        assert_eq!(r_chat.status(), StatusCode::BAD_REQUEST);
        let b_chat: Value = serde_json::from_slice(
            &axum::body::to_bytes(r_chat.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(b_chat["error"]["type"], "invalid_request_error");

        // /v1/completions
        let comp_req: CompletionsRequest = serde_json::from_value(json!({
            "prompt": "fn main() {",
            "temperature": -1.0
        }))
        .unwrap();
        let r_comp = handle_completions(State(state.clone()), Json(comp_req)).await;
        assert_eq!(r_comp.status(), StatusCode::BAD_REQUEST);

        // /v1/responses
        let resp_req: ResponsesRequest = serde_json::from_value(json!({
            "input": "hi",
            "temperature": -0.01
        }))
        .unwrap();
        let r_resp = handle_responses(State(state.clone()), Json(resp_req)).await;
        assert_eq!(r_resp.status(), StatusCode::BAD_REQUEST);

        // /v1/messages (Anthropic)
        let anth_req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -0.2
        }))
        .unwrap();
        let r_anth = handle_anthropic_messages(State(state.clone()), Json(anth_req)).await;
        assert_eq!(r_anth.status(), StatusCode::BAD_REQUEST);

        // /api/chat (Ollama)
        let oll_chat: OllamaChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "options": { "temperature": -0.3 }
        }))
        .unwrap();
        let r_oll_chat = handle_ollama_chat(State(state.clone()), Json(oll_chat)).await;
        assert_eq!(r_oll_chat.status(), StatusCode::BAD_REQUEST);

        // /api/generate (Ollama)
        let oll_gen: OllamaGenerateRequest = serde_json::from_value(json!({
            "prompt": "hi",
            "options": { "temperature": -2.0 }
        }))
        .unwrap();
        let r_oll_gen = handle_ollama_generate(State(state), Json(oll_gen)).await;
        assert_eq!(r_oll_gen.status(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn undeclared_tool_calls_fall_back_cleanly_to_plain_text_when_tools_declared() {
        let declared_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }
            }
        })];

        // 1. Hallucinated / undeclared tool name falls back cleanly to plain text content!
        let hallucinated = "Let me check.\n<tool_call>\n<function=delete_everything>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) =
            parse_qwen4_tool_calls_with_tools(hallucinated, Some(&declared_tools));
        assert!(calls.is_empty(), "undeclared tool call must not be emitted");
        assert!(
            content.contains("<function=delete_everything>"),
            "undeclared tool call block must fall back cleanly to plain text content"
        );

        // 2. JSON-formatted undeclared tool call also falls back to plain text.
        let json_undeclared = "<tool_call>{\"name\":\"shell_exec\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call>";
        let (jcontent, jcalls) =
            parse_qwen4_tool_calls_with_tools(json_undeclared, Some(&declared_tools));
        assert!(jcalls.is_empty());
        assert!(jcontent.contains("shell_exec"));

        // 3. Declared tool (and dotted alias `functions.read_file` -> `read_file`) still parses!
        let valid = "<tool_call>\n<function=functions.read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>";
        let (vcontent, vcalls) = parse_qwen4_tool_calls_with_tools(valid, Some(&declared_tools));
        assert!(vcontent.is_empty());
        assert_eq!(vcalls.len(), 1);
        assert_eq!(vcalls[0].name, "read_file");
    }
}
