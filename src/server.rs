//! OpenAI-Compatible HTTP & SSE Inference Server (`axum 0.8`)
//!
//! Backend-agnostic server exposing:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (`stream: true` SSE and `stream: false` JSON, including
//!   `tools`, `tool_choice`, `stop`, `enable_thinking`, `chat_template_kwargs.enable_thinking`,
//!   Qwen4 `<tool_call>` parsing, `reasoning_content`, `usage`, and `timings`)

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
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

/// Normalized generation request handed from the HTTP layer to an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenRequest {
    pub messages: Vec<(String, String)>,
    pub raw_messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub stop: Vec<String>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub enable_thinking: bool,
    pub use_dflash: bool,
}

/// Incremental text / stats chunk streamed from an [`InferenceBackend`].
#[derive(Debug, Clone)]
pub struct GenChunk {
    pub text: String,
    pub finish_reason: Option<String>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub tok_per_sec: f64,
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

/// Extract optional `<think>...</think>` reasoning, visible content, and Qwen4 XML / JSON
/// tool calls from an assistant completion.
pub fn parse_assistant_output(
    text: &str,
    tools: Option<&[Value]>,
    enable_thinking: bool,
) -> ParsedAssistantOutput {
    let (reasoning_content, body) = extract_thinking(text, enable_thinking);
    let (content, tool_calls) = extract_tool_calls_from_body(body, tools);
    ParsedAssistantOutput {
        content,
        reasoning_content,
        tool_calls,
    }
}

fn extract_thinking(text: &str, enable_thinking: bool) -> (Option<String>, &str) {
    let trimmed_start = text.trim_start();
    if let Some(after_open) = trimmed_start.strip_prefix(THINK_OPEN) {
        if let Some(close_idx) = after_open.find(THINK_CLOSE) {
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
    // emits reasoning directly followed by `</think>`.
    if enable_thinking && let Some(close_idx) = text.find(THINK_CLOSE) {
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
        for key in ["anyOf", "oneOf"] {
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

fn lookup_param_schema(
    tools: Option<&[Value]>,
    fn_name: &str,
    param_name: &str,
) -> SchemaTypeHints {
    let mut hints = SchemaTypeHints::default();
    let Some(tools) = tools else {
        return hints;
    };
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
        if let Some(prop) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|props| props.get(param_name))
        {
            hints.record_schema(prop);
        }
        break;
    }
    hints
}

fn coerce_parameter_value(raw: &str, hints: &SchemaTypeHints) -> Value {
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
        }
        if hints.allows_number
            && let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
        {
            return Value::Number(n);
        }
        if hints.allows_array
            && trimmed.starts_with('[')
            && trimmed.ends_with(']')
            && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed)
        {
            return Value::Array(arr);
        }
        if hints.allows_object
            && trimmed.starts_with('{')
            && trimmed.ends_with('}')
            && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed)
        {
            return Value::Object(map);
        }
        if hints.allows_string {
            return Value::String(raw.to_string());
        }
        // Fallback for non-string schemas if model emitted valid JSON literal.
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            return v;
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
        return val;
    }
    if raw == trimmed
        && !trimmed.is_empty()
        && let Ok(Value::Number(n)) = serde_json::from_str::<Value>(trimmed)
    {
        return Value::Number(n);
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

fn parse_qwen4_xml_block(block: &str, tools: Option<&[Value]>) -> Vec<(String, String)> {
    const FN_OPEN: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_OPEN: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let mut parsed = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_fn) = block[cursor..].find(FN_OPEN) {
        let fn_start = cursor + rel_fn + FN_OPEN.len();
        let Some(rel_gt) = block[fn_start..].find('>') else {
            break;
        };
        let fn_name = block[fn_start..fn_start + rel_gt].trim();
        let body_start = fn_start + rel_gt + 1;
        let Some(fn_end) = find_closing_function(block, body_start) else {
            break;
        };
        let fn_body = &block[body_start..fn_end];
        cursor = fn_end + FN_CLOSE.len();

        if fn_name.is_empty() {
            continue;
        }

        let mut args_map = serde_json::Map::new();
        let mut p_cursor = 0usize;
        while let Some(rel_p) = fn_body[p_cursor..].find(PARAM_OPEN) {
            let p_name_start = p_cursor + rel_p + PARAM_OPEN.len();
            let Some(rel_p_gt) = fn_body[p_name_start..].find('>') else {
                break;
            };
            let param_name = fn_body[p_name_start..p_name_start + rel_p_gt].trim();
            let val_start = p_name_start + rel_p_gt + 1;
            let Some(val_end) = find_closing_parameter(fn_body, val_start) else {
                break;
            };
            let raw_val = strip_single_boundary_newlines(&fn_body[val_start..val_end]);
            p_cursor = val_end + PARAM_CLOSE.len();

            if !param_name.is_empty() {
                let hints = lookup_param_schema(tools, fn_name, param_name);
                let coerced = coerce_parameter_value(raw_val, &hints);
                args_map.insert(param_name.to_string(), coerced);
            }
        }

        let args_json =
            serde_json::to_string(&Value::Object(args_map)).unwrap_or_else(|_| "{}".to_string());
        parsed.push((fn_name.to_string(), args_json));
    }

    parsed
}

fn parse_json_tool_call_block(block: &str) -> Vec<(String, String)> {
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
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let args_str = match fn_obj.get("arguments") {
            Some(Value::Object(map)) => serde_json::to_string(map).unwrap_or_else(|_| "{}".into()),
            Some(Value::String(s)) => {
                let st = s.trim();
                if st.is_empty() {
                    "{}".to_string()
                } else if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(st) {
                    serde_json::to_string(&map).unwrap_or_else(|_| "{}".into())
                } else {
                    st.to_string()
                }
            }
            _ => "{}".to_string(),
        };
        out.push((name.to_string(), args_str));
    }
    out
}

fn parse_tool_call_inner(inner: &str, tools: Option<&[Value]>) -> Vec<(String, String)> {
    let xml_calls = parse_qwen4_xml_block(inner, tools);
    if !xml_calls.is_empty() {
        return xml_calls;
    }
    parse_json_tool_call_block(inner)
}

fn extract_tool_calls_from_body(
    body: &str,
    tools: Option<&[Value]>,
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
            let calls = parse_tool_call_inner(inner, tools);
            if !calls.is_empty() {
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
            // Unclosed `<tool_call>` at EOF: only accept if it contains a complete `</function>`
            // followed only by whitespace.
            let tail = &body[inner_start..];
            if let Some(fn_end) = tail.rfind("</function>") {
                let after = tail[fn_end + "</function>".len()..].trim();
                if after.is_empty() {
                    let calls = parse_tool_call_inner(tail, tools);
                    if !calls.is_empty() {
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
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    use_dflash: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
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
        let payload = ChatCompletionChunk {
            id: self.req_id.clone(),
            object: "chat.completion.chunk",
            created: self.created,
            model: self.model.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta,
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
            self.push_delta_event(
                ChatDelta {
                    role,
                    content,
                    ..Default::default()
                },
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
                        let parsed = parse_tool_call_inner(inner, self.tools.as_deref());
                        let full_block = self.tool_buf[..block_end].to_string();
                        let remaining = self.tool_buf[block_end..].to_string();
                        self.tool_buf.clear();

                        if !parsed.is_empty() {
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
                    if let Some(inner) = rem.strip_prefix(TOOL_CALL_OPEN) {
                        let parsed = if inner
                            .rfind("</function>")
                            .is_some_and(|i| inner[i + "</function>".len()..].trim().is_empty())
                        {
                            parse_tool_call_inner(inner, self.tools.as_deref())
                        } else {
                            Vec::new()
                        };
                        if !parsed.is_empty() {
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

        let final_reason = if self.emitted_tool_calls > 0 {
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
// Router & Handlers
// =============================================================================

#[derive(Clone)]
struct ServerState {
    backend: Arc<dyn InferenceBackend>,
    started_unix: u64,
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

fn error_response(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
        }
    });
    (status, Json(body)).into_response()
}

/// Build the OpenAI-compatible `axum::Router` (useful for tests or custom listeners).
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    let state = ServerState {
        backend,
        started_unix: unix_timestamp(),
    };
    Router::new()
        .route("/health", get(handle_health))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .with_state(state)
}

/// Bind `addr` (e.g. `"127.0.0.1:8080"` or `"0.0.0.0:8000"`) and serve the OpenAI-compatible API.
pub async fn serve_openai(addr: &str, backend: Arc<dyn InferenceBackend>) -> Result<()> {
    let app = build_router(backend);
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("Failed to bind OpenAI HTTP server on '{addr}'"))?;
    axum::serve(listener, app)
        .await
        .context("OpenAI HTTP server exited with error")?;
    Ok(())
}

async fn handle_health() -> Json<Value> {
    Json(json!({ "status": "ok" }))
}

async fn handle_models(State(state): State<ServerState>) -> Json<Value> {
    let model_id = state.backend.model_id();
    Json(json!({
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": state.started_unix,
                "owned_by": "pups-metal"
            }
        ]
    }))
}

async fn handle_chat_completions(
    State(state): State<ServerState>,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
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

    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
        .unwrap_or(false);

    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS)
        .max(1);

    let tools_active = req
        .tools
        .as_ref()
        .is_some_and(|t| !t.is_empty())
        && !is_tool_choice_none(req.tool_choice.as_ref());

    let effective_tools = if tools_active {
        req.tools.clone()
    } else {
        None
    };

    let stop = parse_stop_sequences(req.stop.as_ref());

    let raw_messages: Vec<Value> = req
        .messages
        .iter()
        .filter_map(|m| serde_json::to_value(m).ok())
        .collect();

    let messages: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| {
            let text = m.content.as_text();
            (m.role, text)
        })
        .collect();

    let gen_req = GenRequest {
        messages,
        raw_messages,
        tools: effective_tools.clone(),
        tool_choice: req.tool_choice,
        stop,
        max_tokens,
        temperature: req.temperature.unwrap_or(DEFAULT_TEMPERATURE),
        top_p: req.top_p.unwrap_or(DEFAULT_TOP_P),
        enable_thinking,
        use_dflash: req.use_dflash.unwrap_or(true),
    };

    let req_id = next_completion_id();
    let created = unix_timestamp();
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let (tx, mut rx) = mpsc::unbounded_channel::<Result<GenChunk>>();
    let backend = Arc::clone(&state.backend);
    let t0 = Instant::now();

    tokio::task::spawn_blocking(move || {
        let tx_err = tx.clone();
        if let Err(err) = backend.generate_stream(gen_req, tx) {
            let _ = tx_err.send(Err(err));
        }
    });

    if is_stream {
        let init = SseState::new(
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
                        let data = json!({
                            "error": {
                                "message": format!("{err:#}"),
                                "type": "server_error",
                            }
                        })
                        .to_string();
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

        Sse::new(sse_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut full_text = String::new();
        let mut finish_reason: Option<String> = None;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut tok_per_sec = 0.0f64;

        while let Some(item) = rx.recv().await {
            match item {
                Ok(chunk) => {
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

        let (content_out, reasoning_out, tool_calls_out, final_finish) = if tools_active {
            let parsed = parse_assistant_output(
                &full_text,
                effective_tools.as_deref(),
                enable_thinking,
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
                (
                    content,
                    parsed.reasoning_content,
                    Some(wire_calls),
                    "tool_calls".to_string(),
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
        Json(resp).into_response()
    }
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
                }));
            }
            let _ = tx.send(Ok(GenChunk {
                text: String::new(),
                finish_reason: Some("stop".to_string()),
                prompt_tokens: 42,
                completion_tokens: self.chunks.len(),
                tok_per_sec: 120.0,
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
                    }));
                }
                let _ = tx.send(Ok(GenChunk {
                    text: String::new(),
                    finish_reason: Some("stop".to_string()),
                    prompt_tokens: 20,
                    completion_tokens: 10,
                    tok_per_sec: 90.0,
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
}
