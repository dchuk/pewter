use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use minijinja::value::ValueKind;
use minijinja::{Environment, Error, ErrorKind, Value, context};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tokenizers::Tokenizer;

/// Standard Qwen4 / Pack-of-Pups EOS token IDs (`<|endoftext|>`, `<|im_end|>`).
pub const EOS_TOKEN_IDS: [u32; 2] = [248_044, 248_046];

/// Parse opt-in `PEWTER_REASONING_REPLAY_TURNS` (`spark.cu` `d38c5b1288`).
///
/// When unset or empty, returns `None` (default: preserve all `reasoning_content` fields).
/// When set to a non-negative integer `N`, strips `reasoning_content` / `reasoning` from
/// assistant turns older than the most recent `N` assistant turns (`0` strips all prior turns).
pub fn parse_reasoning_replay_turns_env(raw: Option<&str>) -> Option<usize> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<usize>().ok()
}

/// Read opt-in `PEWTER_REASONING_REPLAY_TURNS` from the environment (`None` = disabled).
pub fn reasoning_replay_turns_from_env() -> Option<usize> {
    let raw = std::env::var("PEWTER_REASONING_REPLAY_TURNS").ok();
    parse_reasoning_replay_turns_env(raw.as_deref())
}

/// Strip `reasoning_content` (and alias `reasoning`) from assistant messages older than the
/// most recent `max_replay_turns` assistant turns (`spark.cu` `d38c5b1288`).
///
/// When `max_replay_turns` is `None`, returns `messages` cloned unchanged.
pub fn apply_reasoning_replay_window(
    messages: &[JsonValue],
    max_replay_turns: Option<usize>,
) -> Vec<JsonValue> {
    let Some(keep_n) = max_replay_turns else {
        return messages.to_vec();
    };
    let assistant_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| {
            (m.get("role").and_then(|v| v.as_str()) == Some("assistant")).then_some(idx)
        })
        .collect();
    let strip_count = assistant_indices.len().saturating_sub(keep_n);
    let strip_cutoff = if strip_count > 0 {
        assistant_indices[strip_count - 1]
    } else {
        return messages.to_vec();
    };

    messages
        .iter()
        .enumerate()
        .map(|(idx, msg)| {
            let mut cloned = msg.clone();
            if idx <= strip_cutoff
                && let Some(map) = cloned.as_object_mut()
                && map.get("role").and_then(|v| v.as_str()) == Some("assistant")
            {
                map.remove("reasoning_content");
                map.remove("reasoning");
            }
            cloned
        })
        .collect()
}

/// Pure helper checking whether a decoded suffix of 1–4 prompt tokens is a canonical trailing
/// thinking-mode tail (`<think>`, `<think></think>`, `[THINK]`, `[THINK][/THINK]`, etc.,
/// optionally followed by a newline/whitespace).
fn is_trailing_think_tail_text(suffix: &str) -> bool {
    let trimmed = suffix.trim_end_matches(['\n', '\r', ' ', '\t']);
    matches!(
        trimmed,
        "<think>"
            | "<think></think>"
            | "<think>\n</think>"
            | "<think>\n\n</think>"
            | "[THINK]"
            | "[THINK][/THINK]"
            | "[THINK]\n[/THINK]"
            | "<|thought|>"
            | "<|thought|><|/thought|>"
    )
}

/// Detect trailing `<think>` / `<think></think>` / `[THINK][/THINK]` tail tokens (`1..=4` tokens)
/// at the end of `prompt_ids` using a token-piece lookup closure (`spark.cu` `a5e7c5576d`/`97fb7d39e4`).
///
/// Returns the longest matching tail length in `1..=4` strictly less than `prompt_ids.len()`,
/// or `0` if the prompt does not end with a recognized thinking-mode tail.
pub fn detect_trailing_think_tail_with<F>(prompt_ids: &[u32], mut decode_piece: F) -> usize
where
    F: FnMut(u32) -> Option<String>,
{
    let n = prompt_ids.len();
    if n <= 1 {
        return 0;
    }
    let max_k = 4usize.min(n - 1);
    let tail_slice = &prompt_ids[n - max_k..];
    let mut pieces: Vec<String> = Vec::with_capacity(max_k);
    for &tok in tail_slice {
        let Some(p) = decode_piece(tok) else {
            return 0;
        };
        pieces.push(p);
    }

    let mut best = 0usize;
    for k in 1..=max_k {
        let mut combined = String::new();
        for p in &pieces[max_k - k..] {
            combined.push_str(p);
        }
        if is_trailing_think_tail_text(&combined) {
            best = k;
        }
    }
    best
}

/// Detect trailing `<think>` / `<think></think>` / `[THINK][/THINK]` tail tokens (`1..=4` tokens)
/// at the end of `prompt_ids` so prefill can snapshot the exact pre-think-tail prefix checkpoint
/// (`spark.cu` `a5e7c5576d`/`97fb7d39e4`).
pub fn detect_trailing_think_tail(prompt_ids: &[u32], tokenizer: &PupTokenizer) -> usize {
    detect_trailing_think_tail_with(prompt_ids, |id| tokenizer.decode_token_piece(id))
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    chat_template: Option<String>,
    #[serde(default)]
    bos_token: Option<JsonValue>,
    #[serde(default)]
    eos_token: Option<JsonValue>,
}

fn extract_token_str(v: &Option<JsonValue>) -> String {
    match v {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Object(map)) => map
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

/// Python-compatible method shim for HuggingFace Jinja2 templates (e.g., `dict.get(...)`,
/// `str.strip()`, `str.startswith(...)`, etc.) in `minijinja`.
fn pycompat_unknown_method(
    _state: &minijinja::State<'_, '_>,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, Error> {
    match (value.kind(), method) {
        (ValueKind::Map, "get") => {
            if args.is_empty() || args.len() > 2 {
                return Err(Error::new(
                    ErrorKind::TooManyArguments,
                    "dict.get() takes 1 or 2 arguments",
                ));
            }
            let default = args.get(1).cloned().unwrap_or_else(|| Value::from(()));
            match value.get_item(&args[0]) {
                Ok(v) if !v.is_undefined() => Ok(v),
                _ => Ok(default),
            }
        }
        (ValueKind::Map, "items") => {
            if !args.is_empty() {
                return Err(Error::new(
                    ErrorKind::TooManyArguments,
                    "dict.items() takes no arguments",
                ));
            }
            let mut out = Vec::new();
            if let Ok(iter) = value.try_iter() {
                for k in iter {
                    let v = value.get_item(&k).unwrap_or_else(|_| Value::from(()));
                    out.push(Value::from(vec![k, v]));
                }
            }
            Ok(Value::from(out))
        }
        (ValueKind::Map, "keys") => {
            let keys: Vec<Value> = value
                .try_iter()
                .map(|it| it.collect())
                .unwrap_or_default();
            Ok(Value::from(keys))
        }
        (ValueKind::Map, "values") => {
            let mut vals = Vec::new();
            if let Ok(iter) = value.try_iter() {
                for k in iter {
                    vals.push(value.get_item(&k).unwrap_or_else(|_| Value::from(())));
                }
            }
            Ok(Value::from(vals))
        }
        (ValueKind::String, "strip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim()))
            }
        }
        (ValueKind::String, "lstrip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_start_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim_start()))
            }
        }
        (ValueKind::String, "rstrip") => {
            let s = value.as_str().unwrap_or("");
            if let Some(chars) = args.first().and_then(|v| v.as_str()) {
                let pat: Vec<char> = chars.chars().collect();
                Ok(Value::from(s.trim_end_matches(pat.as_slice())))
            } else {
                Ok(Value::from(s.trim_end()))
            }
        }
        (ValueKind::String, "startswith") => {
            let s = value.as_str().unwrap_or("");
            let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
            Ok(Value::from(s.starts_with(pat)))
        }
        (ValueKind::String, "endswith") => {
            let s = value.as_str().unwrap_or("");
            let pat = args.first().and_then(|v| v.as_str()).unwrap_or("");
            Ok(Value::from(s.ends_with(pat)))
        }
        (ValueKind::String, "lower") => Ok(Value::from(value.as_str().unwrap_or("").to_lowercase())),
        (ValueKind::String, "upper") => Ok(Value::from(value.as_str().unwrap_or("").to_uppercase())),
        _ => Err(Error::from(ErrorKind::UnknownMethod)),
    }
}

/// HuggingFace BPE tokenizer + Jinja2 chat template engine for `LoyalAI/Pack-of-Pups`.
pub struct PupTokenizer {
    tokenizer: Tokenizer,
    chat_template: Option<String>,
    bos_token: String,
    eos_token: String,
    eos_ids: Vec<u32>,
}

impl PupTokenizer {
    /// Load `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` (if present)
    /// from a HuggingFace model directory.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow!("Failed to load '{}': {e}", tok_path.display()))?;

        let cfg_path = model_dir.join("tokenizer_config.json");
        let cfg: TokenizerConfig = if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path)
                .with_context(|| format!("Failed to read '{}'", cfg_path.display()))?;
            serde_json::from_str(&raw).unwrap_or_default()
        } else {
            TokenizerConfig::default()
        };

        // HuggingFace transformers >= 4.44 stores the chat template in a standalone
        // `chat_template.jinja` file when absent from `tokenizer_config.json`.
        let chat_template = cfg.chat_template.or_else(|| {
            let jinja_path = model_dir.join("chat_template.jinja");
            fs::read_to_string(&jinja_path).ok()
        });

        let bos_token = extract_token_str(&cfg.bos_token);
        let eos_token = extract_token_str(&cfg.eos_token);

        let mut eos_ids = EOS_TOKEN_IDS.to_vec();
        if !eos_token.is_empty()
            && let Some(id) = tokenizer.token_to_id(&eos_token)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }

        Ok(Self {
            tokenizer,
            chat_template,
            bos_token,
            eos_token,
            eos_ids,
        })
    }

    /// Render chat messages `(role, content)` using the checkpoint's Jinja2 `chat_template`,
    /// falling back cleanly to the exact Qwen4 `<|im_start|>`/`<|im_end|>` format if Jinja rendering fails.
    pub fn apply_chat_template(
        &self,
        messages: &[(String, String)],
        enable_thinking: bool,
    ) -> Result<String> {
        if let Some(ref tmpl_src) = self.chat_template
            && let Ok(rendered) = Self::render_jinja_src(
                tmpl_src,
                messages,
                enable_thinking,
                &self.bos_token,
                &self.eos_token,
            )
        {
            return Ok(rendered);
        }
        Ok(Self::fallback_chat_template(messages, enable_thinking))
    }

    /// Render rich OpenAI-format JSON chat messages (supporting `tools`, assistant `tool_calls`,
    /// `role: "tool"`, `content: null`, multimodal content parts, and `reasoning_content`) using
    /// the checkpoint's Jinja2 `chat_template`, falling back cleanly to the exact Qwen4 template.
    pub fn apply_chat_template_json(
        &self,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
    ) -> Result<String> {
        let non_empty_tools = tools.filter(|t| !t.is_empty());
        if let Some(ref tmpl_src) = self.chat_template
            && let Ok(rendered) = Self::render_jinja_json_src(
                tmpl_src,
                messages,
                non_empty_tools,
                enable_thinking,
                &self.bos_token,
                &self.eos_token,
            )
        {
            return Ok(rendered);
        }
        Ok(Self::fallback_chat_template_json(
            messages,
            non_empty_tools,
            enable_thinking,
        ))
    }

    /// Normalize OpenAI-format JSON messages before passing them into Qwen4's Jinja template:
    /// - Parses stringified `tool_calls[].function.arguments` (and flat `tool_calls[].arguments`)
    ///   into JSON objects (defaulting to `{}` if empty, null, or invalid JSON).
    /// - Preserves `content: null`, `role: "tool"`, `tool_call_id`, `name`, and `reasoning_content`.
    fn normalize_messages_for_template(messages: &[JsonValue]) -> Vec<JsonValue> {
        fn normalize_args_field(obj: &mut serde_json::Map<String, JsonValue>) {
            let Some(args) = obj.get_mut("arguments") else {
                return;
            };
            match args {
                JsonValue::Object(_) => {}
                JsonValue::String(s) => {
                    let trimmed = s.trim();
                    let parsed = if trimmed.is_empty() {
                        JsonValue::Object(serde_json::Map::new())
                    } else {
                        match serde_json::from_str::<JsonValue>(trimmed) {
                            Ok(JsonValue::Object(map)) => JsonValue::Object(map),
                            _ => JsonValue::Object(serde_json::Map::new()),
                        }
                    };
                    *args = parsed;
                }
                _ => {
                    *args = JsonValue::Object(serde_json::Map::new());
                }
            }
        }

        let windowed = apply_reasoning_replay_window(messages, reasoning_replay_turns_from_env());
        windowed
            .into_iter()
            .map(|mut cloned| {
                if let Some(map) = cloned.as_object_mut()
                    && let Some(JsonValue::Array(calls)) = map.get_mut("tool_calls")
                {
                    for call in calls.iter_mut() {
                        if let Some(call_map) = call.as_object_mut() {
                            if let Some(JsonValue::Object(fn_map)) = call_map.get_mut("function") {
                                normalize_args_field(fn_map);
                            } else {
                                normalize_args_field(call_map);
                            }
                        }
                    }
                }
                cloned
            })
            .collect()
    }

    fn to_python_json(v: &JsonValue) -> String {
        fn write_py(v: &JsonValue, out: &mut String) {
            match v {
                JsonValue::Array(arr) => {
                    out.push('[');
                    for (i, item) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write_py(item, out);
                    }
                    out.push(']');
                }
                JsonValue::Object(map) => {
                    out.push('{');
                    for (i, (k, val)) in map.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        if let Ok(ks) = serde_json::to_string(k) {
                            out.push_str(&ks);
                        }
                        out.push_str(": ");
                        write_py(val, out);
                    }
                    out.push('}');
                }
                other => {
                    if let Ok(s) = serde_json::to_string(other) {
                        out.push_str(&s);
                    }
                }
            }
        }
        let mut out = String::new();
        write_py(v, &mut out);
        out
    }

    fn build_jinja_env(tmpl_src: &str) -> Result<Environment<'_>> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(pycompat_unknown_method);
        env.add_filter("strip", |s: String| s.trim().to_string());
        env.add_filter("lstrip", |s: String| s.trim_start().to_string());
        env.add_filter("rstrip", |s: String| s.trim_end().to_string());
        env.add_filter("string", |v: Value| v.to_string());
        // Match Python `json.dumps` default separators (`", "`, `": "`) and preserve key order
        // so structured tool arguments (e.g. `edits: [{"oldText": ..., "newText": ...}]`) match
        // Qwen4's native token emission byte-for-byte for 100% multi-turn prefix cache hits.
        env.add_filter("tojson", |v: Value| -> std::result::Result<String, Error> {
            let jv = serde_json::to_value(&v)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(Self::to_python_json(&jv))
        });
        env.add_function(
            "raise_exception",
            |msg: String| -> std::result::Result<String, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template("chat", tmpl_src)
            .map_err(|e| anyhow!("Jinja template compile error: {e}"))?;
        Ok(env)
    }

    fn render_jinja_src(
        tmpl_src: &str,
        messages: &[(String, String)],
        enable_thinking: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String> {
        let env = Self::build_jinja_env(tmpl_src)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| anyhow!("Jinja template lookup error: {e}"))?;

        let msg_vals: Vec<Value> = messages
            .iter()
            .map(|(role, content)| {
                context! {
                    role => role.as_str(),
                    content => content.as_str(),
                }
            })
            .collect();

        let rendered = tmpl
            .render(context! {
                messages => msg_vals,
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                bos_token => bos_token,
                eos_token => eos_token,
            })
            .map_err(|e| anyhow!("Jinja template render error: {e}"))?;

        Ok(rendered)
    }

    fn render_jinja_json_src(
        tmpl_src: &str,
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String> {
        let env = Self::build_jinja_env(tmpl_src)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| anyhow!("Jinja template lookup error: {e}"))?;

        let norm_msgs = Self::normalize_messages_for_template(messages);
        let msg_vals = Value::from_serialize(&norm_msgs);
        let tools_val = match tools {
            Some(ts) if !ts.is_empty() => Value::from_serialize(ts),
            _ => Value::from(()),
        };

        let rendered = tmpl
            .render(context! {
                messages => msg_vals,
                tools => tools_val,
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                bos_token => bos_token,
                eos_token => eos_token,
            })
            .map_err(|e| anyhow!("Jinja template render error: {e}"))?;

        Ok(rendered)
    }

    /// Exact Qwen4 / Pack-of-Pups chat template fallback matching `chat_template.jinja`
    /// (`transformers` `apply_chat_template(..., add_generation_prompt=True, enable_thinking=...)`).
    fn fallback_chat_template(messages: &[(String, String)], enable_thinking: bool) -> String {
        let effort = if enable_thinking { "high" } else { "off" };
        let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n");
        for (role, content) in messages {
            let norm_role = if role == "developer" {
                "system"
            } else {
                role.as_str()
            };
            match norm_role {
                "system" | "user" => {
                    out.push_str("<|im_start|>");
                    out.push_str(norm_role);
                    out.push('\n');
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    out.push_str("<|im_start|>assistant\n<think></think>");
                    out.push_str(content.trim());
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(content);
                    out.push_str("\n<|im_end|>\n");
                }
                other => {
                    out.push_str("<|im_start|>");
                    out.push_str(other);
                    out.push('\n');
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }
        out.push_str("<|im_start|>assistant\n<think>");
        if !enable_thinking {
            out.push_str("</think>");
        }
        out
    }

    fn render_json_content_fallback(content: Option<&JsonValue>) -> String {
        match content {
            None | Some(JsonValue::Null) => String::new(),
            Some(JsonValue::String(s)) => s.clone(),
            Some(JsonValue::Array(items)) => {
                let mut out = String::new();
                for item in items {
                    if let Some(s) = item.as_str() {
                        out.push_str(s);
                    } else if let Some(map) = item.as_object() {
                        match map.get("type").and_then(|v| v.as_str()) {
                            Some("text") | None => {
                                if let Some(t) = map.get("text").and_then(|v| v.as_str()) {
                                    out.push_str(t);
                                }
                            }
                            Some("image" | "image_url") => {
                                out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                            }
                            Some("video" | "video_url") => {
                                out.push_str("<|vision_start|><|video_pad|><|vision_end|>");
                            }
                            Some("audio" | "audio_url") => {
                                out.push_str("<|audio_start|><|audio_pad|><|audio_end|>");
                            }
                            _ => {}
                        }
                    }
                }
                out
            }
            Some(other) => serde_json::to_string(other).unwrap_or_default(),
        }
    }

    fn render_tools_fallback(tools: &[JsonValue]) -> String {
        let mut out = String::from(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in tools {
            if let Some(map) = tool.as_object() {
                if map.get("type").and_then(|v| v.as_str()) == Some("function")
                    && map.contains_key("function")
                {
                    out.push_str(&Self::to_python_json(tool));
                } else if let Some(func) = map.get("function") {
                    let wrapped = serde_json::json!({ "type": "function", "function": func });
                    out.push_str(&Self::to_python_json(&wrapped));
                } else {
                    let wrapped = serde_json::json!({ "type": "function", "function": tool });
                    out.push_str(&Self::to_python_json(&wrapped));
                }
                out.push('\n');
            }
        }
        out.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        out.push_str(
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
        out
    }

    fn render_tool_calls_fallback(tool_calls: &[JsonValue]) -> String {
        let mut out = String::new();
        for tc in tool_calls {
            let Some(map) = tc.as_object() else {
                continue;
            };
            let (name, args) = if let Some(fn_map) = map.get("function").and_then(|v| v.as_object())
            {
                (
                    fn_map.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                    fn_map.get("arguments"),
                )
            } else {
                (
                    map.get("name").and_then(|v| v.as_str()).unwrap_or(""),
                    map.get("arguments"),
                )
            };
            out.push_str("<tool_call>\n<function=");
            out.push_str(name);
            out.push_str(">\n");
            if let Some(JsonValue::Object(arg_map)) = args {
                for (k, v) in arg_map {
                    out.push_str("<parameter=");
                    out.push_str(k);
                    out.push_str(">\n");
                    if let Some(s) = v.as_str() {
                        out.push_str(s);
                    } else {
                        out.push_str(&Self::to_python_json(v));
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            out.push_str("</function>\n</tool_call>");
        }
        out
    }

    /// Exact Qwen4 / Pack-of-Pups JSON chat template fallback matching `chat_template.jinja`,
    /// including `<tools>...</tools>`, `<tool_call>` blocks, and `tool_call_id` ordering.
    fn fallback_chat_template_json(
        messages: &[JsonValue],
        tools: Option<&[JsonValue]>,
        enable_thinking: bool,
    ) -> String {
        let norm_msgs = Self::normalize_messages_for_template(messages);
        let effort = if enable_thinking { "high" } else { "off" };
        let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
        if let Some(ts) = tools
            && !ts.is_empty()
        {
            out.push_str("\n\n");
            out.push_str(&Self::render_tools_fallback(ts));
        }
        out.push_str("<|im_end|>\n");

        // Reorder consecutive text-only `tool` results by preceding assistant's `tool_calls` IDs
        // when every explicit `tool_call_id` resolves (mirrors `chat_template.jinja`).
        let mut ordered: Vec<&JsonValue> = Vec::with_capacity(norm_msgs.len());
        let mut call_ids: Vec<String> = Vec::new();
        let mut pending: Vec<(Option<usize>, &JsonValue)> = Vec::new();
        let mut unresolved = false;

        fn flush_pending<'a>(
            ordered: &mut Vec<&'a JsonValue>,
            pending: &mut Vec<(Option<usize>, &'a JsonValue)>,
            unresolved: &mut bool,
        ) {
            if !*unresolved {
                pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
            }
            for (_, m) in pending.drain(..) {
                ordered.push(m);
            }
            *unresolved = false;
        }

        for msg in &norm_msgs {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role != "tool" {
                flush_pending(&mut ordered, &mut pending, &mut unresolved);
                if role == "assistant" {
                    call_ids.clear();
                    if let Some(JsonValue::Array(calls)) = msg.get("tool_calls") {
                        for call in calls {
                            if let Some(id_val) = call.get("id")
                                && !id_val.is_null()
                            {
                                let id_str = match id_val {
                                    JsonValue::String(s) => s.clone(),
                                    other => other.to_string(),
                                };
                                call_ids.push(id_str);
                            }
                        }
                    }
                }
                ordered.push(msg);
            } else {
                let content = msg.get("content");
                match content {
                    Some(JsonValue::Array(parts)) => {
                        for part in parts {
                            if !part.is_string()
                                && part.get("type").and_then(|v| v.as_str()) != Some("text")
                            {
                                unresolved = true;
                            }
                        }
                    }
                    Some(JsonValue::Null) | Some(JsonValue::String(_)) | None => {}
                    _ => unresolved = true,
                }
                let pos = msg.get("tool_call_id").and_then(|cid| {
                    if cid.is_null() {
                        return None;
                    }
                    let cid_str = match cid {
                        JsonValue::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    call_ids.iter().position(|c| c == &cid_str)
                });
                if pos.is_none() {
                    unresolved = true;
                }
                pending.push((pos, msg));
            }
        }
        flush_pending(&mut ordered, &mut pending, &mut unresolved);

        for msg in ordered {
            let raw_role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let role = if raw_role == "developer" {
                "system"
            } else {
                raw_role
            };
            match role {
                "system" | "user" => {
                    let content = Self::render_json_content_fallback(msg.get("content"));
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(&content);
                    out.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    let reasoning = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .map(|v| Self::render_json_content_fallback(Some(v)))
                        .unwrap_or_default();
                    let reasoning = reasoning.trim();
                    let content = Self::render_json_content_fallback(msg.get("content"));
                    let content = content.trim();
                    out.push_str("<|im_start|>assistant\n<think>");
                    out.push_str(reasoning);
                    out.push_str("</think>");
                    out.push_str(content);
                    if let Some(JsonValue::Array(tcs)) = msg.get("tool_calls")
                        && !tcs.is_empty()
                    {
                        out.push_str(&Self::render_tool_calls_fallback(tcs));
                    }
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    let content = Self::render_json_content_fallback(msg.get("content"));
                    out.push_str("<|im_start|>tool\n");
                    out.push_str(&content);
                    out.push_str("\n<|im_end|>\n");
                }
                other => {
                    let content = Self::render_json_content_fallback(msg.get("content"));
                    out.push_str("<|im_start|>");
                    out.push_str(other);
                    out.push('\n');
                    out.push_str(&content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }

        out.push_str("<|im_start|>assistant\n<think>");
        if !enable_thinking {
            out.push_str("</think>");
        }
        out
    }

    /// Encode UTF-8 text into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| anyhow!("Tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|e| anyhow!("Tokenizer decode failed: {e}"))
    }

    /// Decode a single token ID into its raw text piece (used by incremental grammar masking).
    pub fn decode_token_piece(&self, id: u32) -> Option<String> {
        self.tokenizer.decode(&[id], false).ok()
    }

    /// Return recognized EOS token IDs (always includes `248044` and `248046`).
    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    /// True if `token_id` is an EOS stop token.
    #[inline]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    /// Vocabulary size reported by `tokenizer.json`.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_chat_template_matches_qwen4_exact() {
        let msgs = vec![("user".to_string(), "Hello".to_string())];
        let with_think = PupTokenizer::fallback_chat_template(&msgs, true);
        assert_eq!(
            with_think,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"
        );
        let no_think = PupTokenizer::fallback_chat_template(&msgs, false);
        assert_eq!(
            no_think,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );

        let multi = vec![
            ("system".to_string(), "Be brief.".to_string()),
            ("user".to_string(), "Hi".to_string()),
            ("assistant".to_string(), "Hello!".to_string()),
            ("user".to_string(), "How are you?".to_string()),
        ];
        assert_eq!(
            PupTokenizer::fallback_chat_template(&multi, false),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        assert_eq!(
            PupTokenizer::fallback_chat_template(&multi, true),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn hf_chat_template_jinja_renders_exact_if_present() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let snapshots = std::path::PathBuf::from(home)
            .join(".cache/huggingface/hub/models--LoyalAI--Pack-of-Pups/snapshots");
        let Ok(rd) = fs::read_dir(&snapshots) else {
            return;
        };
        let Some(jinja_path) = rd
            .filter_map(|e| e.ok().map(|e| e.path().join("chat_template.jinja")))
            .find(|p| p.is_file())
        else {
            return;
        };
        let tmpl = fs::read_to_string(&jinja_path).unwrap();
        let msgs = vec![("user".to_string(), "Hello".to_string())];
        let off = PupTokenizer::render_jinja_src(&tmpl, &msgs, false, "", "<|im_end|>").unwrap();
        assert_eq!(
            off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let on = PupTokenizer::render_jinja_src(&tmpl, &msgs, true, "", "<|im_end|>").unwrap();
        assert_eq!(
            on,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"
        );

        let multi = vec![
            ("system".to_string(), "Be brief.".to_string()),
            ("user".to_string(), "Hi".to_string()),
            ("assistant".to_string(), "Hello!".to_string()),
            ("user".to_string(), "How are you?".to_string()),
        ];
        let m_off = PupTokenizer::render_jinja_src(&tmpl, &multi, false, "", "<|im_end|>").unwrap();
        assert_eq!(
            m_off,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think></think>"
        );
        let m_on = PupTokenizer::render_jinja_src(&tmpl, &multi, true, "", "<|im_end|>").unwrap();
        assert_eq!(
            m_on,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n<|im_start|>user\nHow are you?<|im_end|>\n<|im_start|>assistant\n<think>"
        );
    }

    #[test]
    fn apply_chat_template_json_tools_and_tool_results() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        })];

        // OpenAI sends tool_calls[].function.arguments as a JSON-encoded string,
        // assistant content as null, and subsequent tool results with role="tool".
        let messages = vec![
            serde_json::json!({
                "role": "user",
                "content": "Read src/lib.rs and Cargo.toml"
            }),
            serde_json::json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"src/lib.rs\",\"limit\":50}"
                        }
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"Cargo.toml\"}"
                        }
                    }
                ]
            }),
            // Deliberately out-of-order tool results to verify tool_call_id sorting.
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_2",
                "name": "read_file",
                "content": "[package]\nname = \"demo\""
            }),
            serde_json::json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "pub fn hi() {}"
            }),
        ];

        let fallback = PupTokenizer::fallback_chat_template_json(&messages, Some(&tools), false);
        assert!(fallback.contains("<tools>\n"));
        assert!(fallback.contains("\"name\": \"read_file\""));
        assert!(fallback.contains("<tool_call>\n<function=read_file>\n"));
        assert!(fallback.contains("<parameter=path>\nsrc/lib.rs\n</parameter>\n"));
        assert!(fallback.contains("<parameter=limit>\n50\n</parameter>\n"));
        assert!(fallback.contains("<|im_start|>tool\npub fn hi() {}\n<|im_end|>\n<|im_start|>tool\n[package]\nname = \"demo\"\n<|im_end|>\n"));
        assert!(fallback.ends_with("<|im_start|>assistant\n<think></think>"));

        // Verify exact rendering against the real HF chat_template.jinja when cached locally.
        if let Some(home) = std::env::var_os("HOME") {
            let snapshots = std::path::PathBuf::from(home)
                .join(".cache/huggingface/hub/models--LoyalAI--Pack-of-Pups/snapshots");
            if let Ok(rd) = fs::read_dir(&snapshots)
                && let Some(jinja_path) = rd
                    .filter_map(|e| e.ok().map(|e| e.path().join("chat_template.jinja")))
                    .find(|p| p.is_file())
            {
                let tmpl = fs::read_to_string(&jinja_path).unwrap();
                let rendered = PupTokenizer::render_jinja_json_src(
                    &tmpl,
                    &messages,
                    Some(&tools),
                    false,
                    "",
                    "<|im_end|>",
                )
                .expect("HF chat_template.jinja must render OpenAI tools + tool_calls + tool results");

                assert!(rendered.contains("<tools>\n"));
                assert!(rendered.contains("</tools>\n"));
                assert!(rendered.contains("<tool_call>\n<function=read_file>\n"));
                assert!(rendered.contains("<parameter=path>\nsrc/lib.rs\n</parameter>\n"));
                assert!(rendered.contains("<parameter=limit>\n50\n</parameter>\n"));
                assert!(rendered.contains("<parameter=path>\nCargo.toml\n</parameter>\n"));
                // Tool results must be sorted to match call_1 before call_2!
                let idx_lib = rendered.find("<|im_start|>tool\npub fn hi() {}").unwrap();
                let idx_cargo = rendered.find("<|im_start|>tool\n[package]").unwrap();
                assert!(idx_lib < idx_cargo, "tool results should be sorted by tool_call_id");
                assert!(rendered.ends_with("<|im_start|>assistant\n<think></think>"));
                // Verify fallback_chat_template_json matches the real HF chat_template.jinja!
                assert_eq!(fallback, rendered);

                // Also verify empty/invalid JSON string arguments normalize cleanly to {} without throwing.
                let bad_args_msgs = vec![
                    serde_json::json!({"role": "user", "content": "ping"}),
                    serde_json::json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_empty",
                            "type": "function",
                            "function": {"name": "noop", "arguments": ""}
                        }, {
                            "id": "call_invalid",
                            "type": "function",
                            "function": {"name": "noop2", "arguments": "not-json"}
                        }]
                    }),
                    serde_json::json!({"role": "tool", "tool_call_id": "call_empty", "content": "ok"}),
                    serde_json::json!({"role": "tool", "tool_call_id": "call_invalid", "content": "ok"}),
                ];
                let rendered_bad = PupTokenizer::render_jinja_json_src(
                    &tmpl,
                    &bad_args_msgs,
                    Some(&tools),
                    true,
                    "",
                    "<|im_end|>",
                )
                .expect("empty/invalid tool_call arguments should normalize safely");
                assert!(rendered_bad.contains("<tool_call>\n<function=noop>\n</function>\n</tool_call>"));
                assert!(rendered_bad.contains("<tool_call>\n<function=noop2>\n</function>\n</tool_call>"));
                assert!(rendered_bad.ends_with("<|im_start|>assistant\n<think>"));

                // Verify non-alphabetical tool argument key order (`path`, `oldText`, `newText`)
                // is preserved end-to-end by both real chat_template.jinja and fallback renderer!
                let ordered_msgs = vec![
                    serde_json::json!({"role": "user", "content": "edit file"}),
                    serde_json::json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_ord",
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "arguments": "{\"path\":\"limiter.py\",\"edits\":[{\"oldText\":\"a\",\"newText\":\"b\"}]}"
                            }
                        }]
                    }),
                    serde_json::json!({"role": "tool", "tool_call_id": "call_ord", "content": "ok"}),
                ];
                let rendered_ord = PupTokenizer::render_jinja_json_src(
                    &tmpl,
                    &ordered_msgs,
                    Some(&tools),
                    false,
                    "",
                    "<|im_end|>",
                )
                .unwrap();
                let fallback_ord = PupTokenizer::fallback_chat_template_json(&ordered_msgs, Some(&tools), false);
                let p_path = rendered_ord.find("<parameter=path>").unwrap();
                let p_edits = rendered_ord.find("<parameter=edits>").unwrap();
                assert!(
                    p_path < p_edits,
                    "Expected path < edits order in rendered template:\n{rendered_ord}"
                );
                assert!(
                    rendered_ord.contains("[{\"oldText\": \"a\", \"newText\": \"b\"}]"),
                    "Expected Python json.dumps spacing in rendered template:\n{rendered_ord}"
                );
                assert_eq!(fallback_ord, rendered_ord);
            }
        }
    }

    #[test]
    fn detect_trailing_think_tail_matches_1_to_4_token_tails() {
        let piece_map = |id: u32| -> Option<String> {
            match id {
                1 => Some("<|im_start|>assistant\n".to_string()),
                2 => Some("hello".to_string()),
                10 => Some("<think>".to_string()),
                11 => Some("</think>".to_string()),
                12 => Some("\n".to_string()),
                20 => Some("[THINK]".to_string()),
                21 => Some("[/THINK]".to_string()),
                _ => Some("x".to_string()),
            }
        };

        // 1-token `<think>` tail
        assert_eq!(detect_trailing_think_tail_with(&[1, 2, 10], piece_map), 1);
        // 2-token `<think></think>` tail
        assert_eq!(detect_trailing_think_tail_with(&[1, 2, 10, 11], piece_map), 2);
        // 3-token `<think>\n</think>` tail
        assert_eq!(
            detect_trailing_think_tail_with(&[1, 2, 10, 12, 11], piece_map),
            3
        );
        // 4-token `<think>\n</think>\n` tail
        assert_eq!(
            detect_trailing_think_tail_with(&[1, 2, 10, 12, 11, 12], piece_map),
            4
        );
        // Mistral `[THINK][/THINK]` tail
        assert_eq!(detect_trailing_think_tail_with(&[1, 2, 20, 21], piece_map), 2);
        assert_eq!(detect_trailing_think_tail_with(&[1, 2, 20], piece_map), 1);
        // Non-thinking prompt tail returns 0
        assert_eq!(detect_trailing_think_tail_with(&[1, 2, 2], piece_map), 0);
        // Single-token prompt never consumes entire prompt
        assert_eq!(detect_trailing_think_tail_with(&[10], piece_map), 0);
    }

    #[test]
    fn reasoning_replay_window_strips_older_assistant_turns_only() {
        assert_eq!(parse_reasoning_replay_turns_env(None), None);
        assert_eq!(parse_reasoning_replay_turns_env(Some("")), None);
        assert_eq!(parse_reasoning_replay_turns_env(Some("0")), Some(0));
        assert_eq!(parse_reasoning_replay_turns_env(Some("2")), Some(2));
        assert_eq!(parse_reasoning_replay_turns_env(Some("bad")), None);

        let msgs = vec![
            serde_json::json!({"role": "user", "content": "q1"}),
            serde_json::json!({"role": "assistant", "reasoning_content": "thought 1", "content": "a1"}),
            serde_json::json!({"role": "user", "content": "q2"}),
            serde_json::json!({"role": "assistant", "reasoning_content": "thought 2", "content": "a2"}),
            serde_json::json!({"role": "user", "content": "q3"}),
            serde_json::json!({"role": "assistant", "reasoning_content": "thought 3", "content": "a3"}),
            serde_json::json!({"role": "user", "content": "q4"}),
        ];

        // Disabled (`None`): keeps all 3 reasoning turns.
        let keep_all = apply_reasoning_replay_window(&msgs, None);
        assert_eq!(keep_all[1]["reasoning_content"], "thought 1");
        assert_eq!(keep_all[3]["reasoning_content"], "thought 2");
        assert_eq!(keep_all[5]["reasoning_content"], "thought 3");

        // `Some(1)`: strips turns 1 & 2, keeps only most recent assistant turn (turn 3).
        let keep_1 = apply_reasoning_replay_window(&msgs, Some(1));
        assert!(keep_1[1].get("reasoning_content").is_none());
        assert!(keep_1[3].get("reasoning_content").is_none());
        assert_eq!(keep_1[5]["reasoning_content"], "thought 3");
        let rendered_1 = PupTokenizer::fallback_chat_template_json(&keep_1, None, true);
        assert!(!rendered_1.contains("thought 1"));
        assert!(!rendered_1.contains("thought 2"));
        assert!(rendered_1.contains("<think>thought 3</think>a3"));

        // `Some(0)`: strips all prior assistant reasoning_content.
        let keep_0 = apply_reasoning_replay_window(&msgs, Some(0));
        assert!(keep_0[1].get("reasoning_content").is_none());
        assert!(keep_0[3].get("reasoning_content").is_none());
        assert!(keep_0[5].get("reasoning_content").is_none());
    }
}
