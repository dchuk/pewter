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
            && let Ok(rendered) =
                Self::render_jinja_src(tmpl_src, messages, enable_thinking, &self.bos_token, &self.eos_token)
        {
            return Ok(rendered);
        }
        Ok(Self::fallback_chat_template(messages, enable_thinking))
    }

    fn render_jinja_src(
        tmpl_src: &str,
        messages: &[(String, String)],
        enable_thinking: bool,
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(pycompat_unknown_method);
        env.add_filter("strip", |s: String| s.trim().to_string());
        env.add_filter("lstrip", |s: String| s.trim_start().to_string());
        env.add_filter("rstrip", |s: String| s.trim_end().to_string());
        env.add_function("raise_exception", |msg: String| -> std::result::Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });

        env.add_template("chat", tmpl_src)
            .map_err(|e| anyhow!("Jinja template compile error: {e}"))?;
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
}
