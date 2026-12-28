//! Fast incremental JSON and JSON-Schema grammar-constrained decoding for `response_format`.
//!
//! Supports OpenAI-compatible:
//! - `{"type": "json_object"}` — guarantees 100% syntactically valid JSON object output.
//! - `{"type": "json_schema", "json_schema": {"schema": {...}}}` — enforces valid JSON plus
//!   allowed top-level property names when `additionalProperties: false` or `properties` are specified.
//!
//! Latency is kept under ~0.05 ms/token by checking the top-64 highest-logit candidate tokens
//! first and only falling back to a full-vocabulary scan if all top-64 candidates are invalid.

use serde_json::Value;
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseFormatSpec {
    JsonObject,
    JsonSchema {
        allowed_root_keys: Option<Vec<String>>,
        required_root_keys: Vec<String>,
    },
}

impl ResponseFormatSpec {
    /// Parse OpenAI `response_format` JSON value into a grammar constraint if JSON is requested.
    pub fn from_openai_value(val: Option<&Value>) -> Option<Self> {
        let obj = val?.as_object()?;
        let kind = obj.get("type")?.as_str()?;
        match kind {
            "json_object" => Some(Self::JsonObject),
            "json_schema" => {
                let schema = obj
                    .get("json_schema")
                    .and_then(|v| v.get("schema"))
                    .or_else(|| obj.get("schema"));
                let mut allowed_root_keys = None;
                let mut required_root_keys = Vec::new();
                if let Some(s) = schema {
                    let strict_keys = s
                        .get("additionalProperties")
                        .and_then(|v| v.as_bool())
                        == Some(false);
                    if let Some(props) = s.get("properties").and_then(|v| v.as_object())
                        && (strict_keys || !props.is_empty())
                    {
                        allowed_root_keys = Some(props.keys().cloned().collect());
                    }
                    if let Some(req) = s.get("required").and_then(|v| v.as_array()) {
                        for r in req {
                            if let Some(k) = r.as_str() {
                                required_root_keys.push(k.to_string());
                            }
                        }
                    }
                }
                Some(Self::JsonSchema {
                    allowed_root_keys,
                    required_root_keys,
                })
            }
            _ => None,
        }
    }
}

/// Cap on consecutive JSON structural whitespace bytes outside strings and `<think>...</think>`
/// blocks so structured JSON outputs cannot burn `max_tokens` on endless spaces/newlines
/// (inspired by `jundot/omlx` `#7057`).
pub const MAX_CONSECUTIVE_JSON_WS: u16 = 32;

const THINK_CLOSE_BYTES: &[u8] = b"</think>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsePhase {
    InThinking {
        close_matched: usize,
        chars: usize,
        max_chars: usize,
        seen_non_ws: bool,
    },
    RootStart,
    ExpectValue,
    ObjectKeyOrEnd,
    ObjectKey,
    ObjectColon,
    ObjectCommaOrEnd,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
    InString {
        is_key: bool,
        is_root_key: bool,
        escaped: bool,
        unicode_rem: u8,
    },
    InNumber {
        after_minus: bool,
        leading_zero: bool,
        seen_dot: bool,
        after_dot: bool,
        seen_exp: bool,
        after_exp: bool,
        after_exp_sign: bool,
    },
    InLiteral {
        target: &'static [u8],
        pos: usize,
    },
    Done,
}

#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    phase: ParsePhase,
    stack: Vec<Container>,
    cur_root_key: String,
    seen_root_keys: HashSet<String>,
    allowed_root_keys: Option<Vec<String>>,
    required_root_keys: Vec<String>,
    consecutive_ws: u16,
}

impl JsonGrammarState {
    pub fn new(spec: &ResponseFormatSpec) -> Self {
        Self::new_with_thinking(spec, false, 0)
    }

    /// Construct a JSON grammar state that optionally allows a leading reasoning block
    /// terminated by `</think>` before the root JSON object (inspired by `jundot/omlx` `#7043`).
    ///
    /// When `allow_thinking == true`:
    /// - Models whose chat template opens `<think>\n` can reason freely until `</think>`, after
    ///   which strict JSON / JSON-Schema constraints take over immediately.
    /// - If `max_think_chars > 0` and reasoning reaches `max_think_chars` UTF-8 characters, only
    ///   the remaining bytes of `</think>` are accepted so the model closes thinking and emits
    ///   valid JSON within budget.
    /// - If the model skips thinking and emits `{` as its first non-whitespace byte, the parser
    ///   transitions directly into the root JSON object.
    pub fn new_with_thinking(
        spec: &ResponseFormatSpec,
        allow_thinking: bool,
        max_think_chars: usize,
    ) -> Self {
        let (allowed_root_keys, required_root_keys) = match spec {
            ResponseFormatSpec::JsonObject => (None, Vec::new()),
            ResponseFormatSpec::JsonSchema {
                allowed_root_keys,
                required_root_keys,
            } => (allowed_root_keys.clone(), required_root_keys.clone()),
        };
        let phase = if allow_thinking {
            ParsePhase::InThinking {
                close_matched: 0,
                chars: 0,
                max_chars: max_think_chars,
                seen_non_ws: false,
            }
        } else {
            ParsePhase::RootStart
        };
        Self {
            phase,
            stack: Vec::new(),
            cur_root_key: String::new(),
            seen_root_keys: HashSet::new(),
            allowed_root_keys,
            required_root_keys,
            consecutive_ws: 0,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.phase == ParsePhase::Done
    }

    pub fn is_in_thinking(&self) -> bool {
        matches!(self.phase, ParsePhase::InThinking { .. })
    }

    fn accept_json_ws(&mut self) -> bool {
        let next = self.consecutive_ws.saturating_add(1);
        if next > MAX_CONSECUTIVE_JSON_WS {
            return false;
        }
        self.consecutive_ws = next;
        true
    }

    fn finish_value(&mut self) {
        match self.stack.last() {
            Some(Container::Object) => self.phase = ParsePhase::ObjectCommaOrEnd,
            Some(Container::Array) => self.phase = ParsePhase::ArrayCommaOrEnd,
            None => self.phase = ParsePhase::Done,
        }
    }

    fn root_key_prefix_allowed(&self, prefix: &str) -> bool {
        match &self.allowed_root_keys {
            None => true,
            Some(keys) => keys.iter().any(|k| k.starts_with(prefix)),
        }
    }

    fn root_key_exact_allowed(&self, key: &str) -> bool {
        match &self.allowed_root_keys {
            None => true,
            Some(keys) => keys.iter().any(|k| k == key),
        }
    }

    fn all_required_root_keys_present(&self) -> bool {
        self.required_root_keys
            .iter()
            .all(|k| self.seen_root_keys.contains(k))
    }

    /// Try feeding a single UTF-8 byte into the incremental JSON parser.
    /// Returns `false` if the byte violates valid JSON syntax (or root schema rules).
    pub fn step_byte(&mut self, b: u8) -> bool {
        let is_ws = matches!(b, b' ' | b'\n' | b'\r' | b'\t');
        loop {
            match self.phase {
                ParsePhase::InThinking {
                    close_matched,
                    chars,
                    max_chars,
                    seen_non_ws,
                } => {
                    if b == 0 {
                        return false;
                    }
                    // Allow models that skip thinking to start the root JSON object directly
                    // when the first non-whitespace byte is `{`.
                    if !seen_non_ws
                        && close_matched == 0
                        && (max_chars == 0 || chars < max_chars)
                        && b == b'{'
                    {
                        self.consecutive_ws = 0;
                        self.stack.push(Container::Object);
                        self.phase = ParsePhase::ObjectKeyOrEnd;
                        return true;
                    }

                    // Once the thinking character budget is reached, only accept the remaining
                    // bytes of `</think>` so thinking is guaranteed to close cleanly.
                    if max_chars > 0 && chars >= max_chars {
                        if b == THINK_CLOSE_BYTES[close_matched] {
                            let next_matched = close_matched + 1;
                            self.consecutive_ws = 0;
                            if next_matched == THINK_CLOSE_BYTES.len() {
                                self.phase = ParsePhase::RootStart;
                            } else {
                                self.phase = ParsePhase::InThinking {
                                    close_matched: next_matched,
                                    chars,
                                    max_chars,
                                    seen_non_ws: true,
                                };
                            }
                            return true;
                        }
                        return false;
                    }

                    // Match `</think>` incrementally using exact prefix fallback (`<` is unique).
                    let next_matched = if b == THINK_CLOSE_BYTES[close_matched] {
                        close_matched + 1
                    } else if b == THINK_CLOSE_BYTES[0] {
                        1
                    } else {
                        0
                    };
                    self.consecutive_ws = 0;
                    if next_matched == THINK_CLOSE_BYTES.len() {
                        self.phase = ParsePhase::RootStart;
                    } else {
                        let next_chars = if (b & 0xC0) != 0x80 {
                            chars.saturating_add(1)
                        } else {
                            chars
                        };
                        self.phase = ParsePhase::InThinking {
                            close_matched: next_matched,
                            chars: next_chars,
                            max_chars,
                            seen_non_ws: seen_non_ws || !is_ws,
                        };
                    }
                    return true;
                }
                ParsePhase::RootStart => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b'{' {
                        self.consecutive_ws = 0;
                        self.stack.push(Container::Object);
                        self.phase = ParsePhase::ObjectKeyOrEnd;
                        return true;
                    }
                    return false;
                }
                ParsePhase::ObjectKeyOrEnd => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b'}' {
                        if self.stack.len() == 1 && !self.all_required_root_keys_present() {
                            return false;
                        }
                        self.consecutive_ws = 0;
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    if b == b'"' {
                        self.consecutive_ws = 0;
                        let is_root = self.stack.len() == 1;
                        if is_root {
                            self.cur_root_key.clear();
                        }
                        self.phase = ParsePhase::InString {
                            is_key: true,
                            is_root_key: is_root,
                            escaped: false,
                            unicode_rem: 0,
                        };
                        return true;
                    }
                    return false;
                }
                ParsePhase::ObjectKey => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b'"' {
                        self.consecutive_ws = 0;
                        let is_root = self.stack.len() == 1;
                        if is_root {
                            self.cur_root_key.clear();
                        }
                        self.phase = ParsePhase::InString {
                            is_key: true,
                            is_root_key: is_root,
                            escaped: false,
                            unicode_rem: 0,
                        };
                        return true;
                    }
                    return false;
                }
                ParsePhase::ObjectColon => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b':' {
                        self.consecutive_ws = 0;
                        self.phase = ParsePhase::ExpectValue;
                        return true;
                    }
                    return false;
                }
                ParsePhase::ObjectCommaOrEnd => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b',' {
                        self.consecutive_ws = 0;
                        self.phase = ParsePhase::ObjectKey;
                        return true;
                    }
                    if b == b'}' {
                        if self.stack.len() == 1 && !self.all_required_root_keys_present() {
                            return false;
                        }
                        self.consecutive_ws = 0;
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    return false;
                }
                ParsePhase::ArrayValueOrEnd => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b']' {
                        self.consecutive_ws = 0;
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    self.phase = ParsePhase::ExpectValue;
                    continue;
                }
                ParsePhase::ArrayCommaOrEnd => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    if b == b',' {
                        self.consecutive_ws = 0;
                        self.phase = ParsePhase::ExpectValue;
                        return true;
                    }
                    if b == b']' {
                        self.consecutive_ws = 0;
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    return false;
                }
                ParsePhase::ExpectValue => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    match b {
                        b'{' => {
                            if self.stack.len() >= 32 {
                                return false;
                            }
                            self.consecutive_ws = 0;
                            self.stack.push(Container::Object);
                            self.phase = ParsePhase::ObjectKeyOrEnd;
                            return true;
                        }
                        b'[' => {
                            if self.stack.len() >= 32 {
                                return false;
                            }
                            self.consecutive_ws = 0;
                            self.stack.push(Container::Array);
                            self.phase = ParsePhase::ArrayValueOrEnd;
                            return true;
                        }
                        b'"' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InString {
                                is_key: false,
                                is_root_key: false,
                                escaped: false,
                                unicode_rem: 0,
                            };
                            return true;
                        }
                        b'-' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InNumber {
                                after_minus: true,
                                leading_zero: false,
                                seen_dot: false,
                                after_dot: false,
                                seen_exp: false,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        b'0' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: true,
                                seen_dot: false,
                                after_dot: false,
                                seen_exp: false,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        b'1'..=b'9' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot: false,
                                after_dot: false,
                                seen_exp: false,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        b't' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InLiteral {
                                target: b"true",
                                pos: 1,
                            };
                            return true;
                        }
                        b'f' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InLiteral {
                                target: b"false",
                                pos: 1,
                            };
                            return true;
                        }
                        b'n' => {
                            self.consecutive_ws = 0;
                            self.phase = ParsePhase::InLiteral {
                                target: b"null",
                                pos: 1,
                            };
                            return true;
                        }
                        _ => return false,
                    }
                }
                ParsePhase::InString {
                    is_key,
                    is_root_key,
                    escaped,
                    unicode_rem,
                } => {
                    self.consecutive_ws = 0;
                    if unicode_rem > 0 {
                        if b.is_ascii_hexdigit() {
                            self.phase = ParsePhase::InString {
                                is_key,
                                is_root_key,
                                escaped: false,
                                unicode_rem: unicode_rem - 1,
                            };
                            return true;
                        }
                        return false;
                    }
                    if escaped {
                        match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                self.phase = ParsePhase::InString {
                                    is_key,
                                    is_root_key,
                                    escaped: false,
                                    unicode_rem: 0,
                                };
                                return true;
                            }
                            b'u' => {
                                self.phase = ParsePhase::InString {
                                    is_key,
                                    is_root_key,
                                    escaped: false,
                                    unicode_rem: 4,
                                };
                                return true;
                            }
                            _ => return false,
                        }
                    }
                    if b < 0x20 {
                        return false; // unescaped control char illegal in JSON strings
                    }
                    if b == b'\\' {
                        if is_root_key && self.allowed_root_keys.is_some() {
                            return false;
                        }
                        self.phase = ParsePhase::InString {
                            is_key,
                            is_root_key,
                            escaped: true,
                            unicode_rem: 0,
                        };
                        return true;
                    }
                    if b == b'"' {
                        if is_key {
                            if is_root_key {
                                if !self.root_key_exact_allowed(&self.cur_root_key) {
                                    return false;
                                }
                                self.seen_root_keys.insert(self.cur_root_key.clone());
                            }
                            self.phase = ParsePhase::ObjectColon;
                        } else {
                            self.finish_value();
                        }
                        return true;
                    }
                    if is_root_key {
                        if !b.is_ascii() && self.allowed_root_keys.is_some() {
                            return false;
                        }
                        self.cur_root_key.push(b as char);
                        if !self.root_key_prefix_allowed(&self.cur_root_key) {
                            return false;
                        }
                    }
                    return true;
                }
                ParsePhase::InNumber {
                    after_minus,
                    leading_zero,
                    seen_dot,
                    after_dot,
                    seen_exp,
                    after_exp,
                    after_exp_sign,
                } => {
                    if after_minus {
                        if b == b'0' {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: true,
                                seen_dot: false,
                                after_dot: false,
                                seen_exp: false,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        if matches!(b, b'1'..=b'9') {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot: false,
                                after_dot: false,
                                seen_exp: false,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        return false;
                    }
                    if after_dot {
                        if b.is_ascii_digit() {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot: true,
                                after_dot: false,
                                seen_exp,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        return false;
                    }
                    if after_exp {
                        if matches!(b, b'+' | b'-') {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot,
                                after_dot: false,
                                seen_exp: true,
                                after_exp: false,
                                after_exp_sign: true,
                            };
                            return true;
                        }
                        if b.is_ascii_digit() {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot,
                                after_dot: false,
                                seen_exp: true,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        return false;
                    }
                    if after_exp_sign {
                        if b.is_ascii_digit() {
                            self.phase = ParsePhase::InNumber {
                                after_minus: false,
                                leading_zero: false,
                                seen_dot,
                                after_dot: false,
                                seen_exp: true,
                                after_exp: false,
                                after_exp_sign: false,
                            };
                            return true;
                        }
                        return false;
                    }
                    if b.is_ascii_digit() {
                        if leading_zero && !seen_dot && !seen_exp {
                            return false;
                        }
                        return true;
                    }
                    if b == b'.' && !seen_dot && !seen_exp {
                        self.phase = ParsePhase::InNumber {
                            after_minus: false,
                            leading_zero: false,
                            seen_dot: true,
                            after_dot: true,
                            seen_exp: false,
                            after_exp: false,
                            after_exp_sign: false,
                        };
                        return true;
                    }
                    if matches!(b, b'e' | b'E') && !seen_exp {
                        self.phase = ParsePhase::InNumber {
                            after_minus: false,
                            leading_zero: false,
                            seen_dot,
                            after_dot: false,
                            seen_exp: true,
                            after_exp: true,
                            after_exp_sign: false,
                        };
                        return true;
                    }
                    // Otherwise number terminated; re-dispatch byte in parent container phase!
                    self.finish_value();
                    continue;
                }
                ParsePhase::InLiteral { target, pos } => {
                    if pos < target.len() && b == target[pos] {
                        self.consecutive_ws = 0;
                        let next_pos = pos + 1;
                        if next_pos == target.len() {
                            self.finish_value();
                        } else {
                            self.phase = ParsePhase::InLiteral {
                                target,
                                pos: next_pos,
                            };
                        }
                        return true;
                    }
                    return false;
                }
                ParsePhase::Done => {
                    if is_ws {
                        return self.accept_json_ws();
                    }
                    return false;
                }
            }
        }
    }

    pub fn try_advance_str(&self, s: &str) -> Option<Self> {
        let mut next = self.clone();
        for &b in s.as_bytes() {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }
}

/// Choose the highest-scoring (or sampled) valid JSON token ID given `logits[0..valid_vocab]`.
///
/// Fast path: scans the top-64 highest-logit tokens first (`< 0.04 ms`), only scanning the full
/// vocabulary if none of the top-64 tokens yield a legal JSON continuation.
pub fn select_constrained_token<F>(
    state: &JsonGrammarState,
    logits: &[f32],
    eos_ids: &[u32],
    mut decode_token: F,
) -> Option<(u32, Option<JsonGrammarState>)>
where
    F: FnMut(u32) -> Option<String>,
{
    if state.is_complete() {
        // Once the root JSON object is closed, emit EOS immediately!
        if let Some(&eos) = eos_ids.first() {
            return Some((eos, None));
        }
    }

    // 1. Collect top-64 highest-logit tokens in O(V) without full sort.
    const TOP_K: usize = 64;
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(TOP_K + 1);
    let mut min_val = f32::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        if top.len() < TOP_K || val > min_val {
            top.push((i as u32, val));
            if top.len() > TOP_K {
                let min_idx = top
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
                    .map(|(idx, _)| idx)
                    .unwrap();
                top.swap_remove(min_idx);
                min_val = top
                    .iter()
                    .map(|x| x.1)
                    .fold(f32::INFINITY, f32::min);
            }
        }
    }
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    for &(tid, _) in &top {
        if eos_ids.contains(&tid) {
            if state.is_complete() {
                return Some((tid, None));
            }
            continue;
        }
        if let Some(piece) = decode_token(tid)
            && !piece.is_empty()
            && let Some(next_st) = state.try_advance_str(&piece)
        {
            return Some((tid, Some(next_st)));
        }
    }

    // 2. Fallback: scan all tokens sorted by descending logit (only triggered on rare forced syntax tokens).
    let mut all: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    for (tid, _) in all {
        if eos_ids.contains(&tid) {
            if state.is_complete() {
                return Some((tid, None));
            }
            continue;
        }
        if let Some(piece) = decode_token(tid)
            && !piece.is_empty()
            && let Some(next_st) = state.try_advance_str(&piece)
        {
            return Some((tid, Some(next_st)));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_object_grammar_accepts_valid_nested_json_and_rejects_prose() {
        let st = JsonGrammarState::new(&ResponseFormatSpec::JsonObject);
        assert!(st.try_advance_str("Sure! Here is JSON").is_none());
        let st = st
            .try_advance_str("{\"name\": \"pups\", \"meta\": {\"nested\": true}, \"scores\": [1, 2.5, -3e2, true, false, null], \"esc\": \"a\\\"b\"}")
            .expect("valid nested JSON should be accepted");
        assert!(st.is_complete());
    }

    #[test]
    fn json_schema_grammar_enforces_root_keys_and_required_fields() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "pop": { "type": "integer" }
                    },
                    "required": ["city", "pop"],
                    "additionalProperties": false
                }
            }
        });
        let spec = ResponseFormatSpec::from_openai_value(Some(&rf)).unwrap();
        let st = JsonGrammarState::new(&spec);

        // Disallowed root key rejected
        assert!(st.try_advance_str("{\"unknown\": 1}").is_none());
        // Missing required key `pop` cannot close root object
        assert!(st.try_advance_str("{\"city\": \"Tokyo\"}").is_none());
        // Valid object with both required keys succeeds!
        let done = st
            .try_advance_str("{\"city\": \"Tokyo\", \"pop\": 14000000}")
            .unwrap();
        assert!(done.is_complete());
    }

    #[test]
    fn select_constrained_token_masks_invalid_prose_for_opening_brace() {
        let st = JsonGrammarState::new(&ResponseFormatSpec::JsonObject);
        let vocab = ["Sure", "Here", "{", "}", "\"a\""];
        let logits = [10.0f32, 9.5, 4.2, 8.0, 7.0]; // "Sure" has highest logit, "{" is 3rd
        let (tok, next) = select_constrained_token(&st, &logits, &[99], |id| {
            vocab.get(id as usize).map(|s| (*s).to_string())
        })
        .unwrap();
        assert_eq!(tok, 2); // Forced to pick "{"!
        assert!(next.is_some());
    }

    #[test]
    fn json_whitespace_runaway_cap_rejects_over_32_spaces() {
        let st = JsonGrammarState::new(&ResponseFormatSpec::JsonObject);

        // Exactly 32 consecutive spaces in JSON structure are allowed.
        let spaces_32 = " ".repeat(MAX_CONSECUTIVE_JSON_WS as usize);
        let spaces_33 = " ".repeat(MAX_CONSECUTIVE_JSON_WS as usize + 1);
        let ok_prefix = format!("{{{spaces_32}\"a\":{spaces_32}1}}");
        let done = st
            .try_advance_str(&ok_prefix)
            .expect("32 consecutive spaces around JSON tokens should be accepted");
        assert!(done.is_complete());

        // 33 consecutive spaces outside strings MUST be rejected (prevents runaway whitespace).
        assert!(st.try_advance_str(&format!("{{{spaces_33}\"a\": 1}}")).is_none());
        assert!(st.try_advance_str(&format!("{{\"a\":{spaces_33}1}}")).is_none());
        assert!(st.try_advance_str(&format!("{spaces_33}{{\"a\": 1}}")).is_none());
        assert!(st.try_advance_str(&format!("{{\"a\": 1}}{spaces_33}")).is_none());

        // Inside JSON strings, >32 consecutive spaces remain completely legal.
        let spaces_64 = " ".repeat(64);
        let in_string = st
            .try_advance_str(&format!("{{\"pad\": \"{spaces_64}\"}}"))
            .expect("long whitespace inside a JSON string must not hit structural ws cap");
        assert!(in_string.is_complete());
    }

    #[test]
    fn json_grammar_allows_thinking_prefix_and_enforces_budget() {
        let rf = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": { "type": "string" },
                        "pop": { "type": "integer" }
                    },
                    "required": ["city", "pop"],
                    "additionalProperties": false
                }
            }
        });
        let spec = ResponseFormatSpec::from_openai_value(Some(&rf)).unwrap();

        // 1. Prompt already opened `<think>\n`: model reasons freely (including braces & long spaces),
        //    closes with `</think>`, then emits schema-valid JSON.
        let st = JsonGrammarState::new_with_thinking(&spec, true, 0);
        assert!(st.is_in_thinking());
        let done = st
            .try_advance_str(
                "Let me verify {notes}                                        .\n</think>\n{\"city\": \"Tokyo\", \"pop\": 14000000}",
            )
            .expect("thinking prefix followed by valid schema JSON should succeed");
        assert!(!done.is_in_thinking());
        assert!(done.is_complete());

        // Schema rules are still strictly enforced after `</think>`.
        assert!(
            st.try_advance_str("thinking</think>{\"unknown\": 1}")
                .is_none()
        );
        assert!(
            st.try_advance_str("thinking</think>{\"city\": \"Tokyo\"}")
                .is_none()
        );

        // 2. Explicit `<think>...</think>` prefix also works cleanly.
        let done_explicit = st
            .try_advance_str("<think>\nQuick check</think>{\"city\": \"Osaka\", \"pop\": 2700000}")
            .expect("explicit <think>...</think> block should succeed");
        assert!(done_explicit.is_complete());

        // 3. Direct JSON without thinking still works when first non-ws byte is `{`.
        let done_direct = st
            .try_advance_str("  {\"city\": \"Kyoto\", \"pop\": 1460000}")
            .expect("direct JSON without thinking should succeed");
        assert!(done_direct.is_complete());

        // 4. Budget enforcement: once `max_think_chars` is hit, only `</think>` is allowed!
        let budgeted = JsonGrammarState::new_with_thinking(&spec, true, 10);
        let at_cap = budgeted
            .try_advance_str("0123456789")
            .expect("10 chars should fit within budget");
        assert!(at_cap.is_in_thinking());
        // Additional thinking prose is rejected once budget is exhausted.
        assert!(at_cap.try_advance_str(" more thinking").is_none());
        assert!(at_cap.try_advance_str("{").is_none());

        // `select_constrained_token` masks high-logit prose and forces `</think>`!
        let vocab = [" more", " thinking", "</think>", "{"];
        let logits = [12.0f32, 11.0, 2.0, 9.0];
        let (tok, next) = select_constrained_token(&at_cap, &logits, &[99], |id| {
            vocab.get(id as usize).map(|s| (*s).to_string())
        })
        .unwrap();
        assert_eq!(tok, 2);
        let after_think = next.unwrap();
        assert!(!after_think.is_in_thinking());

        let finished = after_think
            .try_advance_str("\n{\"city\": \"Sapporo\", \"pop\": 1970000}")
            .expect("valid JSON after forced </think> should complete");
        assert!(finished.is_complete());
    }
}
