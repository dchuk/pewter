//! Opt-in Thinking-Spiral Early-Stop Leash (`--think-leash` / `PEWTER_THINK_LEASH=1`),
//! inspired by `LocalMaxxer/engine/src/leash.rs`.
//!
//! Reasoning models occasionally get trapped in circular self-doubt loops inside `<think>...</think>`
//! ("Wait, let me double-check... Actually, hold on... Wait, no..."). When enabled, [`ThinkLeashDetector`]
//! watches incremental tokens ONLY while inside an open `<think>` block and trips when:
//! 1. Self-doubt reversal phrases repeat `>= max_reversals` times after `min_chars_before_check`,
//! 2. An identical normalized thought sentence repeats `>= max_repeated_sentences` times, or
//! 3. Raw reasoning length exceeds `max_think_chars`.
//!
//! Once tripped, callers cleanly close the thinking block (`\n</think>\n`) and let the model
//! immediately emit its final answer instead of wasting tokens or timing out.
//! Disabled by default so standard greedy/speculative benchmarks remain 100% bit-exact.

use std::collections::{HashMap, VecDeque};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Phrases strongly correlated with reasoning-model circular self-doubt spirals.
const REVERSAL_MARKERS: &[&str] = &[
    "wait,",
    "wait...",
    "wait —",
    "wait -",
    "wait a second",
    "wait a minute",
    "no, wait",
    "actually,",
    "actually no",
    "hmm,",
    "hmm...",
    "hold on",
    "let me re-check",
    "let me recheck",
    "let me double-check",
    "let me double check",
    "let me verify again",
    "let me reconsider",
    "let's rethink",
    "let me rethink",
    "am i overthinking",
    "i'm overthinking",
    "i am overthinking",
    "on the other hand",
    "or maybe",
];

/// Configuration for [`ThinkLeashDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkLeashConfig {
    pub enabled: bool,
    pub max_reversals: usize,
    pub max_repeated_sentences: usize,
    pub max_think_chars: usize,
    pub min_chars_before_check: usize,
}

impl Default for ThinkLeashConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_reversals: 5,
            max_repeated_sentences: 2,
            max_think_chars: 12_000,
            min_chars_before_check: 240,
        }
    }
}

impl ThinkLeashConfig {
    /// Load default setting from `PEWTER_THINK_LEASH=1|true|yes|on` (off by default).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = std::env::var("PEWTER_THINK_LEASH") {
            let v = raw.trim().to_ascii_lowercase();
            cfg.enabled = matches!(v.as_str(), "1" | "true" | "yes" | "on");
        }
        if let Ok(raw) = std::env::var("PEWTER_THINK_LEASH_MAX_REVERSALS")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            cfg.max_reversals = n.max(2);
        }
        if let Ok(raw) = std::env::var("PEWTER_THINK_LEASH_MAX_CHARS")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            cfg.max_think_chars = n.max(256);
        }
        cfg
    }

    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }
}

/// Default reserved answer tokens when `--thinking-answer-room` / `PEWTER_THINKING_ANSWER_ROOM`
/// is unset (`0` = disabled).
pub const DEFAULT_THINKING_ANSWER_ROOM: usize = 0;

/// Parse `PEWTER_THINKING_ANSWER_ROOM` (`0` disables; default `0`).
pub fn thinking_answer_room_from_env() -> usize {
    std::env::var("PEWTER_THINKING_ANSWER_ROOM")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_THINKING_ANSWER_ROOM)
}

/// Diagnostic payload returned the moment [`ThinkLeashDetector`] trips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkLeashTrip {
    pub reason: String,
    pub reversals: usize,
    pub think_chars: usize,
}

/// Incremental reasoning-spiral detector operating on streamed text deltas
/// and optional token-ID streams for long verbatim block-repeat detection.
pub struct ThinkLeashDetector {
    cfg: ThinkLeashConfig,
    answer_room: usize,
    in_think: bool,
    closed: bool,
    tripped: bool,
    think_chars: usize,
    reversals: usize,
    pending: String,
    sentence_counts: HashMap<u64, usize>,
    verbatim: VerbatimLoopDetector,
}

impl ThinkLeashDetector {
    /// Create a new detector.
    ///
    /// Pass `prompt_starts_in_think = true` when the chat template already opened `<think>`
    /// at the end of the prompt (as Qwen4 / Pack-of-Pups does when `enable_thinking = true`).
    pub fn new(cfg: ThinkLeashConfig, prompt_starts_in_think: bool) -> Self {
        Self {
            cfg,
            answer_room: DEFAULT_THINKING_ANSWER_ROOM,
            in_think: prompt_starts_in_think,
            closed: false,
            tripped: false,
            think_chars: 0,
            reversals: 0,
            pending: String::new(),
            sentence_counts: HashMap::new(),
            verbatim: VerbatimLoopDetector::default(),
        }
    }

    /// Reserve `answer_room` trailing tokens out of `max_tokens` for the visible answer:
    /// if the model is still inside `<think>` when remaining tokens reach `<= answer_room`,
    /// [`Self::check_answer_room`] trips cleanly so the caller injects `</think>`.
    pub fn with_answer_room(mut self, answer_room: usize) -> Self {
        self.answer_room = answer_room;
        self
    }

    /// Configured reserved answer-room token count (`0` = disabled).
    #[inline]
    pub fn answer_room(&self) -> usize {
        self.answer_room
    }

    /// Returns `true` if the detector is currently inside an open `<think>` block.
    #[inline]
    pub fn is_in_think(&self) -> bool {
        self.in_think && !self.closed && !self.tripped
    }

    /// Returns `true` if the detector is active (spiral leash or answer-room reservation)
    /// and has not yet seen `</think>` or tripped.
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.cfg.enabled || self.answer_room > 0) && !self.closed && !self.tripped
    }

    /// Check whether `remaining_tokens` has reached the configured `answer_room` reserve
    /// while still inside an open `<think>` block. Returns `Some(ThinkLeashTrip)` once
    /// and disarms the detector so the caller can cleanly inject `</think>` and finish the answer.
    pub fn check_answer_room(&mut self, remaining_tokens: usize) -> Option<ThinkLeashTrip> {
        if self.answer_room == 0 || !self.in_think || self.closed || self.tripped {
            return None;
        }
        if remaining_tokens <= self.answer_room {
            self.tripped = true;
            self.in_think = false;
            self.closed = true;
            self.pending.clear();
            return Some(ThinkLeashTrip {
                reason: format!(
                    "thinking answer-room reached (remaining={} <= reserve={})",
                    remaining_tokens, self.answer_room
                ),
                reversals: self.reversals,
                think_chars: self.think_chars,
            });
        }
        None
    }

    /// Feed an incremental decoded text delta. Returns `Some(ThinkLeashTrip)` on the exact delta
    /// that triggers the leash; subsequent calls return `None`.
    pub fn feed_delta(&mut self, delta: &str) -> Option<ThinkLeashTrip> {
        if !self.is_active() || delta.is_empty() {
            return None;
        }

        self.pending.push_str(delta);

        // If we haven't entered `<think>` yet, scan for `<think>`.
        if !self.in_think {
            if let Some(open_idx) = self.pending.find(THINK_OPEN) {
                self.in_think = true;
                let after = open_idx + THINK_OPEN.len();
                self.pending.drain(..after);
            } else {
                // Keep only a small tail so a `<think>` split across tokens is still caught.
                if self.pending.len() > THINK_OPEN.len() * 2 {
                    let keep_from = self.pending.len() - THINK_OPEN.len();
                    let safe = floor_char_boundary(&self.pending, keep_from);
                    self.pending.drain(..safe);
                }
                return None;
            }
        }

        // Did the model close `</think>` naturally?
        if self.pending.contains(THINK_CLOSE) {
            self.in_think = false;
            self.closed = true;
            self.pending.clear();
            return None;
        }

        self.think_chars += delta.chars().count();

        // When only `answer_room` is active (spiral leash disabled), track `<think>`/`</think>`
        // boundaries in O(1) memory without triggering reversal or char-cap trips.
        if !self.cfg.enabled {
            if self.pending.len() > THINK_CLOSE.len() * 2 {
                let keep_from = self.pending.len() - THINK_CLOSE.len();
                let safe = floor_char_boundary(&self.pending, keep_from);
                self.pending.drain(..safe);
            }
            return None;
        }

        // Drain completed sentences/lines inside `<think>` and analyze each.
        while let Some(split_pos) = find_sentence_boundary(&self.pending) {
            let sentence: String = self.pending.drain(..=split_pos).collect();
            if let Some(trip) = self.inspect_sentence(&sentence) {
                self.tripped = true;
                self.in_think = false;
                self.closed = true;
                return Some(trip);
            }
        }

        // Hard character safety cap inside open `<think>`.
        if self.think_chars >= self.cfg.max_think_chars {
            self.tripped = true;
            self.in_think = false;
            self.closed = true;
            return Some(ThinkLeashTrip {
                reason: format!(
                    "thinking length cap reached ({} >= {} chars)",
                    self.think_chars, self.cfg.max_think_chars
                ),
                reversals: self.reversals,
                think_chars: self.think_chars,
            });
        }

        None
    }

    /// Feed a generated token ID while inside `<think>` to catch repeating token blocks
    /// (including long 129–512-token 3× verbatim loops; `Kryzern/ember-engine` `9025d7d0`).
    /// Returns `Some(ThinkLeashTrip)` once on the exact token that completes the repeat.
    pub fn feed_token(&mut self, token_id: u32) -> Option<ThinkLeashTrip> {
        if !self.cfg.enabled || !self.in_think || self.closed || self.tripped {
            return None;
        }
        if let Some(hit) = self.verbatim.push_token(token_id) {
            self.tripped = true;
            self.in_think = false;
            self.closed = true;
            self.pending.clear();
            return Some(ThinkLeashTrip {
                reason: format!(
                    "verbatim token block loop ({}x {}-token block)",
                    hit.repeats, hit.block_len
                ),
                reversals: self.reversals,
                think_chars: self.think_chars,
            });
        }
        None
    }

    /// Feed a batch of generated token IDs (e.g. a verified speculative block) into the
    /// verbatim block-repeat detector.
    pub fn feed_tokens(&mut self, tokens: &[u32]) -> Option<ThinkLeashTrip> {
        for &tok in tokens {
            if let Some(trip) = self.feed_token(tok) {
                return Some(trip);
            }
        }
        None
    }

    fn inspect_sentence(&mut self, raw: &str) -> Option<ThinkLeashTrip> {
        let trimmed = raw.trim();
        if trimmed.len() < 4 {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();

        // 1. Self-doubt / circular-reconsideration reversal markers.
        if REVERSAL_MARKERS.iter().any(|m| lower.contains(m)) {
            self.reversals += 1;
            if self.think_chars >= self.cfg.min_chars_before_check
                && self.reversals >= self.cfg.max_reversals
            {
                return Some(ThinkLeashTrip {
                    reason: format!(
                        "self-doubt spiral ({} reversals in {} chars)",
                        self.reversals, self.think_chars
                    ),
                    reversals: self.reversals,
                    think_chars: self.think_chars,
                });
            }
        }

        // 2. Repeated normalized thought sentence (catches verbatim reasoning loops).
        let norm = normalize_sentence(&lower);
        if norm.len() >= 24 {
            let h = fnv1a64(norm.as_bytes());
            let cnt = self.sentence_counts.entry(h).or_insert(0);
            *cnt += 1;
            if self.think_chars >= self.cfg.min_chars_before_check
                && *cnt >= self.cfg.max_repeated_sentences
            {
                return Some(ThinkLeashTrip {
                    reason: format!(
                        "repeated thought sentence ({}x in {} chars)",
                        *cnt, self.think_chars
                    ),
                    reversals: self.reversals,
                    think_chars: self.think_chars,
                });
            }
        }

        None
    }
}

fn find_sentence_boundary(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(b, b'\n' | b'.' | b'!' | b'?') {
            // Avoid splitting decimal numbers like `3.14` or ellipses `...` prematurely.
            if b == b'.' {
                let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                let next_digit = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
                if prev_digit && next_digit {
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i + 1] == b'.' {
                    continue;
                }
            }
            return Some(i);
        }
    }
    None
}

fn normalize_sentence(lower: &str) -> String {
    let mut out = String::with_capacity(lower.len());
    let mut last_space = true;
    for ch in lower.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a64_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn fnv1a64_framed(h: u64, bytes: &[u8]) -> u64 {
    let h = fnv1a64_update(h, &(bytes.len() as u64).to_le_bytes());
    fnv1a64_update(h, bytes)
}

// =============================================================================
// Verbatim Token-Block Repeat Detector (1..=512 tokens, 3x repeats)
// Inspired by `Kryzern/ember-engine` `9025d7d0`
// =============================================================================

/// Default minimum repeating block length in tokens checked by [`VerbatimLoopDetector`].
pub const VERBATIM_MIN_BLOCK_TOKENS: usize = 8;

/// Default maximum repeating block length in tokens (extended from 128 to 512 tokens so
/// multi-paragraph / long-code-block 3× reasoning or generation loops trip reliably).
pub const VERBATIM_MAX_BLOCK_TOKENS: usize = 512;

/// Default number of consecutive identical block occurrences required to trip.
pub const VERBATIM_DEFAULT_REPEATS: usize = 3;

/// Configuration for [`VerbatimLoopDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerbatimLoopConfig {
    pub min_block_len: usize,
    pub max_block_len: usize,
    pub min_repeats: usize,
}

impl Default for VerbatimLoopConfig {
    fn default() -> Self {
        Self {
            min_block_len: VERBATIM_MIN_BLOCK_TOKENS,
            max_block_len: VERBATIM_MAX_BLOCK_TOKENS,
            min_repeats: VERBATIM_DEFAULT_REPEATS,
        }
    }
}

/// Diagnostic payload returned when [`VerbatimLoopDetector`] catches an exact repeating block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerbatimLoopHit {
    pub block_len: usize,
    pub repeats: usize,
}

/// Exact zero-false-positive rolling token-block repetition detector covering both short
/// blocks (`8..=128` tokens) and long blocks (`129..=512` tokens, 3× consecutive repeats).
#[derive(Debug, Clone)]
pub struct VerbatimLoopDetector {
    cfg: VerbatimLoopConfig,
    tokens: Vec<u32>,
    max_history: usize,
}

impl Default for VerbatimLoopDetector {
    fn default() -> Self {
        Self::new(VerbatimLoopConfig::default())
    }
}

impl VerbatimLoopDetector {
    pub fn new(cfg: VerbatimLoopConfig) -> Self {
        let min_block_len = cfg.min_block_len.max(1);
        let max_block_len = cfg.max_block_len.max(min_block_len);
        let min_repeats = cfg.min_repeats.max(2);
        let required_tail = max_block_len.saturating_mul(min_repeats);
        let max_history = required_tail.saturating_add(max_block_len);
        Self {
            cfg: VerbatimLoopConfig {
                min_block_len,
                max_block_len,
                min_repeats,
            },
            tokens: Vec::with_capacity(required_tail.min(2048)),
            max_history,
        }
    }

    #[inline]
    pub fn config(&self) -> VerbatimLoopConfig {
        self.cfg
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
    }

    /// Push one token ID and check whether the trailing tokens now form `min_repeats`
    /// consecutive identical copies of any block length in `min_block_len..=max_block_len`.
    pub fn push_token(&mut self, token_id: u32) -> Option<VerbatimLoopHit> {
        self.tokens.push(token_id);
        let req_tail = self.cfg.max_block_len.saturating_mul(self.cfg.min_repeats);
        if self.tokens.len() > self.max_history {
            let drain_n = self.tokens.len() - req_tail;
            self.tokens.drain(..drain_n);
        }

        let n = self.tokens.len();
        let reps = self.cfg.min_repeats;
        let max_l = self.cfg.max_block_len.min(n / reps);
        if max_l < self.cfg.min_block_len {
            return None;
        }

        let last = token_id;
        for block_len in self.cfg.min_block_len..=max_l {
            // Fast O(1) boundary pre-filter: last token and first token of every repeated block
            // must match before running the exact slice comparison.
            let mut boundaries_match = true;
            let first = self.tokens[n - block_len];
            for r in 1..reps {
                let end_idx = n - 1 - r * block_len;
                let start_idx = n - (r + 1) * block_len;
                if self.tokens[end_idx] != last || self.tokens[start_idx] != first {
                    boundaries_match = false;
                    break;
                }
            }
            if !boundaries_match {
                continue;
            }

            let tail = &self.tokens[n - block_len..n];
            let mut all_equal = true;
            for r in 1..reps {
                let start = n - (r + 1) * block_len;
                if &self.tokens[start..start + block_len] != tail {
                    all_equal = false;
                    break;
                }
            }
            if all_equal {
                return Some(VerbatimLoopHit {
                    block_len,
                    repeats: reps,
                });
            }
        }
        None
    }

    /// Push a slice of token IDs, returning the first [`VerbatimLoopHit`] encountered.
    pub fn push_tokens(&mut self, token_ids: &[u32]) -> Option<VerbatimLoopHit> {
        for &tok in token_ids {
            if let Some(hit) = self.push_token(tok) {
                return Some(hit);
            }
        }
        None
    }
}

// =============================================================================
// Cross-Tool Multi-Turn Loop Detector (`antirez/ds4` `c3800535`)
// =============================================================================

#[inline]
fn is_word_boundary_before(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || (!bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_')
}

#[inline]
fn is_word_boundary_after(bytes: &[u8], idx: usize) -> bool {
    idx >= bytes.len() || (!bytes[idx].is_ascii_alphanumeric() && bytes[idx] != b'_')
}

fn match_iso_timestamp(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `YYYY-MM-DD[T| ]HH:MM:SS(.frac)?(Z|[+-]HH:?MM)?`
    if i + 19 > bytes.len() || !is_word_boundary_before(bytes, i) {
        return None;
    }
    let b = &bytes[i..];
    let ok = b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4] == b'-'
        && b[5].is_ascii_digit()
        && b[6].is_ascii_digit()
        && b[7] == b'-'
        && b[8].is_ascii_digit()
        && b[9].is_ascii_digit()
        && matches!(b[10], b'T' | b't' | b' ')
        && b[11].is_ascii_digit()
        && b[12].is_ascii_digit()
        && b[13] == b':'
        && b[14].is_ascii_digit()
        && b[15].is_ascii_digit()
        && b[16] == b':'
        && b[17].is_ascii_digit()
        && b[18].is_ascii_digit();
    if !ok {
        return None;
    }
    let mut end = i + 19;
    if end < bytes.len() && bytes[end] == b'.' {
        let frac_start = end + 1;
        let mut f = frac_start;
        while f < bytes.len() && bytes[f].is_ascii_digit() {
            f += 1;
        }
        if f > frac_start {
            end = f;
        }
    }
    if end < bytes.len() {
        if matches!(bytes[end], b'Z' | b'z') {
            end += 1;
        } else if matches!(bytes[end], b'+' | b'-') {
            if end + 6 <= bytes.len()
                && bytes[end + 1].is_ascii_digit()
                && bytes[end + 2].is_ascii_digit()
                && bytes[end + 3] == b':'
                && bytes[end + 4].is_ascii_digit()
                && bytes[end + 5].is_ascii_digit()
            {
                end += 6;
            } else if end + 5 <= bytes.len()
                && bytes[end + 1].is_ascii_digit()
                && bytes[end + 2].is_ascii_digit()
                && bytes[end + 3].is_ascii_digit()
                && bytes[end + 4].is_ascii_digit()
            {
                end += 5;
            }
        }
    }
    if is_word_boundary_after(bytes, end) {
        Some(end)
    } else {
        None
    }
}

fn match_clock_timestamp(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `HH:MM:SS(.frac)?`
    if i + 8 > bytes.len() || !is_word_boundary_before(bytes, i) {
        return None;
    }
    let b = &bytes[i..];
    let ok = b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2] == b':'
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
        && b[5] == b':'
        && b[6].is_ascii_digit()
        && b[7].is_ascii_digit();
    if !ok {
        return None;
    }
    let mut end = i + 8;
    if end < bytes.len() && bytes[end] == b'.' {
        let frac_start = end + 1;
        let mut f = frac_start;
        while f < bytes.len() && bytes[f].is_ascii_digit() {
            f += 1;
        }
        if f > frac_start {
            end = f;
        }
    }
    if is_word_boundary_after(bytes, end) {
        Some(end)
    } else {
        None
    }
}

fn match_pid_token(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `pid=1234`, `pid: 1234`, `PID 1234` (case-insensitive)
    if i + 4 > bytes.len() || !is_word_boundary_before(bytes, i) {
        return None;
    }
    if !bytes[i..i + 3].eq_ignore_ascii_case(b"pid") {
        return None;
    }
    let mut j = i + 3;
    if j >= bytes.len() || !matches!(bytes[j], b'=' | b':' | b' ' | b'\t') {
        return None;
    }
    j += 1;
    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
        j += 1;
    }
    let digit_start = j;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j > digit_start && is_word_boundary_after(bytes, j) {
        Some(j)
    } else {
        None
    }
}

fn match_hex_address(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `0x` / `0X` followed by >= 4 hex digits (pointers / addresses / memory offsets)
    if i + 6 > bytes.len() || !is_word_boundary_before(bytes, i) {
        return None;
    }
    if bytes[i] != b'0' || !matches!(bytes[i + 1], b'x' | b'X') {
        return None;
    }
    let mut j = i + 2;
    while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
        j += 1;
    }
    if j - (i + 2) >= 4 && is_word_boundary_after(bytes, j) {
        Some(j)
    } else {
        None
    }
}

fn match_duration_value(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `<digits>(.<digits>)?(ns|us|µs|μs|ms|s)` at word boundaries.
    if i >= bytes.len() || !bytes[i].is_ascii_digit() || !is_word_boundary_before(bytes, i) {
        return None;
    }
    let mut j = i;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'.' {
        let frac_start = j + 1;
        let mut f = frac_start;
        while f < bytes.len() && bytes[f].is_ascii_digit() {
            f += 1;
        }
        if f > frac_start {
            j = f;
        } else {
            return None;
        }
    }
    let rest = &bytes[j..];
    let unit_len = if rest.len() >= 2
        && (rest[..2].eq_ignore_ascii_case(b"ms")
            || rest[..2].eq_ignore_ascii_case(b"us")
            || rest[..2].eq_ignore_ascii_case(b"ns"))
    {
        2
    } else if rest.len() >= 3
        && ((rest[0] == 0xC2 && rest[1] == 0xB5 && rest[2].eq_ignore_ascii_case(&b's')) // UTF-8 `µs`
            || (rest[0] == 0xCE && rest[1] == 0xBC && rest[2].eq_ignore_ascii_case(&b's'))) // UTF-8 `μs`
    {
        3
    } else if !rest.is_empty() && rest[0].eq_ignore_ascii_case(&b's') {
        1
    } else {
        return None;
    };
    let end = j + unit_len;
    if is_word_boundary_after(bytes, end) {
        Some(end)
    } else {
        None
    }
}

fn match_labeled_duration(bytes: &[u8], i: usize) -> Option<usize> {
    // Match `elapsed=123ms`, `elapsed: 0.42s`, `duration=50us` (case-insensitive)
    if !is_word_boundary_before(bytes, i) {
        return None;
    }
    let prefix_len = if i + 7 < bytes.len() && bytes[i..i + 7].eq_ignore_ascii_case(b"elapsed") {
        7
    } else if i + 8 < bytes.len() && bytes[i..i + 8].eq_ignore_ascii_case(b"duration") {
        8
    } else {
        return None;
    };
    let mut j = i + prefix_len;
    if j >= bytes.len() || !matches!(bytes[j], b'=' | b':' | b' ' | b'\t') {
        return None;
    }
    j += 1;
    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
        j += 1;
    }
    match_duration_value(bytes, j)
}

/// Strip volatile shell & runtime metadata (ISO/clock timestamps, PIDs, `elapsed=123ms` /
/// `0.42s` durations, and `0x...` hex addresses) and normalize ASCII case/whitespace so
/// semantically identical multi-turn tool calls and errors hash identically.
pub fn strip_volatile_metadata(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    let mut last_space = true;

    let push_token = |out: &mut String, last_space: &mut bool, tok: &str| {
        out.push_str(tok);
        *last_space = false;
    };

    while i < bytes.len() {
        if let Some(end) = match_iso_timestamp(bytes, i) {
            push_token(&mut out, &mut last_space, "<ts>");
            i = end;
            continue;
        }
        if let Some(end) = match_clock_timestamp(bytes, i) {
            push_token(&mut out, &mut last_space, "<ts>");
            i = end;
            continue;
        }
        if let Some(end) = match_pid_token(bytes, i) {
            push_token(&mut out, &mut last_space, "pid=<pid>");
            i = end;
            continue;
        }
        if let Some(end) = match_labeled_duration(bytes, i) {
            push_token(&mut out, &mut last_space, "elapsed=<dur>");
            i = end;
            continue;
        }
        if let Some(end) = match_hex_address(bytes, i) {
            push_token(&mut out, &mut last_space, "<hex>");
            i = end;
            continue;
        }
        if let Some(end) = match_duration_value(bytes, i) {
            push_token(&mut out, &mut last_space, "<dur>");
            i = end;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        }
        i += ch_len;
    }

    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn canonicalize_volatile_json(val: &serde_json::Value, out: &mut String) {
    match val {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            let norm = strip_volatile_metadata(s);
            if let Ok(esc) = serde_json::to_string(&norm) {
                out.push_str(&esc);
            }
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (idx, item) in arr.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                canonicalize_volatile_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort_unstable();
            out.push('{');
            for (idx, k) in keys.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                if let Ok(esc_k) = serde_json::to_string(k) {
                    out.push_str(&esc_k);
                }
                out.push(':');
                if let Some(v) = map.get(k) {
                    canonicalize_volatile_json(v, out);
                }
            }
            out.push('}');
        }
    }
}

/// Normalize JSON or raw string tool-call arguments by sorting JSON object keys canonically
/// and stripping volatile shell metadata from all string values.
pub fn normalize_tool_args_volatile(raw_args: &str) -> String {
    let trimmed = raw_args.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        let mut out = String::with_capacity(trimmed.len());
        canonicalize_volatile_json(&val, &mut out);
        out
    } else {
        strip_volatile_metadata(trimmed)
    }
}

/// Configuration for [`CrossToolLoopDetector`] (`antirez/ds4` `c3800535`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossToolLoopConfig {
    /// Trip when the same normalized `(thinking + reply + tool_name + normalized_args)` hash
    /// appears this many consecutive tool rounds (default `3`).
    pub max_consecutive_repeats: usize,
    /// Trip when the same hash appears this many times inside the rolling `window_size`
    /// recent rounds (default `3`).
    pub max_window_repeats: usize,
    /// Number of recent tool rounds retained in the rolling window (default `8`).
    pub window_size: usize,
}

impl Default for CrossToolLoopConfig {
    fn default() -> Self {
        Self {
            max_consecutive_repeats: 3,
            max_window_repeats: 3,
            window_size: 8,
        }
    }
}

/// Diagnostic payload returned when [`CrossToolLoopDetector`] trips across multi-turn tool rounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossToolLoopTrip {
    pub tool_name: String,
    pub hash: u64,
    pub consecutive_count: usize,
    pub window_count: usize,
    pub reason: String,
}

/// Multi-turn agent tool-loop detector (`antirez/ds4` `c3800535`).
///
/// Tracks normalized 64-bit hashes of `(thinking + reply + tool_call_name + normalized_args)`
/// across consecutive multi-turn tool rounds, stripping volatile shell metadata (ISO timestamps,
/// PIDs, `elapsed=123ms` / `0.42s` durations, hex addresses) so identical failing tool loops
/// trip reliably even when stderr/output metadata varies between retries.
#[derive(Debug, Clone)]
pub struct CrossToolLoopDetector {
    cfg: CrossToolLoopConfig,
    recent: VecDeque<(u64, String)>,
    last_hash: Option<u64>,
    consecutive_count: usize,
    total_rounds: usize,
}

impl Default for CrossToolLoopDetector {
    fn default() -> Self {
        Self::new(CrossToolLoopConfig::default())
    }
}

impl CrossToolLoopDetector {
    pub fn new(cfg: CrossToolLoopConfig) -> Self {
        let max_consecutive = cfg.max_consecutive_repeats.max(2);
        let max_window = cfg.max_window_repeats.max(2);
        let window_size = cfg.window_size.max(max_window);
        Self {
            cfg: CrossToolLoopConfig {
                max_consecutive_repeats: max_consecutive,
                max_window_repeats: max_window,
                window_size,
            },
            recent: VecDeque::with_capacity(window_size),
            last_hash: None,
            consecutive_count: 0,
            total_rounds: 0,
        }
    }

    /// Compute the deterministic 64-bit FNV-1a turn signature over normalized
    /// `(thinking, reply, tool_name, normalized_args)` with volatile shell metadata stripped.
    pub fn turn_hash(thinking: &str, reply: &str, tool_name: &str, tool_args: &str) -> u64 {
        let norm_think = strip_volatile_metadata(thinking);
        let norm_reply = strip_volatile_metadata(reply);
        let norm_tool = tool_name.trim().to_ascii_lowercase();
        let norm_args = normalize_tool_args_volatile(tool_args);

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h = fnv1a64_framed(h, norm_think.as_bytes());
        h = fnv1a64_framed(h, norm_reply.as_bytes());
        h = fnv1a64_framed(h, norm_tool.as_bytes());
        h = fnv1a64_framed(h, norm_args.as_bytes());
        h
    }

    /// Record one assistant tool-call round and return `Some(CrossToolLoopTrip)` if consecutive
    /// or rolling-window repetition thresholds are reached.
    pub fn observe(
        &mut self,
        thinking: &str,
        reply: &str,
        tool_name: &str,
        tool_args: &str,
    ) -> Option<CrossToolLoopTrip> {
        let clean_tool = tool_name.trim();
        if clean_tool.is_empty() {
            return None;
        }
        let h = Self::turn_hash(thinking, reply, clean_tool, tool_args);
        self.total_rounds += 1;

        if self.last_hash == Some(h) {
            self.consecutive_count += 1;
        } else {
            self.last_hash = Some(h);
            self.consecutive_count = 1;
        }

        if self.recent.len() >= self.cfg.window_size {
            self.recent.pop_front();
        }
        self.recent.push_back((h, clean_tool.to_string()));
        let window_count = self.recent.iter().filter(|(rh, _)| *rh == h).count();

        if self.consecutive_count >= self.cfg.max_consecutive_repeats {
            return Some(CrossToolLoopTrip {
                tool_name: clean_tool.to_string(),
                hash: h,
                consecutive_count: self.consecutive_count,
                window_count,
                reason: format!(
                    "cross-tool loop: tool '{clean_tool}' repeated {} consecutive identical rounds",
                    self.consecutive_count
                ),
            });
        }
        if window_count >= self.cfg.max_window_repeats {
            return Some(CrossToolLoopTrip {
                tool_name: clean_tool.to_string(),
                hash: h,
                consecutive_count: self.consecutive_count,
                window_count,
                reason: format!(
                    "cross-tool loop: tool '{clean_tool}' repeated {window_count} times within last {} rounds",
                    self.recent.len()
                ),
            });
        }
        None
    }

    /// Scan an OpenAI-style chat transcript (`raw_messages`) for repeated cross-tool assistant
    /// rounds `(reasoning_content + content + tool_name + normalized_args)`.
    pub fn observe_messages(
        raw_messages: &[serde_json::Value],
        cfg: CrossToolLoopConfig,
    ) -> Option<CrossToolLoopTrip> {
        let mut detector = Self::new(cfg);
        let mut latest_trip = None;
        for msg in raw_messages {
            if msg.get("role").and_then(|v| v.as_str()) != Some("assistant") {
                continue;
            }
            let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) else {
                continue;
            };
            let thinking = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let reply = msg
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");

            for tc in tcs {
                let fn_obj = tc.get("function").unwrap_or(tc);
                let name = fn_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if name.is_empty() {
                    continue;
                }
                let args_str = match fn_obj.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                };
                if let Some(trip) = detector.observe(thinking, reply, name, &args_str) {
                    latest_trip = Some(trip);
                }
            }
        }
        latest_trip
    }

    pub fn reset(&mut self) {
        self.recent.clear();
        self.last_hash = None;
        self.consecutive_count = 0;
        self.total_rounds = 0;
    }

    #[inline]
    pub fn total_rounds(&self) -> usize {
        self.total_rounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_leash_never_trips() {
        let mut leash = ThinkLeashDetector::new(ThinkLeashConfig::default(), true);
        for _ in 0..20 {
            assert!(
                leash
                    .feed_delta("Wait, let me double-check this calculation again.\n")
                    .is_none()
            );
        }
    }

    #[test]
    fn reversal_spiral_trips_inside_think_and_ignores_normal_answer() {
        let cfg = ThinkLeashConfig {
            enabled: true,
            max_reversals: 3,
            max_repeated_sentences: 3,
            max_think_chars: 4000,
            min_chars_before_check: 80,
        };
        let mut leash = ThinkLeashDetector::new(cfg, true);

        // Normal thoughts shouldn't trip.
        assert!(
            leash
                .feed_delta("First, let's compute the total number of items cleanly.\n")
                .is_none()
        );
        assert!(
            leash
                .feed_delta("Wait, let me double-check the multiplication step here.\n")
                .is_none()
        );
        assert!(
            leash
                .feed_delta("Actually, hold on, let me rethink whether we add or subtract.\n")
                .is_none()
        );
        let trip = leash
            .feed_delta("No, wait, am I overthinking this problem right now?\n")
            .expect("3rd reversal past min_chars should trip");
        assert!(trip.reason.contains("self-doubt spiral"));
        assert_eq!(trip.reversals, 3);
        assert!(!leash.is_active());
    }

    #[test]
    fn repeated_sentence_trips_verbatim_loop() {
        let cfg = ThinkLeashConfig {
            enabled: true,
            max_reversals: 10,
            max_repeated_sentences: 2,
            max_think_chars: 4000,
            min_chars_before_check: 60,
        };
        let mut leash = ThinkLeashDetector::new(cfg, false);
        assert!(leash.feed_delta("<thi").is_none());
        assert!(leash.feed_delta("nk>\n").is_none());
        assert!(
            leash
                .feed_delta("We need to inspect every edge case in the cache eviction policy carefully.\n")
                .is_none()
        );
        let trip = leash
            .feed_delta("We need to inspect every edge case in the cache eviction policy carefully.\n")
            .expect("repeated normalized sentence should trip");
        assert!(trip.reason.contains("repeated thought sentence"));
    }

    #[test]
    fn closing_think_tag_permanently_disarms_leash() {
        let cfg = ThinkLeashConfig {
            enabled: true,
            max_reversals: 2,
            max_repeated_sentences: 2,
            max_think_chars: 200,
            min_chars_before_check: 10,
        };
        let mut leash = ThinkLeashDetector::new(cfg, true);
        assert!(leash.feed_delta("Quick reasoning step.\n</think>\n").is_none());
        assert!(!leash.is_active());
        // Even repetitive prose in the visible answer never triggers the leash.
        for _ in 0..10 {
            assert!(
                leash
                    .feed_delta("Wait, actually, let me double-check this repeated sentence!\n")
                    .is_none()
            );
        }
    }

    #[test]
    fn answer_room_trips_when_remaining_tokens_reach_reserve_inside_think() {
        // Even with spiral leash disabled, `with_answer_room(64)` tracks `<think>` and trips cleanly.
        let mut leash = ThinkLeashDetector::new(ThinkLeashConfig::default(), true)
            .with_answer_room(64);
        assert!(leash.is_active());
        assert!(leash.is_in_think());
        assert_eq!(leash.answer_room(), 64);

        // Spiral phrases do NOT trip when `cfg.enabled == false`.
        for _ in 0..10 {
            assert!(
                leash
                    .feed_delta("Wait, let me double-check this step carefully.\n")
                    .is_none()
            );
        }
        // Remaining > 64 -> no trip yet.
        assert!(leash.check_answer_room(100).is_none());
        assert!(leash.check_answer_room(65).is_none());

        // Remaining reaches 64 -> trips cleanly to reserve room for the final answer!
        let trip = leash
            .check_answer_room(64)
            .expect("remaining == answer_room inside <think> must trip");
        assert!(trip.reason.contains("answer-room"));
        assert!(!leash.is_active());
        assert!(!leash.is_in_think());
        // Subsequent checks stay disarmed.
        assert!(leash.check_answer_room(10).is_none());
    }

    #[test]
    fn answer_room_does_not_trip_after_natural_think_close_or_outside_think() {
        // Model closes `</think>` naturally before remaining hits answer_room -> never trips.
        let mut leash = ThinkLeashDetector::new(ThinkLeashConfig::default(), true)
            .with_answer_room(64);
        assert!(leash.feed_delta("Short thought.\n</think>\nFinal answer.").is_none());
        assert!(!leash.is_in_think());
        assert!(!leash.is_active());
        assert!(leash.check_answer_room(32).is_none());

        // Prompt does not start in `<think>` and model never opens `<think>` -> never trips.
        let mut non_think = ThinkLeashDetector::new(ThinkLeashConfig::default(), false)
            .with_answer_room(64);
        assert!(non_think.feed_delta("Direct answer with no reasoning.").is_none());
        assert!(!non_think.is_in_think());
        assert!(non_think.check_answer_room(16).is_none());

        // Model opens `<think>` mid-stream -> then answer_room arms and trips when budget is low.
        assert!(non_think.feed_delta("<think>\nThinking now...").is_none());
        assert!(non_think.is_in_think());
        assert!(non_think.check_answer_room(64).is_some());
    }

    #[test]
    fn verbatim_loop_detector_catches_129_to_512_token_3x_blocks_and_wires_into_think_leash() {
        // 1. Standalone 256-token repeating block (3x repeats) trips on exact final token.
        let mut det = VerbatimLoopDetector::default();
        let block256: Vec<u32> = (1000..1256).collect();
        assert!(det.push_tokens(&block256).is_none());
        assert!(det.push_tokens(&block256).is_none());
        // First 255 tokens of 3rd copy do not trip yet.
        assert!(det.push_tokens(&block256[..255]).is_none());
        let hit = det
            .push_token(block256[255])
            .expect("3rd copy of 256-token block must trip");
        assert_eq!(hit.block_len, 256);
        assert_eq!(hit.repeats, 3);

        // 2. Maximum 512-token repeating block (3x repeats) trips cleanly.
        let mut det512 = VerbatimLoopDetector::default();
        let block512: Vec<u32> = (5000..5512).collect();
        assert!(det512.push_tokens(&block512).is_none());
        assert!(det512.push_tokens(&block512).is_none());
        let hit512 = det512
            .push_tokens(&block512)
            .expect("3x 512-token block must trip");
        assert_eq!(hit512.block_len, 512);
        assert_eq!(hit512.repeats, 3);

        // 3. Non-repeating 2000-token stream never false-triggers.
        let mut det_clean = VerbatimLoopDetector::default();
        let unique_stream: Vec<u32> = (0..2000).collect();
        assert!(det_clean.push_tokens(&unique_stream).is_none());

        // 4. Wired into ThinkLeashDetector::feed_tokens inside open `<think>`.
        let cfg = ThinkLeashConfig::default().with_enabled(true);
        let mut leash = ThinkLeashDetector::new(cfg, true);
        let block160: Vec<u32> = (100..260).collect();
        assert!(leash.feed_tokens(&block160).is_none());
        assert!(leash.feed_tokens(&block160).is_none());
        let trip = leash
            .feed_tokens(&block160)
            .expect("ThinkLeashDetector must trip on 3x 160-token verbatim block");
        assert!(trip.reason.contains("verbatim token block loop"));
        assert!(trip.reason.contains("160-token"));
        assert!(!leash.is_active());
    }

    #[test]
    fn cross_tool_loop_detector_strips_volatile_metadata_and_trips_reliably() {
        // 1. Volatile metadata normalization strips ISO timestamps, PIDs, durations, and hex addresses.
        let s1 = "2026-04-19T14:23:05.123Z pid=48219 segfault at 0x7fff5fbff8a0 (elapsed=123ms, 0.42s)";
        let s2 = "2026-04-19T14:24:59.999+00:00 PID: 99104 segfault at 0x7fff5fc01200 (elapsed=987ms, 2.15s)";
        let n1 = strip_volatile_metadata(s1);
        let n2 = strip_volatile_metadata(s2);
        assert_eq!(n1, n2, "normalized volatile metadata must match:\nn1={n1}\nn2={n2}");
        assert!(n1.contains("<ts>"));
        assert!(n1.contains("pid=<pid>"));
        assert!(n1.contains("<hex>"));
        assert!(n1.contains("elapsed=<dur>"));
        assert!(n1.contains("<dur>"));

        // 2. CrossToolLoopDetector trips on 3 consecutive rounds even when timestamps, PIDs,
        //    durations, hex addresses, and JSON argument key order change every turn!
        let mut det = CrossToolLoopDetector::default();
        assert!(
            det.observe(
                "Run failed at 2026-04-19T10:00:01Z pid=1001 in 0.42s at 0x1000abcd, retrying.",
                "Retrying bash command now.",
                "bash",
                r#"{"cmd":"cargo test --lib","note":"2026-04-19T10:00:01Z elapsed=123ms"}"#,
            )
            .is_none()
        );
        assert!(
            det.observe(
                "Run failed at 2026-04-19T10:00:09Z pid=1044 in 1.18s at 0x2000beef, retrying.",
                "Retrying bash command now.",
                "bash",
                r#"{"note":"2026-04-19T10:00:09Z elapsed=456ms","cmd":"cargo test --lib"}"#,
            )
            .is_none()
        );
        let trip = det
            .observe(
                "Run failed at 2026-04-19T10:00:19Z pid=2099 in 0.85s at 0x3000cafe, retrying.",
                "Retrying bash command now.",
                "bash",
                r#"{"cmd":"cargo test --lib","note":"2026-04-19T10:00:19Z elapsed=789ms"}"#,
            )
            .expect("3rd identical normalized tool round must trip CrossToolLoopDetector");
        assert_eq!(trip.tool_name, "bash");
        assert_eq!(trip.consecutive_count, 3);
        assert_eq!(trip.window_count, 3);
        assert!(trip.reason.contains("cross-tool loop"));

        // 3. Distinct commands do NOT trip.
        let mut clean = CrossToolLoopDetector::default();
        for cmd in ["ls src", "cat Cargo.toml", "git status", "cargo check"] {
            assert!(
                clean
                    .observe("inspecting repo", "", "bash", &format!(r#"{{"cmd":"{cmd}"}}"#))
                    .is_none()
            );
        }

        // 4. Transcript-level `observe_messages` catches multi-turn loops from JSON messages.
        let msgs = vec![
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Previous run pid=111 failed in 120ms",
                "content": "Trying again",
                "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": r#"{"cmd":"make"}"#}}]
            }),
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Previous run pid=222 failed in 340ms",
                "content": "Trying again",
                "tool_calls": [{"id": "c2", "function": {"name": "bash", "arguments": r#"{"cmd":"make"}"#}}]
            }),
            serde_json::json!({
                "role": "assistant",
                "reasoning_content": "Previous run pid=333 failed in 560ms",
                "content": "Trying again",
                "tool_calls": [{"id": "c3", "function": {"name": "bash", "arguments": r#"{"cmd":"make"}"#}}]
            }),
        ];
        let msg_trip =
            CrossToolLoopDetector::observe_messages(&msgs, CrossToolLoopConfig::default())
                .expect("observe_messages must detect multi-turn cross-tool loop");
        assert_eq!(msg_trip.tool_name, "bash");
        assert_eq!(msg_trip.consecutive_count, 3);
    }
}
