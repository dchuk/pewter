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

use std::collections::HashMap;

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

/// Incremental reasoning-spiral detector operating on streamed text deltas.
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
}
