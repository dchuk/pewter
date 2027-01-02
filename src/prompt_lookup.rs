//! Ultra-fast (`< 0.01 ms`) CPU prompt-lookup / suffix-match speculative drafter.
//!
//! Includes both:
//! - [`propose_prompt_lookup`] / [`propose_prompt_lookup_with_config`]: stateless backwards
//!   n-gram scan (`n = 4..5`, `k <= 7`).
//! - [`SuffixAutomatonDrafter`]: `O(1)`-amortized incremental Suffix Automaton (SAM) tracking
//!   arbitrarily long suffix matches across the entire context, supporting both `k = 7`
//!   (Pack-of-Pups) and `k = 15` (Muse Glimmer), with EWMA acceptance tracking, adaptive
//!   `min_match_len` tightening (`4..6 -> 8`), 2–4 round rejection cooldown, and
//!   self-repetition cycle exclusion.

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

/// Maximum speculative draft length supported by stateless [`propose_prompt_lookup`]
/// (matches `DFLASH_NUM_PROPOSALS`).
pub const MAX_PROMPT_LOOKUP_DRAFT: usize = 7;

/// Default maximum draft length for [`SuffixAutomatonDrafter`] (supports `k=7` Pack-of-Pups
/// and `k=15` Muse Glimmer).
pub const MAX_SAM_DRAFT: usize = 16;

/// Default minimum suffix n-gram length (`4` avoids false positives on generic 3-grams like `":\n    "`).
pub const DEFAULT_MIN_NGRAM: usize = 4;

/// Default maximum suffix n-gram length checked first for highest precision.
pub const DEFAULT_MAX_NGRAM: usize = 5;

/// Default backwards search window (in tokens) keeping worst-case latency `< 0.01 ms`.
pub const DEFAULT_MAX_SCAN_WINDOW: usize = 32_768;

/// Tunable configuration for [`propose_prompt_lookup_with_config`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptLookupConfig {
    /// Minimum suffix length (inclusive) to accept as a match (default `4`).
    pub min_ngram: usize,
    /// Maximum suffix length (inclusive) preferred first (default `5`).
    pub max_ngram: usize,
    /// Optional cap on how many trailing tokens of `fed_tokens` to scan backwards.
    pub max_scan_window: Option<usize>,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            min_ngram: DEFAULT_MIN_NGRAM,
            max_ngram: DEFAULT_MAX_NGRAM,
            max_scan_window: Some(DEFAULT_MAX_SCAN_WINDOW),
        }
    }
}

/// Returns `true` if matching at `pos` (with current suffix starting at `suffix_start`)
/// lies within the recent tail window `max_period` (`k_draft + n`) AND would merely echo
/// an active short-period self-repetition cycle instead of a genuine earlier prompt/context span.
#[inline]
fn is_recent_self_cycle(
    fed_tokens: &[u32],
    pos: usize,
    suffix_start: usize,
    max_period: usize,
) -> bool {
    let span = suffix_start - pos;
    if span == 0 {
        return true;
    }

    // Case 1: `[pos..suffix_start]` lies within `max_period` and already repeated immediately before `pos`.
    if span <= max_period
        && pos >= span
        && fed_tokens[pos - span..pos] == fed_tokens[pos..suffix_start]
    {
        return true;
    }

    // Case 2: `[pos..suffix_start]` is 2+ unbroken repetitions of a short period `p <= max_period`
    // (catches long runs like `[7; 16]` or `[A,B,C,D,E] x 5` while allowing genuine earlier matches
    // separated from the tail by non-cyclic tokens).
    let max_p = max_period.min(span / 2);
    for p in 1..=max_p {
        if span % p == 0 {
            let tail_p = &fed_tokens[suffix_start - p..suffix_start];
            if fed_tokens[suffix_start - 2 * p..suffix_start - p] == *tail_p
                && fed_tokens[pos..suffix_start]
                    .chunks_exact(p)
                    .all(|chunk| chunk == tail_p)
            {
                return true;
            }
        }
    }

    false
}

/// Propose up to `k_draft` (`<= 7`) verbatim continuation tokens from `fed_tokens`
/// using the default configuration (`min_ngram = 4`, `max_ngram = 5`).
///
/// The active context ends with `fed_tokens` followed immediately by `cur_tok`
/// (which has not yet been pushed into `fed_tokens`).
///
/// Returns `Some((drafts, matched_len))` where `1 <= matched_len <= k_draft.min(7)`
/// and `drafts[..matched_len]` holds the proposed continuation tokens, or `None` if no
/// qualifying non-overlapping match exists.
#[inline]
pub fn propose_prompt_lookup(
    fed_tokens: &[u32],
    cur_tok: u32,
    k_draft: usize,
) -> Option<([u32; MAX_PROMPT_LOOKUP_DRAFT], usize)> {
    propose_prompt_lookup_with_config(fed_tokens, cur_tok, k_draft, PromptLookupConfig::default())
}

/// Configurable version of [`propose_prompt_lookup`].
///
/// Performs a single backwards scan over `fed_tokens` looking for the longest matching
/// suffix in `cfg.min_ngram..=cfg.max_ngram` ending in `cur_tok`, preferring:
/// 1. Longer `n`-gram matches over shorter ones (`max_ngram` down to `min_ngram`), and
/// 2. Most recent non-overlapping occurrences within the same `n`-gram length.
///
/// Continuation tokens are strictly clamped so they never overlap the active suffix,
/// and recent short-period self-repetition cycles within `k_draft + n` tokens are skipped
/// unless the same suffix genuinely occurred earlier in the context.
pub fn propose_prompt_lookup_with_config(
    fed_tokens: &[u32],
    cur_tok: u32,
    k_draft: usize,
    cfg: PromptLookupConfig,
) -> Option<([u32; MAX_PROMPT_LOOKUP_DRAFT], usize)> {
    let k = k_draft.min(MAX_PROMPT_LOOKUP_DRAFT);
    let min_n = cfg.min_ngram;
    let max_n = cfg.max_ngram;
    let len = fed_tokens.len();

    if k == 0 || min_n == 0 || min_n > max_n || len < 2 * min_n {
        return None;
    }

    let max_end = len - min_n - 1;
    let min_end = match cfg.max_scan_window {
        Some(win) if win < len => (len - win).max(min_n - 1),
        _ => min_n - 1,
    };
    if min_end > max_end {
        return None;
    }

    let min_prefix_len = min_n - 1;
    let min_prefix = &fed_tokens[len - min_prefix_len..len];

    // Tracks `(best_n, best_end)` across a single backwards scan.
    let mut best: Option<(usize, usize)> = None;

    let mut end = max_end;
    loop {
        if fed_tokens[end] == cur_tok
            && fed_tokens[end - min_prefix_len..end] == *min_prefix
        {
            // Extend match backwards up to `max_n`, bounded by non-overlap (`end + n < len`).
            let max_n_here = max_n.min(end + 1).min(len - 1 - end);
            let mut matched_n = min_n;
            while matched_n < max_n_here
                && fed_tokens[end - matched_n] == fed_tokens[len - matched_n]
            {
                matched_n += 1;
            }

            let best_n_so_far = best.map_or(0, |(bn, _)| bn);
            if matched_n > best_n_so_far {
                // Check longest valid `n` down to `best_n_so_far + 1`.
                let mut n = matched_n;
                while n >= min_n && n > best_n_so_far {
                    let pos = end + 1 - n;
                    let suffix_start = len - (n - 1);
                    // `end + 1 < suffix_start` holds because `n <= len - 1 - end`.
                    if !is_recent_self_cycle(fed_tokens, pos, suffix_start, k + n) {
                        best = Some((n, end));
                        break;
                    }
                    n -= 1;
                }
                if best.is_some_and(|(bn, _)| bn == max_n) {
                    break;
                }
            }
        }

        if end == min_end {
            break;
        }
        end -= 1;
    }

    let (n, end) = best?;
    let cont_start = end + 1;
    let suffix_start = len - (n - 1);
    let avail = suffix_start.saturating_sub(cont_start);
    let take = avail.min(k);
    if take == 0 {
        return None;
    }

    let mut drafts = [0u32; MAX_PROMPT_LOOKUP_DRAFT];
    drafts[..take].copy_from_slice(&fed_tokens[cont_start..cont_start + take]);
    Some((drafts, take))
}

/// Variable-length variant of [`propose_prompt_lookup_with_config`] supporting long verbatim
/// continuations (e.g., `64..=128` tokens for opt-in `--bulk-copy` prefill verification).
///
/// Uses the same non-overlapping, self-repetition-guarded backwards suffix scan while returning
/// up to `max_draft` continuation tokens as a `Vec<u32>`.
pub fn propose_prompt_lookup_long(
    fed_tokens: &[u32],
    cur_tok: u32,
    max_draft: usize,
    cfg: PromptLookupConfig,
) -> Option<Vec<u32>> {
    let min_n = cfg.min_ngram;
    let max_n = cfg.max_ngram;
    let len = fed_tokens.len();

    if max_draft == 0 || min_n == 0 || min_n > max_n || len < 2 * min_n {
        return None;
    }

    let max_end = len - min_n - 1;
    let min_end = match cfg.max_scan_window {
        Some(win) if win < len => (len - win).max(min_n - 1),
        _ => min_n - 1,
    };
    if min_end > max_end {
        return None;
    }

    let min_prefix_len = min_n - 1;
    let min_prefix = &fed_tokens[len - min_prefix_len..len];

    // Tracks `(best_n, best_take, best_end)` preferring longer suffix match, then longer
    // non-overlapping continuation, then most recent occurrence.
    let mut best: Option<(usize, usize, usize)> = None;

    let mut end = max_end;
    loop {
        if fed_tokens[end] == cur_tok && fed_tokens[end - min_prefix_len..end] == *min_prefix {
            let max_n_here = max_n.min(end + 1).min(len - 1 - end);
            let mut matched_n = min_n;
            while matched_n < max_n_here
                && fed_tokens[end - matched_n] == fed_tokens[len - matched_n]
            {
                matched_n += 1;
            }

            let mut n = matched_n;
            while n >= min_n {
                let pos = end + 1 - n;
                let suffix_start = len - (n - 1);
                let cont_start = end + 1;
                let avail = suffix_start.saturating_sub(cont_start);
                let take = avail.min(max_draft);
                if take > 0 && !is_recent_self_cycle(fed_tokens, pos, suffix_start, take.min(16) + n)
                {
                    let better = match best {
                        None => true,
                        Some((bn, bt, _)) => n > bn || (n == bn && take > bt),
                    };
                    if better {
                        best = Some((n, take, end));
                    }
                    break;
                }
                n -= 1;
            }
            if best.is_some_and(|(bn, bt, _)| bn == max_n && bt == max_draft) {
                break;
            }
        }

        if end == min_end {
            break;
        }
        end -= 1;
    }

    let (_, take, end) = best?;
    let cont_start = end + 1;
    Some(fed_tokens[cont_start..cont_start + take].to_vec())
}

// =============================================================================
// O(1) Newest-First Linked-List PromptIndex (`AmaLS367/AmaFloat 4915074c`)
// =============================================================================

/// Maximum linked-list probe steps per [`PromptIndex`] suffix lookup (`O(1)` worst-case bound).
pub const PROMPT_INDEX_MAX_PROBES: usize = 64;

/// Parse `PEWTER_PROMPT_INDEX` env value (`0` / `false` / `no` / `off` disables; default `true` ON).
#[inline]
pub fn parse_prompt_index_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when `O(1)` linked-list [`PromptIndex`] lookups (`PEWTER_PROMPT_INDEX`,
/// default `true` ON) are enabled. Set `PEWTER_PROMPT_INDEX=0` to fall back to brute-force scan.
#[inline]
pub fn prompt_index_enabled() -> bool {
    let raw = std::env::var("PEWTER_PROMPT_INDEX").ok();
    parse_prompt_index_env_str(raw.as_deref())
}

/// Parse `PEWTER_COPY_LINE_NORM` env value (`0` / `false` / `no` / `off` disables; default `true` ON).
#[inline]
pub fn parse_copy_line_norm_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when tool line-number stripping (`12|fn foo()`, `12\tfn foo()`) is enabled for
/// ContextCopy normalized lookup (`PEWTER_COPY_LINE_NORM`, default `true` ON).
#[inline]
pub fn copy_line_norm_enabled() -> bool {
    let raw = std::env::var("PEWTER_COPY_LINE_NORM").ok();
    parse_copy_line_norm_env_str(raw.as_deref())
}

/// Parse `PEWTER_WIDE_CONTEXT_COPY` env value (`0` / `false` / `no` / `off` caps widening at `7 -> 15`;
/// default `true` ON enables `7 -> 15 -> 31 -> 63` escalation when `max_k` allows).
#[inline]
pub fn parse_wide_context_copy_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when multi-tier ContextCopy widening (`7 -> 15 -> 31 -> 63`,
/// `PEWTER_WIDE_CONTEXT_COPY`, default `true` ON) is enabled.
#[inline]
pub fn wide_context_copy_enabled() -> bool {
    let raw = std::env::var("PEWTER_WIDE_CONTEXT_COPY").ok();
    parse_wide_context_copy_env_str(raw.as_deref())
}

/// `O(1)` newest-first linked-list token index (`AmaLS367/AmaFloat 4915074c`) replacing `O(N)`
/// backwards scans over prompt & generation history (`4.5 ms -> 0.02 ms` at 32K!).
///
/// Maintains `last: HashMap<u32, usize>` (newest occurrence per token ID) and
/// `prev: Vec<Option<NonZeroUsize>>` (1-based index of the previous occurrence of `tokens[i]`),
/// updated incrementally in `O(1)` per token on [`Self::push`], [`Self::truncate`], and [`Self::reset`].
#[derive(Debug, Clone)]
pub struct PromptIndex {
    tokens: Vec<u32>,
    last: HashMap<u32, usize>,
    prev: Vec<Option<NonZeroUsize>>,
    max_probes: usize,
}

impl Default for PromptIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptIndex {
    /// Create an empty [`PromptIndex`] with the default `64`-step probe cap.
    pub fn new() -> Self {
        Self::with_max_probes(PROMPT_INDEX_MAX_PROBES)
    }

    /// Create an empty [`PromptIndex`] with an explicit probe cap (`>= 1`).
    pub fn with_max_probes(max_probes: usize) -> Self {
        Self {
            tokens: Vec::new(),
            last: HashMap::new(),
            prev: Vec::new(),
            max_probes: max_probes.max(1),
        }
    }

    /// Number of indexed tokens.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Borrow the underlying token history slice.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Append one token in `O(1)` amortized time.
    #[inline]
    pub fn push(&mut self, tok: u32) {
        let idx = self.tokens.len();
        let prev_enc = self
            .last
            .insert(tok, idx)
            .and_then(|p| NonZeroUsize::new(p + 1));
        self.tokens.push(tok);
        self.prev.push(prev_enc);
    }

    /// Append a slice of tokens in `O(slice.len())` time.
    pub fn push_slice(&mut self, toks: &[u32]) {
        self.tokens.reserve(toks.len());
        self.prev.reserve(toks.len());
        for &t in toks {
            self.push(t);
        }
    }

    /// Roll back history to `new_len` in `O(removed)` time, restoring exact newest-first chains.
    pub fn truncate(&mut self, new_len: usize) {
        while self.tokens.len() > new_len {
            let idx = self.tokens.len() - 1;
            let tok = self.tokens.pop().unwrap();
            let prev_enc = self.prev.pop().unwrap();
            if self.last.get(&tok).copied() == Some(idx) {
                match prev_enc {
                    Some(nz) => {
                        self.last.insert(tok, nz.get() - 1);
                    }
                    None => {
                        self.last.remove(&tok);
                    }
                }
            }
        }
    }

    /// Clear all indexed tokens while retaining backing capacity.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.last.clear();
        self.prev.clear();
    }

    /// `O(1)` bounded linked-list lookup matching [`propose_prompt_lookup_with_config`] semantics
    /// (prefers longest `n`-gram in `cfg.min_ngram..=cfg.max_ngram`, then most recent occurrence).
    /// `cur_tok` is the active token immediately following `self.tokens`.
    pub fn propose_fixed_indexed(
        &self,
        cur_tok: u32,
        k_draft: usize,
        cfg: PromptLookupConfig,
    ) -> Option<([u32; MAX_PROMPT_LOOKUP_DRAFT], usize)> {
        let k = k_draft.min(MAX_PROMPT_LOOKUP_DRAFT);
        let min_n = cfg.min_ngram;
        let max_n = cfg.max_ngram;
        let fed_tokens = &self.tokens;
        let len = fed_tokens.len();

        if k == 0 || min_n == 0 || min_n > max_n || len < 2 * min_n {
            return None;
        }

        let max_end = len - min_n - 1;
        let min_end = match cfg.max_scan_window {
            Some(win) if win < len => (len - win).max(min_n - 1),
            _ => min_n - 1,
        };
        if min_end > max_end {
            return None;
        }

        let min_prefix_len = min_n - 1;
        let min_prefix = &fed_tokens[len - min_prefix_len..len];

        let mut cur = self.last.get(&cur_tok).copied();
        while let Some(end) = cur {
            if end <= max_end {
                break;
            }
            cur = self.prev[end].map(|nz| nz.get() - 1);
        }

        let mut best: Option<(usize, usize)> = None;
        let mut probes = 0usize;
        while let Some(end) = cur {
            if end < min_end || probes >= self.max_probes {
                break;
            }
            probes += 1;

            if fed_tokens[end - min_prefix_len..end] == *min_prefix {
                let max_n_here = max_n.min(end + 1).min(len - 1 - end);
                let mut matched_n = min_n;
                while matched_n < max_n_here
                    && fed_tokens[end - matched_n] == fed_tokens[len - matched_n]
                {
                    matched_n += 1;
                }

                let best_n_so_far = best.map_or(0, |(bn, _)| bn);
                if matched_n > best_n_so_far {
                    let mut n = matched_n;
                    while n >= min_n && n > best_n_so_far {
                        let pos = end + 1 - n;
                        let suffix_start = len - (n - 1);
                        if !is_recent_self_cycle(fed_tokens, pos, suffix_start, k + n) {
                            best = Some((n, end));
                            break;
                        }
                        n -= 1;
                    }
                    if best.is_some_and(|(bn, _)| bn == max_n) {
                        break;
                    }
                }
            }

            cur = self.prev[end].map(|nz| nz.get() - 1);
        }

        let (n, end) = best?;
        let cont_start = end + 1;
        let suffix_start = len - (n - 1);
        let avail = suffix_start.saturating_sub(cont_start);
        let take = avail.min(k);
        if take == 0 {
            return None;
        }

        let mut drafts = [0u32; MAX_PROMPT_LOOKUP_DRAFT];
        drafts[..take].copy_from_slice(&fed_tokens[cont_start..cont_start + take]);
        Some((drafts, take))
    }

    /// `O(1)` bounded linked-list lookup returning up to `max_draft` continuation tokens
    /// (matching [`propose_prompt_lookup_long`] semantics). `cur_tok` is the active token
    /// immediately following `self.tokens`.
    pub fn propose_long_indexed(
        &self,
        cur_tok: u32,
        max_draft: usize,
        cfg: PromptLookupConfig,
    ) -> Option<Vec<u32>> {
        self.propose_long_slice_indexed(&self.tokens, self.last.get(&cur_tok).copied(), max_draft, cfg)
    }

    fn propose_long_slice_indexed(
        &self,
        fed_tokens: &[u32],
        start_cur: Option<usize>,
        max_draft: usize,
        cfg: PromptLookupConfig,
    ) -> Option<Vec<u32>> {
        let min_n = cfg.min_ngram;
        let max_n = cfg.max_ngram;
        let len = fed_tokens.len();

        if max_draft == 0 || min_n == 0 || min_n > max_n || len < 2 * min_n {
            return None;
        }

        let max_end = len - min_n - 1;
        let min_end = match cfg.max_scan_window {
            Some(win) if win < len => (len - win).max(min_n - 1),
            _ => min_n - 1,
        };
        if min_end > max_end {
            return None;
        }

        let min_prefix_len = min_n - 1;
        let min_prefix = &fed_tokens[len - min_prefix_len..len];

        let mut cur = start_cur;
        while let Some(end) = cur {
            if end <= max_end {
                break;
            }
            cur = self.prev[end].map(|nz| nz.get() - 1);
        }

        let mut best: Option<(usize, usize, usize)> = None;
        let mut probes = 0usize;
        while let Some(end) = cur {
            if end < min_end || probes >= self.max_probes {
                break;
            }
            probes += 1;

            if fed_tokens[end - min_prefix_len..end] == *min_prefix {
                let max_n_here = max_n.min(end + 1).min(len - 1 - end);
                let mut matched_n = min_n;
                while matched_n < max_n_here
                    && fed_tokens[end - matched_n] == fed_tokens[len - matched_n]
                {
                    matched_n += 1;
                }

                let mut n = matched_n;
                while n >= min_n {
                    let pos = end + 1 - n;
                    let suffix_start = len - (n - 1);
                    let cont_start = end + 1;
                    let avail = suffix_start.saturating_sub(cont_start);
                    let take = avail.min(max_draft);
                    if take > 0
                        && !is_recent_self_cycle(fed_tokens, pos, suffix_start, take.min(16) + n)
                    {
                        let better = match best {
                            None => true,
                            Some((bn, bt, _)) => n > bn || (n == bn && take > bt),
                        };
                        if better {
                            best = Some((n, take, end));
                        }
                        break;
                    }
                    n -= 1;
                }
                if best.is_some_and(|(bn, bt, _)| bn == max_n && bt == max_draft) {
                    break;
                }
            }

            cur = self.prev[end].map(|nz| nz.get() - 1);
        }

        let (_, take, end) = best?;
        let cont_start = end + 1;
        Some(fed_tokens[cont_start..cont_start + take].to_vec())
    }

    /// Propose up to `max_draft` continuation tokens after `cur_tok` (not yet pushed),
    /// honoring `PEWTER_PROMPT_INDEX` (default ON; `=0` reverts to brute-force scan).
    pub fn propose_with_config(
        &self,
        cur_tok: u32,
        max_draft: usize,
        cfg: PromptLookupConfig,
    ) -> Option<Vec<u32>> {
        if prompt_index_enabled() {
            self.propose_long_indexed(cur_tok, max_draft, cfg)
        } else {
            propose_prompt_lookup_long(&self.tokens, cur_tok, max_draft, cfg)
        }
    }

    /// Propose up to `max_draft` continuation tokens after `cur_tok` using default config.
    #[inline]
    pub fn propose(&self, cur_tok: u32, max_draft: usize) -> Option<Vec<u32>> {
        self.propose_with_config(cur_tok, max_draft, PromptLookupConfig::default())
    }

    /// Propose up to `max_draft` continuation tokens matching the active tail ALREADY pushed
    /// at the end of `self.tokens` (equivalent to calling `propose(last_tok, max_draft)` on
    /// `&self.tokens[..len - 1]`, matching [`SuffixAutomatonDrafter::propose`]).
    pub fn propose_tail_with_config(
        &self,
        max_draft: usize,
        cfg: PromptLookupConfig,
    ) -> Option<Vec<u32>> {
        let len = self.tokens.len();
        if len < 2 {
            return None;
        }
        let fed_len = len - 1;
        if prompt_index_enabled() {
            let start_cur = self.prev[fed_len].map(|nz| nz.get() - 1);
            self.propose_long_slice_indexed(&self.tokens[..fed_len], start_cur, max_draft, cfg)
        } else {
            propose_prompt_lookup_long(
                &self.tokens[..fed_len],
                self.tokens[fed_len],
                max_draft,
                cfg,
            )
        }
    }

    /// Convenience wrapper over [`Self::propose_tail_with_config`] using [`PromptLookupConfig::default`].
    #[inline]
    pub fn propose_tail(&self, max_draft: usize) -> Option<Vec<u32>> {
        self.propose_tail_with_config(max_draft, PromptLookupConfig::default())
    }
}

// =============================================================================
// Incremental Suffix Automaton (SAM) Prompt-Lookup Drafter + Rejection Cooldown
// =============================================================================

/// Tunable parameters for [`SuffixAutomatonDrafter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamDrafterConfig {
    /// Baseline minimum suffix match length when acceptance is healthy (default `4`).
    pub base_min_match_len: usize,
    /// Tightened minimum suffix match length after repeated rejections (default `8`).
    pub max_min_match_len: usize,
    /// EWMA smoothing factor for per-round acceptance rate (`0 < alpha <= 1`, default `0.25`).
    pub ewma_alpha: f32,
    /// Initial EWMA acceptance estimate before any observations (default `0.75`).
    pub initial_ewma: f32,
    /// Minimum rounds to skip SAM drafting after a 0-accept rejection (default `2`).
    pub min_cooldown_rounds: usize,
    /// Maximum rounds to skip SAM drafting after consecutive rejections (default `4`).
    pub max_cooldown_rounds: usize,
}

impl Default for SamDrafterConfig {
    fn default() -> Self {
        Self {
            base_min_match_len: DEFAULT_MIN_NGRAM,
            max_min_match_len: 8,
            ewma_alpha: 0.25,
            initial_ewma: 0.75,
            min_cooldown_rounds: 2,
            max_cooldown_rounds: 4,
        }
    }
}

/// Sentinel end-position index for unpopulated slots in [`SamState`].
const NO_POS: u32 = u32::MAX;

/// Transition storage optimized for Suffix Automata: 95%+ of non-root states have 1–2 edges,
/// so keeping `<= 16` transitions inline in a flat `Vec` avoids per-state `HashMap` overhead
/// while promoting high-degree states (like root `0`) to `O(1)` hash lookup.
#[derive(Debug, Clone)]
enum SamTransitions {
    Small(Vec<(u32, u32)>),
    Map(HashMap<u32, u32>),
}

impl SamTransitions {
    #[inline]
    fn new() -> Self {
        Self::Small(Vec::new())
    }

    #[inline]
    fn get(&self, tok: u32) -> Option<usize> {
        match self {
            Self::Small(v) => v.iter().find(|&&(k, _)| k == tok).map(|&(_, s)| s as usize),
            Self::Map(m) => m.get(&tok).map(|&s| s as usize),
        }
    }

    #[inline]
    fn set(&mut self, tok: u32, next_state: usize) {
        let next_u32 = next_state as u32;
        match self {
            Self::Small(v) => {
                for &mut (k, ref mut s) in v.iter_mut() {
                    if k == tok {
                        *s = next_u32;
                        return;
                    }
                }
                if v.len() >= 16 {
                    let mut m = HashMap::with_capacity(32);
                    for &(k, s) in v.iter() {
                        m.insert(k, s);
                    }
                    m.insert(tok, next_u32);
                    *self = Self::Map(m);
                } else {
                    v.push((tok, next_u32));
                }
            }
            Self::Map(m) => {
                m.insert(tok, next_u32);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct SamState {
    len: usize,
    link: i32,
    /// Most recent occurrence end-index observed for this equivalence class.
    last_pos: u32,
    /// Second most recent occurrence end-index (used when `last_pos == current_end`).
    prev_pos: u32,
    /// Earliest occurrence end-index (recovers genuine prompt matches if recent tail is cyclic).
    first_pos: u32,
    next: SamTransitions,
}

impl SamState {
    #[inline]
    fn root() -> Self {
        Self {
            len: 0,
            link: -1,
            last_pos: NO_POS,
            prev_pos: NO_POS,
            first_pos: NO_POS,
            next: SamTransitions::new(),
        }
    }

    #[inline]
    fn record_pos(&mut self, pos: u32) {
        if self.first_pos == NO_POS {
            self.first_pos = pos;
        }
        if self.last_pos != pos {
            self.prev_pos = self.last_pos;
            self.last_pos = pos;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SamMatchCursor {
    next_pos: usize,
    suffix_bound: usize,
    last_max_draft: usize,
}

/// `O(1)`-amortized incremental Suffix Automaton (SAM) prompt-lookup speculative drafter.
///
/// Tracks arbitrarily long suffix matches across the entire token context without any fixed
/// `n`-gram ceiling or scan window, proposes up to `max_draft` tokens (supporting both `k=7`
/// for Pack-of-Pups and `k=15` for Muse Glimmer), and adapts to rejection patterns via:
/// - EWMA acceptance tracking tightening `min_match_len` (`4 -> 6 -> 8`) on misses,
/// - 2–4 round rejection cooldown on zero-accept drafts (`observe_outcome`), and
/// - recent short-period self-repetition cycle exclusion.
#[derive(Debug, Clone)]
pub struct SuffixAutomatonDrafter {
    cfg: SamDrafterConfig,
    tokens: Vec<u32>,
    states: Vec<SamState>,
    last: usize,
    acceptance_ewma: f32,
    consecutive_misses: usize,
    cooldown_remaining: usize,
    last_match_cursor: Option<SamMatchCursor>,
}

impl Default for SuffixAutomatonDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomatonDrafter {
    /// Create a new incremental SAM drafter with default configuration.
    pub fn new() -> Self {
        Self::with_config(SamDrafterConfig::default())
    }

    /// Create a new incremental SAM drafter with custom [`SamDrafterConfig`].
    pub fn with_config(cfg: SamDrafterConfig) -> Self {
        let mut states = Vec::with_capacity(256);
        states.push(SamState::root());
        Self {
            cfg,
            tokens: Vec::with_capacity(128),
            states,
            last: 0,
            acceptance_ewma: cfg.initial_ewma.clamp(0.0, 1.0),
            consecutive_misses: 0,
            cooldown_remaining: 0,
            last_match_cursor: None,
        }
    }

    /// Reset the automaton, token history, EWMA tracker, and cooldown state.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.states.push(SamState::root());
        self.last = 0;
        self.acceptance_ewma = self.cfg.initial_ewma.clamp(0.0, 1.0);
        self.consecutive_misses = 0;
        self.cooldown_remaining = 0;
        self.last_match_cursor = None;
    }

    /// Number of tokens currently indexed in the automaton.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Slice of all indexed context tokens.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Current EWMA token acceptance rate in `[0.0, 1.0]`.
    #[inline]
    pub fn acceptance_ewma(&self) -> f32 {
        self.acceptance_ewma
    }

    /// Remaining cooldown rounds during which `propose*` will yield `None`.
    #[inline]
    pub fn cooldown_remaining(&self) -> usize {
        self.cooldown_remaining
    }

    /// Effective minimum suffix match length after EWMA + consecutive-miss tightening (`4..=8`).
    #[inline]
    pub fn effective_min_match_len(&self) -> usize {
        let base = self.cfg.base_min_match_len.max(1);
        let max_len = self.cfg.max_min_match_len.max(base);
        let mid_len = ((base + max_len) / 2).max(base.saturating_add(2)).min(max_len);

        if self.consecutive_misses >= 2 || self.acceptance_ewma < 0.25 {
            max_len
        } else if self.consecutive_misses == 1 || self.acceptance_ewma < 0.45 {
            mid_len
        } else {
            base
        }
    }

    /// Feed a single token into the Suffix Automaton in `O(1)` amortized time.
    pub fn feed_token(&mut self, token: u32) {
        let pos = self.tokens.len() as u32;
        self.tokens.push(token);

        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            last_pos: pos,
            prev_pos: NO_POS,
            first_pos: pos,
            next: SamTransitions::new(),
        });

        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].next.get(token).is_none() {
            self.states[p as usize].next.set(token, cur);
            p = self.states[p as usize].link;
        }

        if p < 0 {
            self.states[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = self.states[pu].next.get(token).unwrap();
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
                self.record_pos_bounded(q, pos);
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[pu].len + 1;
                self.states.push(cloned);

                let mut pp = p;
                while pp >= 0 && self.states[pp as usize].next.get(token) == Some(q) {
                    self.states[pp as usize].next.set(token, clone);
                    pp = self.states[pp as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
                self.record_pos_bounded(clone, pos);
            }
        }
        self.last = cur;
    }

    /// Feed a slice of tokens into the Suffix Automaton incrementally.
    pub fn feed_slice(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        self.tokens.reserve(tokens.len());
        self.states.reserve(tokens.len().saturating_mul(2));
        for &tok in tokens {
            self.feed_token(tok);
        }
    }

    /// Bounded `O(1)` suffix-link recency refresh (`<= 4` hops) so frequently re-matched
    /// shorter suffix classes track the latest occurrence without ever becoming `O(N^2)`.
    #[inline]
    fn record_pos_bounded(&mut self, start: usize, pos: u32) {
        let mut s = start as i32;
        for _ in 0..4 {
            if s <= 0 {
                break;
            }
            let su = s as usize;
            if self.states[su].last_pos == pos {
                break;
            }
            self.states[su].record_pos(pos);
            s = self.states[su].link;
        }
    }

    /// Record verification outcome for a SAM draft round.
    ///
    /// Updates EWMA acceptance rate, tightens `effective_min_match_len` on low acceptance or
    /// misses (`4 -> 6 -> 8`), and arms a 2–4 round rejection cooldown when `accepted == 0`.
    pub fn observe_outcome(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let rate = (accepted.min(drafted) as f32) / (drafted as f32);
        let alpha = self.cfg.ewma_alpha.clamp(0.01, 1.0);
        self.acceptance_ewma = (1.0 - alpha) * self.acceptance_ewma + alpha * rate;

        if accepted == 0 {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
            let min_cd = self.cfg.min_cooldown_rounds;
            let max_cd = self.cfg.max_cooldown_rounds.max(min_cd);
            self.cooldown_remaining = min_cd
                .saturating_add(self.consecutive_misses.saturating_sub(1))
                .min(max_cd);
        } else {
            self.consecutive_misses = 0;
            self.cooldown_remaining = 0;
        }
    }

    /// Search from SAM state `start_state` (with matched suffix length `start_len`) up its
    /// suffix-link chain for the longest non-overlapping, non-cyclic continuation
    /// `(cont_start, take, suffix_start)`.
    fn find_best_continuation(
        &self,
        start_state: usize,
        start_len: usize,
        total_len: usize,
        cur_end_exclusive: usize,
        max_draft: usize,
    ) -> Option<(usize, usize, usize)> {
        let min_match = self.effective_min_match_len();
        if max_draft == 0 || total_len < 2 * min_match || start_state == 0 {
            return None;
        }

        let mut s = start_state as i32;
        let mut cap_len = start_len;
        while s > 0 {
            let st = &self.states[s as usize];
            let matched_n = st.len.min(cap_len);
            if matched_n < min_match {
                break;
            }

            // Try most-recent occurrence first, then previous occurrence, then earliest
            // occurrence (which recovers genuine earlier prompt matches if the tail is cyclic).
            let candidates = [st.last_pos, st.prev_pos, st.first_pos];
            for (ci, &end_u32) in candidates.iter().enumerate() {
                if end_u32 == NO_POS {
                    continue;
                }
                if candidates[..ci].contains(&end_u32) {
                    continue;
                }
                let end_pos = end_u32 as usize;
                if end_pos >= cur_end_exclusive {
                    continue;
                }
                // Clamp match length so continuation starts strictly before the active suffix
                // (`end_pos + 1 < total_len - n`, i.e., `n <= total_len - end_pos - 2`).
                let max_non_overlap_n = total_len.saturating_sub(end_pos + 2);
                let n = matched_n.min(end_pos + 1).min(max_non_overlap_n);
                if n < min_match {
                    continue;
                }

                let pos = end_pos + 1 - n;
                let suffix_start = total_len - n;
                let cont_start = end_pos + 1;
                if cont_start >= suffix_start {
                    continue;
                }
                if is_recent_self_cycle(&self.tokens, pos, suffix_start, max_draft + n) {
                    continue;
                }

                let avail = suffix_start - cont_start;
                let take = avail.min(max_draft);
                if take > 0 && cont_start + take <= self.tokens.len() {
                    return Some((cont_start, take, suffix_start));
                }
            }

            s = st.link;
            cap_len = if s > 0 { self.states[s as usize].len } else { 0 };
        }
        None
    }

    /// Propose up to `max_draft` continuation tokens matching the longest non-overlapping suffix
    /// of the already-fed context (`self.tokens`).
    ///
    /// If rejection cooldown is active, decrements the cooldown counter by 1 round and returns `None`.
    pub fn propose(&mut self, max_draft: usize) -> Option<Vec<u32>> {
        if max_draft == 0 {
            return None;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return None;
        }
        let link = self.states[self.last].link;
        if link <= 0 {
            self.last_match_cursor = None;
            return None;
        }
        let su = link as usize;
        let total_len = self.tokens.len();
        let cur_end = total_len.saturating_sub(1);
        let Some((cont_start, take, suffix_start)) =
            self.find_best_continuation(su, self.states[su].len, total_len, cur_end, max_draft)
        else {
            self.last_match_cursor = None;
            return None;
        };
        self.last_match_cursor = Some(SamMatchCursor {
            next_pos: cont_start,
            suffix_bound: suffix_start,
            last_max_draft: max_draft,
        });
        Some(self.tokens[cont_start..cont_start + take].to_vec())
    }

    /// Zero-allocation variant of [`Self::propose`], writing up to `out.len()` proposed tokens
    /// into `out` and returning the number of tokens written (`0` on miss or active cooldown).
    pub fn propose_into(&mut self, out: &mut [u32]) -> usize {
        if out.is_empty() {
            return 0;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return 0;
        }
        let link = self.states[self.last].link;
        if link <= 0 {
            self.last_match_cursor = None;
            return 0;
        }
        let su = link as usize;
        let total_len = self.tokens.len();
        let cur_end = total_len.saturating_sub(1);
        let Some((cont_start, take, suffix_start)) =
            self.find_best_continuation(su, self.states[su].len, total_len, cur_end, out.len())
        else {
            self.last_match_cursor = None;
            return 0;
        };
        self.last_match_cursor = Some(SamMatchCursor {
            next_pos: cont_start,
            suffix_bound: suffix_start,
            last_max_draft: out.len(),
        });
        out[..take].copy_from_slice(&self.tokens[cont_start..cont_start + take]);
        take
    }

    /// Propose up to `max_draft` continuation tokens after `self.tokens ++ [cur_tok]` without
    /// mutating the Suffix Automaton (drop-in pattern for callers where `cur_tok` is not yet fed).
    pub fn propose_after(&mut self, cur_tok: u32, max_draft: usize) -> Option<Vec<u32>> {
        if max_draft == 0 {
            return None;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return None;
        }
        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].next.get(cur_tok).is_none() {
            p = self.states[p as usize].link;
        }
        if p < 0 {
            self.last_match_cursor = None;
            return None;
        }
        let pu = p as usize;
        let q = self.states[pu].next.get(cur_tok)?;
        let matched_len = self.states[pu].len + 1;
        let total_len = self.tokens.len() + 1;
        let cur_end_exclusive = self.tokens.len();
        let Some((cont_start, take, suffix_start)) =
            self.find_best_continuation(q, matched_len, total_len, cur_end_exclusive, max_draft)
        else {
            self.last_match_cursor = None;
            return None;
        };
        self.last_match_cursor = Some(SamMatchCursor {
            next_pos: cont_start,
            suffix_bound: suffix_start,
            last_max_draft: max_draft,
        });
        Some(self.tokens[cont_start..cont_start + take].to_vec())
    }

    /// Chaining helper (`jundot/omlx` `5883092a`): extend an active suffix match when post-draft
    /// context `drafts` continues matching in the indexed history.
    ///
    /// - Fast path (`O(|drafts|)`): if the prior `propose*`/`follow` match cursor continues with
    ///   `drafts` verbatim, immediately advances the cursor and emits the next continuation span.
    /// - Fallback path: walks the Suffix Automaton from `self.last` through `drafts` to recover
    ///   the longest non-overlapping suffix match ending in `drafts`.
    pub fn follow(&mut self, drafts: &[u32]) -> Option<Vec<u32>> {
        let limit = self
            .last_match_cursor
            .map(|c| c.last_max_draft)
            .unwrap_or(MAX_PROMPT_LOOKUP_DRAFT)
            .clamp(1, MAX_SAM_DRAFT);
        self.follow_with_limit(drafts, limit)
    }

    /// Explicit-length variant of [`Self::follow`] returning up to `max_draft` chained tokens.
    pub fn follow_with_limit(&mut self, drafts: &[u32], max_draft: usize) -> Option<Vec<u32>> {
        if drafts.is_empty() || max_draft == 0 {
            return None;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return None;
        }

        // 1. O(|drafts|) cursor continuation fast path.
        if let Some(cur) = self.last_match_cursor {
            let after_drafts = cur.next_pos.saturating_add(drafts.len());
            if after_drafts < cur.suffix_bound
                && after_drafts <= self.tokens.len()
                && self.tokens[cur.next_pos..after_drafts] == *drafts
            {
                let avail = cur.suffix_bound - after_drafts;
                let max_take = avail.min(max_draft);
                let mut take = 0usize;
                while take < max_take && !is_global_sam_sentinel(self.tokens[after_drafts + take]) {
                    take += 1;
                }
                if take > 0 {
                    self.last_match_cursor = Some(SamMatchCursor {
                        next_pos: after_drafts,
                        suffix_bound: cur.suffix_bound,
                        last_max_draft: max_draft,
                    });
                    return Some(self.tokens[after_drafts..after_drafts + take].to_vec());
                }
            }
        }

        // 2. Fallback: walk the SAM from `self.last` through `drafts` without mutating history.
        let mut p = self.last as i32;
        let mut matched_len = self.states[self.last].len;
        for &tok in drafts {
            if is_global_sam_sentinel(tok) {
                self.last_match_cursor = None;
                return None;
            }
            while p >= 0 && self.states[p as usize].next.get(tok).is_none() {
                p = self.states[p as usize].link;
                matched_len = if p >= 0 {
                    self.states[p as usize].len
                } else {
                    0
                };
            }
            if p >= 0 {
                let next_s = self.states[p as usize].next.get(tok).unwrap();
                p = next_s as i32;
                matched_len += 1;
            } else {
                p = 0;
                matched_len = 0;
            }
        }
        if p <= 0 {
            self.last_match_cursor = None;
            return None;
        }

        let total_len = self.tokens.len().saturating_add(drafts.len());
        let cur_end_exclusive = self.tokens.len();
        let Some((cont_start, take, suffix_start)) = self.find_best_continuation(
            p as usize,
            matched_len,
            total_len,
            cur_end_exclusive,
            max_draft,
        ) else {
            self.last_match_cursor = None;
            return None;
        };

        let mut clean_take = 0usize;
        while clean_take < take && !is_global_sam_sentinel(self.tokens[cont_start + clean_take]) {
            clean_take += 1;
        }
        if clean_take == 0 {
            self.last_match_cursor = None;
            return None;
        }
        self.last_match_cursor = Some(SamMatchCursor {
            next_pos: cont_start,
            suffix_bound: suffix_start,
            last_max_draft: max_draft,
        });
        Some(self.tokens[cont_start..cont_start + clean_take].to_vec())
    }

    /// Query the longest suffix of `tail` (of length `>= min_match_len`) present anywhere in
    /// `self.tokens`, returning up to `max_draft` continuation tokens and stopping strictly
    /// before any token where `is_separator(tok)` returns `true`.
    ///
    /// Runs in `O(min(|tail|, 256))` time without mutating automaton state or cooldown counters.
    pub fn propose_for_suffix<F>(
        &self,
        tail: &[u32],
        max_draft: usize,
        min_match_len: usize,
        is_separator: F,
    ) -> Option<Vec<u32>>
    where
        F: Fn(u32) -> bool,
    {
        if max_draft == 0
            || min_match_len == 0
            || tail.len() < min_match_len
            || self.tokens.len() <= min_match_len
        {
            return None;
        }

        // Bound walk length to 256 trailing tokens for guaranteed `< 0.01 ms` lookup latency
        // even on 128K-token contexts while supporting arbitrarily long practical code/schema matches.
        let walk_tail = if tail.len() > 256 {
            &tail[tail.len() - 256..]
        } else {
            tail
        };

        let mut state = 0usize;
        let mut matched_len = 0usize;
        for &tok in walk_tail {
            if is_separator(tok) {
                state = 0;
                matched_len = 0;
                continue;
            }
            while state != 0 && self.states[state].next.get(tok).is_none() {
                state = self.states[state].link.max(0) as usize;
                matched_len = self.states[state].len;
            }
            if let Some(next_s) = self.states[state].next.get(tok) {
                state = next_s;
                matched_len += 1;
            } else {
                state = 0;
                matched_len = 0;
            }
        }

        let mut s = state as i32;
        let mut cap_len = matched_len;
        while s > 0 {
            let st = &self.states[s as usize];
            let n = st.len.min(cap_len);
            if n < min_match_len {
                break;
            }

            let candidates = [st.last_pos, st.prev_pos, st.first_pos];
            for (ci, &end_u32) in candidates.iter().enumerate() {
                if end_u32 == NO_POS || candidates[..ci].contains(&end_u32) {
                    continue;
                }
                let end_pos = end_u32 as usize;
                let cont_start = end_pos + 1;
                if end_pos + 1 < n || cont_start >= self.tokens.len() {
                    continue;
                }

                let max_end = (cont_start + max_draft).min(self.tokens.len());
                let mut take = 0usize;
                while cont_start + take < max_end {
                    if is_separator(self.tokens[cont_start + take]) {
                        break;
                    }
                    take += 1;
                }
                if take > 0 {
                    return Some(self.tokens[cont_start..cont_start + take].to_vec());
                }
            }

            s = st.link;
            cap_len = if s > 0 { self.states[s as usize].len } else { 0 };
        }

        None
    }
}

// =============================================================================
// Zero-RAM ContextCopyOnly Widening Burst Window (`7 -> 15 -> 31 -> 63`)
// =============================================================================

/// Initial burst window for zero-RAM `ContextCopyOnly` speculation (`7` drafts, `T=8` verify).
pub const CONTEXT_COPY_BASE_WINDOW: usize = 7;

/// Widened burst window after 1 full-window hit (`15` drafts, `T=16` verify).
pub const CONTEXT_COPY_WIDE_WINDOW: usize = 15;

/// Super-widened burst window after 2 consecutive full-window hits (`31` drafts, `T=32` verify).
pub const CONTEXT_COPY_SUPER_WINDOW: usize = 31;

/// Ultra-widened burst window after 3+ consecutive full-window hits (`63` drafts, `T=64` verify).
pub const CONTEXT_COPY_ULTRA_WINDOW: usize = 63;

/// Stateful widening burst-window controller (`7 -> 15 -> 31 -> 63`, `wide_after_one_window`)
/// for zero-RAM `ContextCopyOnly` speculative decoding (`VibeCodyH/glimmer15-16gb-mac` +
/// `jundot/omlx#7102/#6663`).
///
/// - Starts proposing up to `base_window` (`7`) tokens on a suffix match.
/// - Escalates on consecutive full-window hits (`proposed >= base_window && accepted == proposed`):
///   `7 -> 15 -> 31 -> 63` (clamped cleanly to caller's `max_k`, e.g. `15` for NemoChonk's
///   `NEMOCHONK_MAX_VERIFY_T = 16`, or `31`/`63` when `max_k >= 31`).
/// - Resets immediately back to `base_window` (`7`) on any partial accept (`accepted < proposed`)
///   or suffix miss (`proposed == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCopyWindow {
    base_window: usize,
    wide_window: usize,
    super_window: usize,
    ultra_window: usize,
    wide_streak: u8,
}

impl Default for ContextCopyWindow {
    fn default() -> Self {
        Self::with_tiers(
            CONTEXT_COPY_BASE_WINDOW,
            CONTEXT_COPY_WIDE_WINDOW,
            CONTEXT_COPY_SUPER_WINDOW,
            CONTEXT_COPY_ULTRA_WINDOW,
        )
    }
}

impl ContextCopyWindow {
    /// Create a widening burst-window controller with explicit `base_window` and `wide_window`
    /// (with upper tiers automatically scaled to `31`/`63` or `>= wide_window`).
    pub fn new(base_window: usize, wide_window: usize) -> Self {
        let base = base_window.max(1);
        let wide = wide_window.max(base);
        let super_w = CONTEXT_COPY_SUPER_WINDOW.max(wide);
        let ultra_w = CONTEXT_COPY_ULTRA_WINDOW.max(super_w);
        Self::with_tiers(base, wide, super_w, ultra_w)
    }

    /// Create a widening burst-window controller with explicit 4-tier escalation sizes.
    pub fn with_tiers(
        base_window: usize,
        wide_window: usize,
        super_window: usize,
        ultra_window: usize,
    ) -> Self {
        let base = base_window.max(1);
        let wide = wide_window.max(base);
        let super_w = super_window.max(wide);
        let ultra_w = ultra_window.max(super_w);
        Self {
            base_window: base,
            wide_window: wide,
            super_window: super_w,
            ultra_window: ultra_w,
            wide_streak: 0,
        }
    }

    /// Returns `true` when any widened burst window (`>= 15`) is currently active.
    #[inline]
    pub fn is_wide(&self) -> bool {
        self.wide_streak > 0
    }

    /// Current consecutive full-hit widening tier (`0=base, 1=wide, 2=super, 3=ultra`).
    #[inline]
    pub fn wide_tier(&self) -> u8 {
        self.wide_streak
    }

    /// Effective draft window for the next speculative step, clamped to `max_k`.
    /// Honors `PEWTER_WIDE_CONTEXT_COPY=0` by capping escalation at `wide_window` (`15`).
    #[inline]
    pub fn current_window(&self, max_k: usize) -> usize {
        self.current_window_with_multi_tier(max_k, wide_context_copy_enabled())
    }

    /// Explicit `allow_multi_tier` entry point for deterministic unit tests and A/B toggles.
    #[inline]
    pub fn current_window_with_multi_tier(&self, max_k: usize, allow_multi_tier: bool) -> usize {
        let target = match self.wide_streak {
            0 => self.base_window,
            1 => self.wide_window,
            2 if allow_multi_tier => self.super_window,
            _ if allow_multi_tier => self.ultra_window,
            _ => self.wide_window,
        };
        target.min(max_k)
    }

    /// Update widening state from a verified draft step (`proposed` drafted, `accepted` accepted).
    #[inline]
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed >= self.base_window && accepted >= proposed {
            self.wide_streak = self.wide_streak.saturating_add(1).min(3);
        } else {
            self.wide_streak = 0;
        }
    }

    /// Record a suffix miss (0 drafts proposed, running pure `T=1` solo) and reset window.
    #[inline]
    pub fn observe_miss(&mut self) {
        self.wide_streak = 0;
    }

    /// Reset controller back to the initial `base_window` (`7`).
    #[inline]
    pub fn reset(&mut self) {
        self.wide_streak = 0;
    }

    /// Strip editor/tool line-number prefixes (`12|fn foo()`, `12\tfn foo()`, `  42 | code`,
    /// `42: code`) when `PEWTER_COPY_LINE_NORM` is enabled (default ON); returns `text` verbatim
    /// when `PEWTER_COPY_LINE_NORM=0`.
    #[inline]
    pub fn strip_tool_line_numbers(text: &str) -> String {
        strip_tool_line_numbers(text)
    }

    /// Propose up to `self.current_window(max_k)` verbatim continuation tokens via an `O(1)`
    /// [`PromptIndex`], falling back to an optional line-number-normalized [`PromptIndex`]
    /// when `PEWTER_COPY_LINE_NORM` is enabled.
    pub fn propose_normalized(
        &self,
        raw_index: &PromptIndex,
        norm_index: Option<&PromptIndex>,
        cur_tok: u32,
        max_k: usize,
    ) -> Option<Vec<u32>> {
        let limit = self.current_window(max_k);
        if limit == 0 {
            return None;
        }
        raw_index.propose(cur_tok, limit).or_else(|| {
            if copy_line_norm_enabled() {
                norm_index.and_then(|idx| idx.propose(cur_tok, limit))
            } else {
                None
            }
        })
    }
}

// =============================================================================
// Opt-In Cross-Request Global SAM Cache (`PEWTER_GLOBAL_SAM=1`, `andginja/spark.cu`)
// =============================================================================

/// Default bounded token capacity for [`GlobalSamCache`] (`65,536` tokens).
pub const DEFAULT_GLOBAL_SAM_CAPACITY: usize = 65_536;

/// Reserved high-bit sentinel range (equivalent to unique negative `i32` IDs in
/// `[0x8000_0000, 0xFFFF_FFFD]`) used as unique request-boundary separators so suffix
/// matches and continuations NEVER bridge across two unrelated requests.
pub const GLOBAL_SAM_SENTINEL_BASE: u32 = 0x8000_0000;
const GLOBAL_SAM_SENTINEL_SPAN: u32 = 0x7FFF_FFFD;

/// Returns `true` iff `tok` lies in the reserved [`GlobalSamCache`] request-separator range.
#[inline]
pub fn is_global_sam_sentinel(tok: u32) -> bool {
    tok >= GLOBAL_SAM_SENTINEL_BASE
}

/// Parse an environment flag string for `PEWTER_GLOBAL_SAM` (`1|true|yes|on`).
pub fn parse_global_sam_env_str(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Configuration for the opt-in cross-request [`GlobalSamCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlobalSamConfig {
    /// Opt-in flag (`PEWTER_GLOBAL_SAM=1`, default `false` for strict per-request isolation).
    pub enabled: bool,
    /// Maximum total tokens (including request separators) retained in the global SAM.
    pub capacity: usize,
    /// Minimum suffix match length for cross-request proposals (default `4`).
    pub min_match_len: usize,
}

impl Default for GlobalSamConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            capacity: DEFAULT_GLOBAL_SAM_CAPACITY,
            min_match_len: DEFAULT_MIN_NGRAM,
        }
    }
}

impl GlobalSamConfig {
    /// Build [`GlobalSamConfig`] from environment variables (disabled by default):
    /// - `PEWTER_GLOBAL_SAM=1|true|yes|on` enables cross-request sharing.
    /// - `PEWTER_GLOBAL_SAM_CAPACITY` overrides bounded capacity (default `65536`).
    /// - `PEWTER_GLOBAL_SAM_MIN_MATCH` overrides minimum suffix match length (default `4`).
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        let raw = std::env::var("PEWTER_GLOBAL_SAM").ok();
        cfg.enabled = parse_global_sam_env_str(raw.as_deref());
        if let Ok(cap) = std::env::var("PEWTER_GLOBAL_SAM_CAPACITY")
            && let Ok(parsed) = cap.trim().parse::<usize>()
        {
            cfg.capacity = parsed;
        }
        if let Ok(mm) = std::env::var("PEWTER_GLOBAL_SAM_MIN_MATCH")
            && let Ok(parsed) = mm.trim().parse::<usize>()
        {
            cfg.min_match_len = parsed.max(1);
        }
        cfg
    }
}

/// Snapshot of [`GlobalSamCache`] counters exposed on `GET /v1/global-sam/stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlobalSamStats {
    pub enabled: bool,
    pub capacity: usize,
    pub tokens: usize,
    pub requests_ingested: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resets: u64,
}

struct GlobalSamInner {
    sam: SuffixAutomatonDrafter,
    segments: VecDeque<Vec<u32>>,
    next_sentinel_idx: u32,
    requests_ingested: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    resets: u64,
}

impl GlobalSamInner {
    fn new(min_match_len: usize) -> Self {
        let cfg = SamDrafterConfig {
            base_min_match_len: min_match_len.max(1),
            ..SamDrafterConfig::default()
        };
        Self {
            sam: SuffixAutomatonDrafter::with_config(cfg),
            segments: VecDeque::new(),
            next_sentinel_idx: 0,
            requests_ingested: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            resets: 0,
        }
    }

    #[inline]
    fn alloc_sentinel(&mut self) -> u32 {
        let s = GLOBAL_SAM_SENTINEL_BASE.wrapping_add(self.next_sentinel_idx);
        self.next_sentinel_idx = (self.next_sentinel_idx + 1) % GLOBAL_SAM_SENTINEL_SPAN;
        s
    }

    fn rebuild_from_segments(&mut self) {
        self.sam.reset();
        self.next_sentinel_idx = 0;
        let total: usize = self.segments.iter().map(|s| s.len() + 1).sum();
        self.sam.tokens.reserve(total);
        self.sam.states.reserve(total.saturating_mul(2));
        for idx in 0..self.segments.len() {
            let sep = self.alloc_sentinel();
            let seg = &self.segments[idx];
            for &tok in seg {
                self.sam.feed_token(tok);
            }
            self.sam.feed_token(sep);
        }
    }
}

/// Thread-safe, bounded-capacity cross-request Suffix Automaton cache (`PEWTER_GLOBAL_SAM=1`).
///
/// Separates every ingested request with a unique reserved sentinel token
/// (`>= 0x8000_0000`, equivalent to unique negative `i32` IDs) so suffix matches and
/// proposed continuations NEVER bridge across two unrelated requests, while recalling
/// repeated code, tool schemas, and structured blocks across turns in single-user serving.
pub struct GlobalSamCache {
    cfg: GlobalSamConfig,
    inner: Mutex<GlobalSamInner>,
}

impl GlobalSamCache {
    /// Create a new [`GlobalSamCache`] with explicit [`GlobalSamConfig`].
    pub fn new(cfg: GlobalSamConfig) -> Self {
        let min_match = cfg.min_match_len.max(1);
        Self {
            cfg: GlobalSamConfig {
                min_match_len: min_match,
                ..cfg
            },
            inner: Mutex::new(GlobalSamInner::new(min_match)),
        }
    }

    /// Create an enabled [`GlobalSamCache`] with the specified bounded token `capacity`.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::new(GlobalSamConfig {
            enabled: true,
            capacity,
            min_match_len: DEFAULT_MIN_NGRAM,
        })
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cfg.capacity
    }

    #[inline]
    pub fn config(&self) -> &GlobalSamConfig {
        &self.cfg
    }

    /// Number of indexed tokens (including unique request separators) currently held in the SAM.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).sam.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear all indexed requests and reset the underlying Suffix Automaton cleanly.
    pub fn reset(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.sam.reset();
        inner.segments.clear();
        inner.next_sentinel_idx = 0;
        inner.resets += 1;
    }

    /// Ingest a completed request's token sequence, isolating it with a unique sentinel separator
    /// and evicting oldest requests if needed to stay strictly within `capacity`.
    pub fn ingest_request(&self, tokens: &[u32]) {
        if !self.cfg.enabled || self.cfg.capacity <= 1 || tokens.is_empty() {
            return;
        }

        let max_seg_len = self.cfg.capacity - 1;
        let mut truncated = false;
        let clean: Vec<u32> = if tokens.iter().any(|&t| is_global_sam_sentinel(t)) {
            let filtered: Vec<u32> = tokens
                .iter()
                .copied()
                .filter(|&t| !is_global_sam_sentinel(t))
                .collect();
            if filtered.len() > max_seg_len {
                truncated = true;
                filtered[filtered.len() - max_seg_len..].to_vec()
            } else {
                filtered
            }
        } else if tokens.len() > max_seg_len {
            truncated = true;
            tokens[tokens.len() - max_seg_len..].to_vec()
        } else {
            tokens.to_vec()
        };

        if clean.is_empty() {
            return;
        }

        let needed = clean.len() + 1; // tokens + 1 unique sentinel separator
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if truncated {
            inner.evictions += 1;
        }

        if inner.sam.len() + needed > self.cfg.capacity {
            let mut retained: usize = inner.segments.iter().map(|s| s.len() + 1).sum();
            while retained + needed > self.cfg.capacity {
                if let Some(old) = inner.segments.pop_front() {
                    retained = retained.saturating_sub(old.len() + 1);
                    inner.evictions += 1;
                } else {
                    break;
                }
            }
            inner.rebuild_from_segments();
        }

        let sep = inner.alloc_sentinel();
        inner.sam.feed_slice(&clean);
        inner.sam.feed_token(sep);
        inner.segments.push_back(clean);
        inner.requests_ingested += 1;
    }

    /// Propose up to `k` verbatim continuation tokens matching the longest suffix of `tail`
    /// stored in a prior request. Stops strictly before any request-boundary sentinel so
    /// continuations NEVER leak across unrelated requests.
    pub fn propose_suffix(&self, tail: &[u32], k: usize) -> Option<Vec<u32>> {
        if !self.cfg.enabled || k == 0 || tail.is_empty() {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let res = inner.sam.propose_for_suffix(
            tail,
            k,
            self.cfg.min_match_len,
            is_global_sam_sentinel,
        );
        if res.is_some() {
            inner.hits += 1;
        } else {
            inner.misses += 1;
        }
        res
    }

    /// Snapshot exact cache statistics.
    pub fn stats(&self) -> GlobalSamStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        GlobalSamStats {
            enabled: self.cfg.enabled,
            capacity: self.cfg.capacity,
            tokens: inner.sam.len(),
            requests_ingested: inner.requests_ingested,
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
            resets: inner.resets,
        }
    }
}

// =============================================================================
// Opt-In `--bulk-copy` 64–128-Row Prefill Verification Tracker (`DeeStiz/quench`)
// =============================================================================

/// Consecutive full copy-only blocks required before escalating to 64–128-row bulk verification.
pub const BULK_COPY_ESCALATION_THRESHOLD: usize = 3;

/// Default minimum sequence position before escalating to bulk copy verification (`2051`).
pub const BULK_COPY_DEFAULT_MIN_POS: usize = 2051;

/// Minimum remaining generation budget required to consider bulk copy escalation (`16`).
pub const BULK_COPY_MIN_REMAINING: usize = 16;

/// Minimum proposed block length counted as a full copy block toward escalation (`7`).
pub const BULK_COPY_MIN_FULL_BLOCK: usize = 7;

/// Smaller bulk verification continuation length (`64` draft tokens -> `65` total rows).
pub const BULK_COPY_SMALL_LEN: usize = 64;

/// Larger bulk verification continuation length (`128` draft tokens -> `129` total rows).
pub const BULK_COPY_LARGE_LEN: usize = 128;

/// Parse an environment value for `PEWTER_BULK_COPY` (`1|true|yes|on` -> `true`, default `false`).
#[inline]
pub fn parse_bulk_copy_env_str(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Returns `true` when `PEWTER_BULK_COPY` is explicitly enabled (`"1"` / `"true"` / `"yes"` / `"on"`).
/// Opt-in and disabled (`false`) by default.
#[inline]
pub fn bulk_copy_env_enabled() -> bool {
    let raw = std::env::var("PEWTER_BULK_COPY").ok();
    parse_bulk_copy_env_str(raw.as_deref())
}

/// Shared state machine controlling opt-in `--bulk-copy` 64–128-row prefill verification
/// for long repeated spans (inspired by `DeeStiz/quench` `docs/copy-drafts.md`).
///
/// Escalates only after `>= 3` consecutive full copy blocks (`proposed >= 7 && accepted == proposed`)
/// at sequence position `pos >= min_pos` (default `2051`) with `max_remaining >= 16`.
/// Any partial acceptance, short block, or non-copy block immediately resets the streak to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BulkCopyTracker {
    /// Consecutive full copy-only blocks (`proposed >= 7 && accepted == proposed`).
    pub consecutive_full_copy_blocks: usize,
    /// Opt-in enable flag (`false` by default unless `--bulk-copy` or `PEWTER_BULK_COPY=1`).
    pub enabled: bool,
    /// Minimum sequence position before escalating to bulk verification (default `2051`).
    pub min_pos: usize,
}

impl Default for BulkCopyTracker {
    fn default() -> Self {
        Self::new(false)
    }
}

impl BulkCopyTracker {
    /// Construct a tracker with explicit `enabled` flag and default `min_pos = 2051`.
    #[inline]
    pub const fn new(enabled: bool) -> Self {
        Self {
            consecutive_full_copy_blocks: 0,
            enabled,
            min_pos: BULK_COPY_DEFAULT_MIN_POS,
        }
    }

    /// Construct a tracker with explicit `enabled` flag and custom `min_pos`.
    #[inline]
    pub const fn with_min_pos(enabled: bool, min_pos: usize) -> Self {
        Self {
            consecutive_full_copy_blocks: 0,
            enabled,
            min_pos,
        }
    }

    /// Construct a tracker honoring `PEWTER_BULK_COPY` (default `false`).
    #[inline]
    pub fn from_env() -> Self {
        Self::new(bulk_copy_env_enabled())
    }

    /// Reset consecutive full-copy streak to `0`.
    #[inline]
    pub fn reset(&mut self) {
        self.consecutive_full_copy_blocks = 0;
    }

    /// Record the outcome of a copy-only speculative verification block.
    ///
    /// Increments `consecutive_full_copy_blocks` iff `proposed >= 7 && accepted == proposed`;
    /// otherwise resets the streak to `0`.
    #[inline]
    pub fn record_copy_block(&mut self, proposed: usize, accepted: usize) {
        if proposed >= BULK_COPY_MIN_FULL_BLOCK && accepted == proposed {
            self.consecutive_full_copy_blocks =
                self.consecutive_full_copy_blocks.saturating_add(1);
        } else {
            self.consecutive_full_copy_blocks = 0;
        }
    }

    /// Record any non-copy block (DFlash-2 neural draft or solo `T=1` step), resetting the streak.
    #[inline]
    pub fn record_non_copy_block(&mut self) {
        self.consecutive_full_copy_blocks = 0;
    }

    /// Returns `true` when all escalation gates are met:
    /// `enabled && consecutive_full_copy_blocks >= 3 && pos >= min_pos && max_remaining >= 16`.
    #[inline]
    pub fn should_escalate(&self, pos: usize, max_remaining: usize) -> bool {
        self.enabled
            && self.consecutive_full_copy_blocks >= BULK_COPY_ESCALATION_THRESHOLD
            && pos >= self.min_pos
            && max_remaining >= BULK_COPY_MIN_REMAINING
    }

    /// Choose the bulk verification draft length (`128`, `64`, or `0` to fall back to normal 7-row copy).
    #[inline]
    pub fn choose_bulk_len(&self, available_cont: usize, max_remaining: usize) -> usize {
        let avail = available_cont.min(max_remaining);
        if avail >= BULK_COPY_LARGE_LEN {
            BULK_COPY_LARGE_LEN
        } else if avail >= BULK_COPY_SMALL_LEN {
            BULK_COPY_SMALL_LEN
        } else {
            0
        }
    }
}

// =============================================================================
// Lazy JSON-Unescaped & Line-Number-Stripped Context-Copy Index
// (inspired by `jundot/omlx` `bdefd378`, `5883092a`, gated by `PEWTER_LAZY_COPY_INDEX`)
// =============================================================================

/// Bounded block size (`8 KiB`) processed per lazy indexing step so long prompts never stall TTFT.
pub const LAZY_COPY_BLOCK_BYTES: usize = 8192;

/// Minimum unescaped JSON string length worth indexing as a copyable fragment.
const MIN_JSON_FRAGMENT_BYTES: usize = 8;

/// Parse `PEWTER_LAZY_COPY_INDEX` env value (`0` / `false` / `no` / `off` disables; default `true` ON).
#[inline]
pub fn parse_lazy_copy_index_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when lazy JSON-unescaped & line-number-stripped context-copy drafting
/// (`PEWTER_LAZY_COPY_INDEX`, default `true` ON) is enabled.
#[inline]
pub fn lazy_copy_index_enabled() -> bool {
    let raw = std::env::var("PEWTER_LAZY_COPY_INDEX").ok();
    parse_lazy_copy_index_env_str(raw.as_deref())
}

#[inline]
fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 {
        return None;
    }
    let mut val = 0u16;
    for &b in &bytes[..4] {
        let d = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | d;
    }
    Some(val)
}

/// Scan `text` for JSON string literals containing escape sequences (`\"`, `\n`, `\t`, `\\`,
/// `\r`, `\/`, `\uXXXX`) and return their unescaped contents so prompt-lookup speculation can
/// match unescaped code written by the model against JSON-encoded tool outputs in the prompt.
pub fn unescape_json_string_fragments(text: &str) -> Vec<String> {
    if !text.contains('\\') || !text.contains('"') {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < n {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        // Scan candidate JSON string literal starting after opening `"`.
        let mut j = i + 1;
        let mut buf = String::new();
        let mut saw_escape = false;
        let mut closed = false;

        while j < n {
            let b = bytes[j];
            if b == b'"' {
                closed = true;
                j += 1;
                break;
            }
            if b == b'\n' || b == b'\r' {
                // Unescaped newline terminates a valid JSON string literal.
                break;
            }
            if b == b'\\' {
                if j + 1 >= n {
                    break;
                }
                let esc = bytes[j + 1];
                match esc {
                    b'"' => {
                        buf.push('"');
                        saw_escape = true;
                        j += 2;
                    }
                    b'\\' => {
                        buf.push('\\');
                        saw_escape = true;
                        j += 2;
                    }
                    b'/' => {
                        buf.push('/');
                        saw_escape = true;
                        j += 2;
                    }
                    b'n' => {
                        buf.push('\n');
                        saw_escape = true;
                        j += 2;
                    }
                    b'r' => {
                        buf.push('\r');
                        saw_escape = true;
                        j += 2;
                    }
                    b't' => {
                        buf.push('\t');
                        saw_escape = true;
                        j += 2;
                    }
                    b'b' => {
                        buf.push('\u{0008}');
                        saw_escape = true;
                        j += 2;
                    }
                    b'f' => {
                        buf.push('\u{000C}');
                        saw_escape = true;
                        j += 2;
                    }
                    b'u' if j + 6 <= n => {
                        if let Some(u1) = parse_hex4(&bytes[j + 2..j + 6]) {
                            if (0xD800..=0xDBFF).contains(&u1)
                                && j + 12 <= n
                                && bytes[j + 6] == b'\\'
                                && bytes[j + 7] == b'u'
                                && let Some(u2) = parse_hex4(&bytes[j + 8..j + 12])
                                && (0xDC00..=0xDFFF).contains(&u2)
                            {
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(cp) {
                                    buf.push(ch);
                                    saw_escape = true;
                                    j += 12;
                                    continue;
                                }
                            }
                            if let Some(ch) = char::from_u32(u1 as u32) {
                                buf.push(ch);
                                saw_escape = true;
                                j += 6;
                                continue;
                            }
                        }
                        break;
                    }
                    _ => break,
                }
            } else if b < 0x80 {
                buf.push(b as char);
                j += 1;
            } else if let Some(ch) = text[j..].chars().next() {
                buf.push(ch);
                j += ch.len_utf8();
            } else {
                break;
            }
        }

        if closed && saw_escape && buf.len() >= MIN_JSON_FRAGMENT_BYTES {
            out.push(buf);
            i = j;
        } else {
            i += 1;
        }
    }

    out
}

/// Strip a single leading editor/tool line-number prefix from `line` (preserving code
/// indentation after the delimiter). Matches:
/// - `"  42 | code"` / `"42| code"` / `"  42│code"`
/// - `"  42: code"` / `"42: code"`
/// - `"   42\tcode"` / `"  42→code"`
fn strip_single_line_number_prefix(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    let digit_start = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let num_digits = i - digit_start;
    if num_digits == 0 || num_digits > 7 || i >= bytes.len() {
        return None;
    }

    let rest = &line[i..];
    // Pattern 1: `<digits>\t` or `<digits>→` (cat -n / Claude Code Read format)
    if let Some(after) = rest.strip_prefix('\t').or_else(|| rest.strip_prefix('→')) {
        return Some(after);
    }
    // Pattern 2: `<digits>: ` (rg -n / grep -n format)
    if let Some(after) = rest.strip_prefix(": ") {
        return Some(after);
    }
    // Pattern 3: `<digits> | ` / `<digits> │ ` (spaced gutter) vs `<digits>|` / `<digits>│` (compact gutter)
    if let Some(after_sp) = rest.strip_prefix(' ') {
        if let Some(after_bar) = after_sp
            .strip_prefix('|')
            .or_else(|| after_sp.strip_prefix('│'))
        {
            return Some(after_bar.strip_prefix(' ').unwrap_or(after_bar));
        }
    } else if let Some(after_bar) = rest
        .strip_prefix('|')
        .or_else(|| rest.strip_prefix('│'))
    {
        return Some(after_bar);
    }
    None
}

/// Strip leading editor line-number prefixes (`"  42 | "`, `"42: "`, `"42\t"`, `"42→"`) from
/// lines in `text`. Returns `Some(stripped)` iff at least one line was stripped.
pub fn strip_line_number_prefixes(text: &str) -> Option<String> {
    let mut stripped_lines = 0usize;
    let mut out = String::with_capacity(text.len());
    for chunk in text.split_inclusive('\n') {
        let (line, nl) = if let Some(l) = chunk.strip_suffix("\r\n") {
            (l, "\r\n")
        } else if let Some(l) = chunk.strip_suffix('\n') {
            (l, "\n")
        } else {
            (chunk, "")
        };
        if let Some(clean) = strip_single_line_number_prefix(line) {
            stripped_lines += 1;
            out.push_str(clean);
        } else {
            out.push_str(line);
        }
        out.push_str(nl);
    }
    if stripped_lines > 0 {
        Some(out)
    } else {
        None
    }
}

/// Unconditionally strip tool/editor line-number prefixes (`12|fn foo()`, `12\tfn foo()`,
/// `  42 | code`, `42: code`, `42→code`), returning the cleaned text (or original text if
/// no line-number prefixes were found).
pub fn strip_tool_line_numbers_always(text: &str) -> String {
    strip_line_number_prefixes(text).unwrap_or_else(|| text.to_string())
}

/// Strip tool/editor line-number prefixes (`12|fn foo()`, `12\tfn foo()`, etc.) when
/// `PEWTER_COPY_LINE_NORM` is enabled (default ON); returns `text` verbatim when disabled.
pub fn strip_tool_line_numbers(text: &str) -> String {
    if copy_line_norm_enabled() {
        strip_tool_line_numbers_always(text)
    } else {
        text.to_string()
    }
}

/// Extract all normalized copyable text variants from a bounded prompt block:
/// 1. Unescaped JSON string values (and line-number-stripped forms of those values), and
/// 2. Line-number-stripped form of the block itself.
pub fn extract_normalized_copy_variants(block: &str) -> Vec<String> {
    let mut variants = Vec::new();
    for frag in unescape_json_string_fragments(block) {
        if let Some(stripped) = strip_line_number_prefixes(&frag) {
            variants.push(stripped);
        }
        variants.push(frag);
    }
    if let Some(stripped) = strip_line_number_prefixes(block) {
        variants.push(stripped);
    }
    variants
}

/// Split `text` into UTF-8-safe blocks of at most `max_block_bytes` (preferring newline
/// boundaries so editor lines and JSON fields are rarely torn across block boundaries).
fn split_text_into_bounded_blocks(text: &str, max_block_bytes: usize) -> Vec<String> {
    let cap = max_block_bytes.max(64);
    let mut blocks = Vec::new();
    let mut start = 0usize;
    let total = text.len();
    while start < total {
        let remaining = total - start;
        if remaining <= cap {
            blocks.push(text[start..].to_string());
            break;
        }
        let mut end = start + cap;
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            if let Some(ch) = text[start..].chars().next() {
                end = start + ch.len_utf8();
            } else {
                break;
            }
        } else if let Some(nl_rel) = text[start..end].rfind('\n')
            && nl_rel >= cap / 4
        {
            end = start + nl_rel + 1;
        }
        blocks.push(text[start..end].to_string());
        start = end;
    }
    blocks
}

/// Lazy, bounded-8K-block JSON-unescaped & line-number-stripped context-copy drafter
/// (`PEWTER_LAZY_COPY_INDEX`, default `true` ON).
///
/// Prompt text is queued into bounded `8 KiB` blocks with zero upfront tokenization cost.
/// On a copy miss, blocks are normalized (JSON unescaping + editor line-number stripping) and
/// indexed into an isolated [`SuffixAutomatonDrafter`] on demand, stopping at the first hit.
pub struct LazyContextCopyIndex {
    enabled: bool,
    block_bytes: usize,
    pending_blocks: VecDeque<String>,
    sam: SuffixAutomatonDrafter,
    next_sentinel_idx: u32,
    blocks_indexed: usize,
    variants_indexed: usize,
}

impl Default for LazyContextCopyIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LazyContextCopyIndex {
    /// Construct a new lazy context-copy index honoring `PEWTER_LAZY_COPY_INDEX` (default ON).
    pub fn new() -> Self {
        Self::with_block_bytes(lazy_copy_index_enabled(), LAZY_COPY_BLOCK_BYTES)
    }

    /// Construct with explicit `enabled` flag and default `8 KiB` block size.
    pub fn with_enabled(enabled: bool) -> Self {
        Self::with_block_bytes(enabled, LAZY_COPY_BLOCK_BYTES)
    }

    /// Construct with explicit `enabled` flag and custom per-block byte cap.
    pub fn with_block_bytes(enabled: bool, block_bytes: usize) -> Self {
        Self {
            enabled,
            block_bytes: block_bytes.max(64),
            pending_blocks: VecDeque::new(),
            sam: SuffixAutomatonDrafter::new(),
            next_sentinel_idx: 0,
            blocks_indexed: 0,
            variants_indexed: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn pending_blocks(&self) -> usize {
        self.pending_blocks.len()
    }

    #[inline]
    pub fn blocks_indexed(&self) -> usize {
        self.blocks_indexed
    }

    #[inline]
    pub fn variants_indexed(&self) -> usize {
        self.variants_indexed
    }

    #[inline]
    fn alloc_sentinel(&mut self) -> u32 {
        let s = GLOBAL_SAM_SENTINEL_BASE.wrapping_add(self.next_sentinel_idx);
        self.next_sentinel_idx = (self.next_sentinel_idx + 1) % GLOBAL_SAM_SENTINEL_SPAN;
        s
    }

    /// Queue prompt text into bounded `8 KiB` blocks without tokenizing yet.
    pub fn push_prompt_text(&mut self, text: &str) {
        if !self.enabled || text.is_empty() {
            return;
        }
        for blk in split_text_into_bounded_blocks(text, self.block_bytes) {
            self.pending_blocks.push_back(blk);
        }
    }

    /// Lazily process and index at most ONE pending `8 KiB` block (most recent first).
    /// Returns `true` if a block was popped and processed.
    pub fn index_next_block<F>(&mut self, mut tokenize: F) -> bool
    where
        F: FnMut(&str) -> Vec<u32>,
    {
        if !self.enabled {
            return false;
        }
        let Some(block) = self.pending_blocks.pop_back() else {
            return false;
        };
        self.blocks_indexed += 1;
        for variant in extract_normalized_copy_variants(&block) {
            let toks = tokenize(&variant);
            if !toks.is_empty() {
                let sep = self.alloc_sentinel();
                self.sam.feed_slice(&toks);
                self.sam.feed_token(sep);
                self.variants_indexed += 1;
            }
        }
        true
    }

    /// Query for a suffix match against normalized (JSON-unescaped & line-number-stripped)
    /// prompt blocks, lazily indexing pending `8 KiB` blocks (up to `max_blocks_per_query`)
    /// only when needed and stopping immediately upon the first hit.
    pub fn propose_lazy<F>(
        &mut self,
        tail: &[u32],
        max_draft: usize,
        min_match_len: usize,
        max_blocks_per_query: usize,
        mut tokenize: F,
    ) -> Option<Vec<u32>>
    where
        F: FnMut(&str) -> Vec<u32>,
    {
        if !self.enabled || max_draft == 0 || min_match_len == 0 || tail.len() < min_match_len {
            return None;
        }
        if let Some(hit) = self
            .sam
            .propose_for_suffix(tail, max_draft, min_match_len, is_global_sam_sentinel)
        {
            return Some(hit);
        }

        let budget = max_blocks_per_query.max(1);
        for _ in 0..budget {
            if !self.index_next_block(&mut tokenize) {
                break;
            }
            if let Some(hit) =
                self.sam
                    .propose_for_suffix(tail, max_draft, min_match_len, is_global_sam_sentinel)
            {
                return Some(hit);
            }
        }
        None
    }

    /// Chain directly after previously proposed `drafts` inside the normalized SAM index.
    pub fn follow(&mut self, drafts: &[u32], max_draft: usize) -> Option<Vec<u32>> {
        if !self.enabled {
            return None;
        }
        self.sam.follow_with_limit(drafts, max_draft)
    }

    /// Reset all pending blocks, indexed SAM state, and counters.
    pub fn reset(&mut self) {
        self.pending_blocks.clear();
        self.sam.reset();
        self.next_sentinel_idx = 0;
        self.blocks_indexed = 0;
        self.variants_indexed = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_4gram_match_returns_up_to_k_draft_tokens() {
        // 4-gram [10, 20, 30, 40] followed by 7 continuation tokens [50..=110], then unrelated tokens,
        // then trailing [10, 20, 30] + cur_tok = 40.
        let fed = vec![
            1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 999, 888, 10, 20, 30,
        ];
        let (drafts, len) = propose_prompt_lookup(&fed, 40, 7).expect("expected 4-gram match");
        assert_eq!(len, 7);
        assert_eq!(drafts, [50, 60, 70, 80, 90, 100, 110]);

        // Respects smaller requested k_draft (e.g. adaptive k_draft = 3 or 5).
        let (drafts3, len3) = propose_prompt_lookup(&fed, 40, 3).expect("expected 4-gram match");
        assert_eq!(len3, 3);
        assert_eq!(&drafts3[..3], &[50, 60, 70]);
        assert_eq!(&drafts3[3..], &[0, 0, 0, 0]);
    }

    #[test]
    fn prefers_5gram_match_over_more_recent_4gram_match() {
        // Older 5-gram [10, 20, 30, 40, 50] -> [101, 102, 103, 104, 105, 106, 107]
        // Newer 4-gram [99, 20, 30, 40, 50] -> [201, 202, 203, 204, 205, 206, 207]
        // Context suffix is [10, 20, 30, 40] + cur_tok = 50 -> should prefer the 5-gram!
        let fed = vec![
            10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106, 107, 99, 20, 30, 40, 50, 201, 202,
            203, 204, 205, 206, 207, 777, 10, 20, 30, 40,
        ];
        let (drafts, len) = propose_prompt_lookup(&fed, 50, 7).expect("expected 5-gram match");
        assert_eq!(len, 7);
        assert_eq!(drafts, [101, 102, 103, 104, 105, 106, 107]);
    }

    #[test]
    fn prefers_most_recent_occurrence_among_same_ngram_length() {
        // Two 5-gram occurrences of [10, 20, 30, 40, 50]; the more recent one must win.
        let fed = vec![
            10, 20, 30, 40, 50, 111, 112, 113, 114, 555, 556, 10, 20, 30, 40, 50, 211, 212, 213,
            214, 215, 216, 217, 777, 10, 20, 30, 40,
        ];
        let (drafts, len) = propose_prompt_lookup(&fed, 50, 7).expect("expected recent 5-gram");
        assert_eq!(len, 7);
        assert_eq!(drafts, [211, 212, 213, 214, 215, 216, 217]);

        // Two 4-gram occurrences of [20, 30, 40, 50] (different preceding tokens, no 5-gram match).
        let fed4 = vec![
            1, 20, 30, 40, 50, 301, 302, 303, 304, 999, 2, 20, 30, 40, 50, 401, 402, 403, 404, 405,
            888, 3, 20, 30, 40,
        ];
        let (drafts4, len4) = propose_prompt_lookup(&fed4, 50, 5).expect("expected recent 4-gram");
        assert_eq!(len4, 5);
        assert_eq!(&drafts4[..5], &[401, 402, 403, 404, 405]);
    }

    #[test]
    fn returns_none_when_no_4gram_match_exists() {
        // Only a 3-gram [20, 30, 40] matches; default min_ngram = 4 must reject it.
        let fed = vec![1, 20, 30, 40, 50, 60, 70, 80, 99, 20, 30];
        assert_eq!(propose_prompt_lookup(&fed, 40, 7), None);

        // With explicit min_ngram = 3, the same 3-gram matches cleanly.
        let cfg3 = PromptLookupConfig {
            min_ngram: 3,
            max_ngram: 5,
            max_scan_window: None,
        };
        let (drafts, len) =
            propose_prompt_lookup_with_config(&fed, 40, 7, cfg3).expect("expected 3-gram match");
        assert_eq!(len, 5);
        assert_eq!(&drafts[..5], &[50, 60, 70, 80, 99]);

        // Empty, too-short, or k_draft = 0 inputs return None safely.
        assert_eq!(propose_prompt_lookup(&[], 40, 7), None);
        assert_eq!(propose_prompt_lookup(&[10, 20, 30, 40, 10, 20, 30], 40, 7), None);
        assert_eq!(
            propose_prompt_lookup(&[10, 20, 30, 40, 50, 10, 20, 30], 40, 0),
            None
        );
    }

    #[test]
    fn short_tail_clamps_before_active_suffix() {
        // Match at index 0 is [10, 20, 30, 40]; only 2 tokens [55, 66] sit before the active suffix
        // [10, 20, 30] (at indices 6..9). Must clamp matched_len to 2 instead of reading into suffix.
        let fed = vec![10, 20, 30, 40, 55, 66, 10, 20, 30];
        let (drafts, len) = propose_prompt_lookup(&fed, 40, 7).expect("expected clamped match");
        assert_eq!(len, 2);
        assert_eq!(&drafts[..2], &[55, 66]);
        assert_eq!(&drafts[2..], &[0, 0, 0, 0, 0]);

        // Minimum possible 1-token continuation (len = 8 = 2 * min_ngram).
        let fed1 = vec![10, 20, 30, 40, 77, 10, 20, 30];
        let (drafts1, len1) = propose_prompt_lookup(&fed1, 40, 7).expect("expected 1-token match");
        assert_eq!(len1, 1);
        assert_eq!(drafts1[0], 77);
    }

    #[test]
    fn skips_recent_self_repetition_cycles_but_allows_earlier_prompt_match() {
        // Pure repeating 5-token cycle at the tail: [1,2,3,4,5] x 2 + [1,2,3] + cur_tok=4.
        let cycle_only = vec![99, 88, 77, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(propose_prompt_lookup(&cycle_only, 4, 7), None);

        // Pure single-token repetition: [7; 16] + cur_tok=7 -> must return None.
        let mono_cycle = vec![7u32; 16];
        assert_eq!(propose_prompt_lookup(&mono_cycle, 7, 7), None);

        // If [7,7,7,7] genuinely appeared earlier followed by non-7 tokens before the run of 7s,
        // skip the cyclic tail and recover the genuine earlier continuation!
        let mut mono_with_earlier = vec![7, 7, 7, 7, 100, 101, 102, 103];
        mono_with_earlier.extend_from_slice(&[7; 12]);
        let (md, ml) =
            propose_prompt_lookup(&mono_with_earlier, 7, 4).expect("expected earlier non-cyclic match");
        assert_eq!(ml, 4);
        assert_eq!(&md[..4], &[100, 101, 102, 103]);

        // If [1,2,3,4] genuinely occurred earlier in the prompt before the recent self-cycle,
        // skip the cyclic tail echoes and match the genuine earlier prompt occurrence!
        let mut with_earlier = vec![1, 2, 3, 4, 501, 502, 503, 504, 505, 506, 507, 99, 88, 77];
        with_earlier.extend_from_slice(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]);
        let (drafts, len) =
            propose_prompt_lookup(&with_earlier, 4, 7).expect("expected earlier genuine match");
        assert_eq!(len, 7);
        assert_eq!(drafts, [501, 502, 503, 504, 505, 506, 507]);
    }

    #[test]
    fn sam_proposes_k7_and_k15_and_arbitrary_long_suffix_matches() {
        let mut sam = SuffixAutomatonDrafter::new();
        // Build a > 2000-token context with a 24-token code span followed by 15 unique continuation tokens.
        let mut ctx: Vec<u32> = (10_000..11_000).collect();
        let pattern: Vec<u32> = (100..124).collect();
        let continuation: Vec<u32> = (500..515).collect();
        ctx.extend_from_slice(&pattern);
        ctx.extend_from_slice(&continuation);
        ctx.extend(20_000..21_200);
        ctx.extend_from_slice(&pattern);

        sam.feed_slice(&ctx);
        assert_eq!(sam.len(), ctx.len());

        // Pack-of-Pups k=7
        let d7 = sam.propose(7).expect("expected k=7 SAM match");
        assert_eq!(d7, continuation[..7]);

        // Muse Glimmer k=15
        let d15 = sam.propose(15).expect("expected k=15 SAM match");
        assert_eq!(d15, continuation[..15]);

        // Zero-allocation slice variant
        let mut buf = [0u32; 15];
        let n = sam.propose_into(&mut buf);
        assert_eq!(n, 15);
        assert_eq!(&buf[..n], continuation.as_slice());
    }

    #[test]
    fn sam_prefers_longest_suffix_and_most_recent_occurrence() {
        let mut sam = SuffixAutomatonDrafter::new();
        // Earlier 6-gram [10,20,30,40,50,60] -> [101..108]
        // Later 4-gram [99,30,40,50,60] -> [201..208]
        // Active suffix [10,20,30,40,50,60] must prefer the longer 6-gram!
        let ctx = vec![
            10, 20, 30, 40, 50, 60, 101, 102, 103, 104, 105, 106, 107, 99, 30, 40, 50, 60, 201,
            202, 203, 204, 205, 206, 207, 777, 10, 20, 30, 40, 50, 60,
        ];
        sam.feed_slice(&ctx);
        assert_eq!(
            sam.propose(7),
            Some(vec![101, 102, 103, 104, 105, 106, 107])
        );

        // Two equal-length 5-gram occurrences: the most recent one must win!
        sam.reset();
        let ctx2 = vec![
            10, 20, 30, 40, 50, 111, 112, 113, 114, 555, 556, 10, 20, 30, 40, 50, 211, 212, 213,
            214, 215, 216, 217, 777, 10, 20, 30, 40, 50,
        ];
        sam.feed_slice(&ctx2);
        assert_eq!(
            sam.propose(7),
            Some(vec![211, 212, 213, 214, 215, 216, 217])
        );
    }

    #[test]
    fn sam_ewma_tightens_min_match_len_and_enforces_rejection_cooldown() {
        let mut sam = SuffixAutomatonDrafter::new();
        // Only a 4-gram [10, 20, 30, 40] repeats (not a 6-gram or 8-gram).
        let ctx = vec![
            1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 999, 888, 10, 20, 30, 40,
        ];
        sam.feed_slice(&ctx);
        assert_eq!(sam.effective_min_match_len(), 4);
        assert_eq!(sam.propose(4), Some(vec![50, 60, 70, 80]));

        // Miss #1 -> cooldown = 2 rounds, min_match_len tightens 4 -> 6!
        sam.observe_outcome(4, 0);
        assert_eq!(sam.cooldown_remaining(), 2);
        assert_eq!(sam.effective_min_match_len(), 6);
        assert_eq!(sam.propose(4), None);
        assert_eq!(sam.cooldown_remaining(), 1);
        assert_eq!(sam.propose(4), None);
        assert_eq!(sam.cooldown_remaining(), 0);
        // After cooldown expires, 4-gram is still rejected because min_match_len == 6.
        assert_eq!(sam.propose(4), None);

        // Miss #2 -> cooldown = 3 rounds, min_match_len tightens -> 8!
        sam.observe_outcome(4, 0);
        assert_eq!(sam.cooldown_remaining(), 3);
        assert_eq!(sam.effective_min_match_len(), 8);
        for _ in 0..3 {
            assert_eq!(sam.propose(4), None);
        }
        assert_eq!(sam.cooldown_remaining(), 0);

        // Miss #3 -> cooldown caps at 4 rounds!
        sam.observe_outcome(4, 0);
        assert_eq!(sam.cooldown_remaining(), 4);
        for _ in 0..4 {
            assert_eq!(sam.propose(4), None);
        }

        // Accepted hits recover EWMA and relax min_match_len back down to 4.
        sam.observe_outcome(8, 8);
        assert_eq!(sam.cooldown_remaining(), 0);
        sam.observe_outcome(8, 8);
        sam.observe_outcome(8, 8);
        assert_eq!(sam.effective_min_match_len(), 4);
        assert_eq!(sam.propose(4), Some(vec![50, 60, 70, 80]));
    }

    #[test]
    fn sam_excludes_self_repetition_cycles_and_recovers_earlier_match() {
        let mut sam = SuffixAutomatonDrafter::new();
        // Pure repeating 5-token cycle at the tail -> must return None.
        sam.feed_slice(&[99, 88, 77, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4]);
        assert_eq!(sam.propose(7), None);

        // Pure single-token repetition -> must return None.
        sam.reset();
        sam.feed_slice(&[7u32; 17]);
        assert_eq!(sam.propose(7), None);

        // Earlier genuine occurrence before cyclic tail must still be recovered via first_pos!
        sam.reset();
        let mut with_earlier = vec![1, 2, 3, 4, 501, 502, 503, 504, 505, 506, 507, 99, 88, 77];
        with_earlier.extend_from_slice(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4]);
        sam.feed_slice(&with_earlier);
        assert_eq!(
            sam.propose(7),
            Some(vec![501, 502, 503, 504, 505, 506, 507])
        );
    }

    #[test]
    fn sam_propose_after_matches_without_mutating_state() {
        let mut sam = SuffixAutomatonDrafter::new();
        let fed = vec![
            1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 999, 888, 10, 20, 30,
        ];
        sam.feed_slice(&fed);
        let len_before = sam.len();

        let got = sam.propose_after(40, 7).expect("expected propose_after match");
        assert_eq!(got, vec![50, 60, 70, 80, 90, 100, 110]);
        assert_eq!(sam.len(), len_before, "propose_after must not mutate SAM");

        // Now feeding 40 and calling propose(7) yields the exact same continuation.
        sam.feed_token(40);
        assert_eq!(sam.propose(7), Some(vec![50, 60, 70, 80, 90, 100, 110]));
    }

    #[test]
    fn context_copy_window_widens_7_to_15_and_resets_on_partial_or_miss() {
        let mut win = ContextCopyWindow::default();
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);
        assert_eq!(win.current_window(5), 5);

        // Partial accept on base window stays at 7.
        win.observe(7, 5);
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);

        // Short sub-window hit (< 7 proposed) does not prematurely widen.
        win.observe(4, 4);
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);

        // Full base-window hit (7/7) widens immediately to 15!
        win.observe(7, 7);
        assert!(win.is_wide());
        assert_eq!(win.current_window(15), 15);
        assert_eq!(win.current_window(12), 12);

        // Consecutive full wide-window hit (15/15) stays widened at 15!
        win.observe(15, 15);
        assert!(win.is_wide());
        assert_eq!(win.current_window(15), 15);

        // Partial accept (14/15) resets back to 7!
        win.observe(15, 14);
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);

        // Re-widen, then suffix miss (0 drafts, pure T=1 solo) resets back to 7!
        win.observe(7, 7);
        assert!(win.is_wide());
        win.observe_miss();
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);

        // Explicit reset restores base window.
        win.observe(7, 7);
        assert!(win.is_wide());
        win.reset();
        assert!(!win.is_wide());
        assert_eq!(win.current_window(15), 7);
    }

    #[test]
    fn global_sam_disabled_by_default_isolates_requests() {
        let cfg = GlobalSamConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.capacity, DEFAULT_GLOBAL_SAM_CAPACITY);

        let cache = GlobalSamCache::new(cfg);
        assert!(!cache.is_enabled());
        cache.ingest_request(&[10, 20, 30, 40, 50, 60, 70, 80]);
        assert!(cache.is_empty());
        assert_eq!(cache.propose_suffix(&[10, 20, 30, 40], 7), None);
        let st = cache.stats();
        assert_eq!(st.requests_ingested, 0);
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 0);

        assert!(parse_global_sam_env_str(Some("1")));
        assert!(parse_global_sam_env_str(Some("true")));
        assert!(parse_global_sam_env_str(Some("YES")));
        assert!(!parse_global_sam_env_str(Some("0")));
        assert!(!parse_global_sam_env_str(Some("false")));
        assert!(!parse_global_sam_env_str(None));
    }

    #[test]
    fn global_sam_separator_prevents_cross_request_bridge_and_continuation_leak() {
        let cache = GlobalSamCache::with_capacity(DEFAULT_GLOBAL_SAM_CAPACITY);

        // Request 1 ends with [10, 20, 30, 40, 50, 60]
        let req1 = vec![1, 2, 10, 20, 30, 40, 50, 60];
        // Request 2 starts with [70, 80, 90, 91, 92, 93]
        let req2 = vec![70, 80, 90, 91, 92, 93, 94, 95];
        cache.ingest_request(&req1);
        cache.ingest_request(&req2);

        // 1. Bridging query spanning tail of req1 + head of req2 MUST NOT match!
        assert_eq!(
            cache.propose_suffix(&[50, 60, 70, 80], 7),
            None,
            "unique sentinel separator must block cross-request bridge matches"
        );

        // 2. Query matching [10, 20, 30, 40] in req1 MUST truncate strictly before req1's
        //    sentinel and NEVER emit the sentinel or any token from req2!
        let prop = cache
            .propose_suffix(&[10, 20, 30, 40], 7)
            .expect("expected in-request continuation from req1");
        assert_eq!(prop, vec![50, 60]);
        assert!(prop.iter().all(|&t| !is_global_sam_sentinel(t)));

        // 3. Query matching the exact end of req1 [30, 40, 50, 60] has 0 continuation before
        //    sentinel -> must return None (NOT leak 70 from req2!).
        assert_eq!(cache.propose_suffix(&[30, 40, 50, 60], 7), None);

        // 4. Crafted query containing a sentinel value must never traverse separator edges.
        assert_eq!(
            cache.propose_suffix(&[50, 60, GLOBAL_SAM_SENTINEL_BASE, 70, 80], 4),
            None
        );
    }

    #[test]
    fn global_sam_bounded_capacity_evicts_oldest_and_resets_cleanly() {
        // Capacity = 32 tokens (each 10-token request + 1 separator = 11 slots; max 2 requests fit).
        let cache = GlobalSamCache::with_capacity(32);

        let req1: Vec<u32> = (100..110).collect(); // 100..109 (+1 sep = 11)
        let req2: Vec<u32> = (200..210).collect(); // 200..209 (+1 sep = 22)
        let req3: Vec<u32> = (300..310).collect(); // 300..309 -> evicts req1, keeps req2 + req3 (22 <= 32)

        cache.ingest_request(&req1);
        cache.ingest_request(&req2);
        assert_eq!(cache.len(), 22);
        assert_eq!(
            cache.propose_suffix(&[100, 101, 102, 103], 4),
            Some(vec![104, 105, 106, 107])
        );

        cache.ingest_request(&req3);
        assert!(cache.len() <= 32);
        assert_eq!(cache.len(), 22);
        let st = cache.stats();
        assert_eq!(st.evictions, 1);
        assert_eq!(st.requests_ingested, 3);

        // req1 was evicted!
        assert_eq!(cache.propose_suffix(&[100, 101, 102, 103], 4), None);
        // req2 and req3 remain intact and isolated!
        assert_eq!(
            cache.propose_suffix(&[200, 201, 202, 203], 4),
            Some(vec![204, 205, 206, 207])
        );
        assert_eq!(
            cache.propose_suffix(&[300, 301, 302, 303], 4),
            Some(vec![304, 305, 306, 307])
        );

        // Single oversized request > capacity truncates safely to trailing capacity-1 tokens.
        let huge: Vec<u32> = (1000..1100).collect();
        cache.ingest_request(&huge);
        assert_eq!(cache.len(), 32);
        assert_eq!(
            cache.propose_suffix(&[1070, 1071, 1072, 1073], 4),
            Some(vec![1074, 1075, 1076, 1077])
        );

        // Explicit reset clears everything cleanly.
        cache.reset();
        assert!(cache.is_empty());
        assert_eq!(cache.propose_suffix(&[1070, 1071, 1072, 1073], 4), None);
        assert_eq!(cache.stats().resets, 1);
    }

    #[test]
    fn bulk_copy_tracker_escalation_sizing_reset_and_gating() {
        // Off by default (unless PEWTER_BULK_COPY=1 is set externally).
        let default_tracker = BulkCopyTracker::default();
        assert!(!default_tracker.enabled);
        assert_eq!(default_tracker.min_pos, BULK_COPY_DEFAULT_MIN_POS);
        assert_eq!(default_tracker.consecutive_full_copy_blocks, 0);

        // Env parser: opt-in only on 1/true/yes/on.
        assert!(parse_bulk_copy_env_str(Some("1")));
        assert!(parse_bulk_copy_env_str(Some("true")));
        assert!(parse_bulk_copy_env_str(Some("TRUE")));
        assert!(parse_bulk_copy_env_str(Some("yes")));
        assert!(parse_bulk_copy_env_str(Some("on")));
        assert!(!parse_bulk_copy_env_str(Some("0")));
        assert!(!parse_bulk_copy_env_str(Some("false")));
        assert!(!parse_bulk_copy_env_str(Some("")));
        assert!(!parse_bulk_copy_env_str(None));

        // Disabled tracker never escalates even after 3+ full blocks at pos >= 2051.
        let mut disabled = BulkCopyTracker::new(false);
        for _ in 0..5 {
            disabled.record_copy_block(7, 7);
        }
        assert_eq!(disabled.consecutive_full_copy_blocks, 5);
        assert!(!disabled.should_escalate(4096, 256));

        // Enabled tracker requires 3 consecutive full copy blocks (proposed >= 7, accepted == proposed).
        let mut tracker = BulkCopyTracker::new(true);
        assert!(!tracker.should_escalate(2051, 256));

        // Short block (< 7) resets instead of incrementing.
        tracker.record_copy_block(6, 6);
        assert_eq!(tracker.consecutive_full_copy_blocks, 0);

        tracker.record_copy_block(7, 7);
        assert_eq!(tracker.consecutive_full_copy_blocks, 1);
        assert!(!tracker.should_escalate(2051, 256));

        tracker.record_copy_block(7, 7);
        assert_eq!(tracker.consecutive_full_copy_blocks, 2);
        assert!(!tracker.should_escalate(2051, 256));

        // 3rd consecutive full block unlocks escalation!
        tracker.record_copy_block(7, 7);
        assert_eq!(tracker.consecutive_full_copy_blocks, 3);
        assert!(tracker.should_escalate(2051, 256));
        assert!(tracker.should_escalate(2051, 16));

        // min_pos gating (default 2051) and max_remaining >= 16 gating.
        assert!(!tracker.should_escalate(2050, 256));
        assert!(!tracker.should_escalate(0, 256));
        assert!(!tracker.should_escalate(2051, 15));
        assert!(!tracker.should_escalate(4096, 0));

        // Custom min_pos respected.
        let mut custom = BulkCopyTracker::with_min_pos(true, 512);
        for _ in 0..3 {
            custom.record_copy_block(15, 15);
        }
        assert!(!custom.should_escalate(511, 128));
        assert!(custom.should_escalate(512, 128));

        // Bulk length sizing: 128 if min(avail, rem) >= 128, else 64 if >= 64, else 0.
        assert_eq!(tracker.choose_bulk_len(200, 256), 128);
        assert_eq!(tracker.choose_bulk_len(128, 128), 128);
        assert_eq!(tracker.choose_bulk_len(128, 127), 64);
        assert_eq!(tracker.choose_bulk_len(127, 256), 64);
        assert_eq!(tracker.choose_bulk_len(64, 64), 64);
        assert_eq!(tracker.choose_bulk_len(63, 256), 0);
        assert_eq!(tracker.choose_bulk_len(128, 63), 0);
        assert_eq!(tracker.choose_bulk_len(0, 256), 0);

        // Partial mismatch resets consecutive count immediately.
        tracker.record_copy_block(7, 6);
        assert_eq!(tracker.consecutive_full_copy_blocks, 0);
        assert!(!tracker.should_escalate(4096, 256));

        // Re-escalate and verify record_non_copy_block resets cleanly.
        for _ in 0..3 {
            tracker.record_copy_block(7, 7);
        }
        assert!(tracker.should_escalate(4096, 256));
        tracker.record_non_copy_block();
        assert_eq!(tracker.consecutive_full_copy_blocks, 0);
        assert!(!tracker.should_escalate(4096, 256));
    }

    #[test]
    fn propose_prompt_lookup_long_extracts_128_token_span() {
        let mut fed: Vec<u32> = (10_000..10_100).collect();
        let anchor_prefix: Vec<u32> = vec![42, 43, 44, 45];
        let cur_tok = 46u32;
        let cont: Vec<u32> = (1_000..1_140).collect(); // 140 continuation tokens
        fed.extend_from_slice(&anchor_prefix);
        fed.push(cur_tok);
        fed.extend_from_slice(&cont);
        fed.extend(20_000..20_050);
        fed.extend_from_slice(&anchor_prefix);

        let got = propose_prompt_lookup_long(&fed, cur_tok, 128, PromptLookupConfig::default())
            .expect("expected 128-token long continuation");
        assert_eq!(got.len(), 128);
        assert_eq!(got, cont[..128]);
    }

    #[test]
    fn global_sam_multi_turn_recall_and_thread_safety() {
        use std::sync::Arc;
        use std::thread;

        let cache = Arc::new(GlobalSamCache::with_capacity(DEFAULT_GLOBAL_SAM_CAPACITY));

        // Turn 1: ingests a 24-token code/schema block.
        let turn1: Vec<u32> = (500..524).collect();
        cache.ingest_request(&turn1);

        // Turn 2: unrelated prompt hits the shared schema prefix from turn 1 and recalls 15 tokens!
        let recall = cache
            .propose_suffix(&[9999, 500, 501, 502, 503, 504], 15)
            .expect("expected multi-turn recall from turn 1");
        assert_eq!(recall, (505..520).collect::<Vec<u32>>());

        // Turn 2 adds a newer continuation for the same prefix; most-recent occurrence wins!
        let mut turn2 = vec![500, 501, 502, 503, 504];
        turn2.extend(700..715);
        cache.ingest_request(&turn2);
        let recall2 = cache
            .propose_suffix(&[500, 501, 502, 503, 504], 15)
            .expect("expected updated multi-turn recall from turn 2");
        assert_eq!(recall2, (700..715).collect::<Vec<u32>>());

        // Concurrent readers & writers remain race-free and consistent.
        let mut handles = Vec::new();
        for t in 0..4u32 {
            let c = Arc::clone(&cache);
            handles.push(thread::spawn(move || {
                let base = 10_000 + t * 100;
                let req: Vec<u32> = (base..base + 20).collect();
                c.ingest_request(&req);
                let got = c.propose_suffix(&[base, base + 1, base + 2, base + 3], 7);
                assert_eq!(
                    got,
                    Some(vec![
                        base + 4,
                        base + 5,
                        base + 6,
                        base + 7,
                        base + 8,
                        base + 9,
                        base + 10
                    ])
                );
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert!(cache.stats().hits >= 6);
    }

    #[test]
    fn lazy_copy_env_and_json_unescaping_and_line_number_stripping() {
        // 1. Env toggle defaults ON; 0/false/no/off disables.
        assert!(parse_lazy_copy_index_env_str(None));
        assert!(parse_lazy_copy_index_env_str(Some("1")));
        assert!(parse_lazy_copy_index_env_str(Some("true")));
        assert!(!parse_lazy_copy_index_env_str(Some("0")));
        assert!(!parse_lazy_copy_index_env_str(Some("false")));
        assert!(!parse_lazy_copy_index_env_str(Some("NO")));
        assert!(!parse_lazy_copy_index_env_str(Some("off")));

        // 2. JSON-escaped code snippet extraction (`\"`, `\n`, `\t`, `\\`, `\uXXXX`).
        let json_tool_result = r#"{"tool":"read","content":"fn greet(name: &str) {\n\tprintln!(\"hi \\\"{}\\\"\\n\", name);\n}"}"#;
        let frags = unescape_json_string_fragments(json_tool_result);
        assert_eq!(frags.len(), 1);
        assert_eq!(
            frags[0],
            "fn greet(name: &str) {\n\tprintln!(\"hi \\\"{}\\\"\\n\", name);\n}"
        );

        // Plain prose without escapes produces zero extra fragments.
        assert!(unescape_json_string_fragments("hello plain world without escapes").is_empty());

        // 3. Editor line-number stripping preserves code indentation across `|`, `: `, `\t`, `→`.
        let pipe_dump = "  41 | fn add(a: i32, b: i32) -> i32 {\n  42 |     a + b\n  43 | }\n";
        assert_eq!(
            strip_line_number_prefixes(pipe_dump).as_deref(),
            Some("fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n")
        );

        let colon_dump = "10: pub struct Foo {\n11:     pub x: usize,\n12: }\n";
        assert_eq!(
            strip_line_number_prefixes(colon_dump).as_deref(),
            Some("pub struct Foo {\n    pub x: usize,\n}\n")
        );

        let tab_dump = "    1\tlet a = 1;\n    2\t    let b = a + 2;\n";
        assert_eq!(
            strip_line_number_prefixes(tab_dump).as_deref(),
            Some("let a = 1;\n    let b = a + 2;\n")
        );

        let arrow_dump = "     1→fn main() {\n     2→    println!(\"ok\");\n     3→}\n";
        assert_eq!(
            strip_line_number_prefixes(arrow_dump).as_deref(),
            Some("fn main() {\n    println!(\"ok\");\n}\n")
        );

        // Plain code without line numbers returns None.
        assert_eq!(strip_line_number_prefixes("fn main() {\n    let x = 1;\n}"), None);

        // Combined: JSON-escaped line-numbered dump yields BOTH unescaped AND stripped clean code!
        let nested_json = r#"{"output":"  1 | fn sum(xs: &[i32]) -> i32 {\n  2 |     xs.iter().sum()\n  3 | }"}"#;
        let variants = extract_normalized_copy_variants(nested_json);
        assert!(variants.iter().any(|v| v == "fn sum(xs: &[i32]) -> i32 {\n    xs.iter().sum()\n}"));
    }

    #[test]
    fn lazy_copy_index_processes_8k_blocks_lazily_and_matches_unescaped_and_stripped_code() {
        // Simple deterministic byte-level tokenizer for testing end-to-end token matching.
        let tok_bytes = |s: &str| -> Vec<u32> { s.bytes().map(|b| b as u32).collect() };

        // Disabled index queues nothing and proposes nothing.
        let mut disabled = LazyContextCopyIndex::with_enabled(false);
        disabled.push_prompt_text(r#"{"code":"fn alpha() {\n    return 42;\n}"}"#);
        assert_eq!(disabled.pending_blocks(), 0);
        assert_eq!(disabled.propose_lazy(&tok_bytes("fn alpha() {"), 8, 4, 4, tok_bytes), None);

        // Enabled index splits a multi-block prompt lazily (> 8K) and only indexes blocks on demand!
        let mut idx = LazyContextCopyIndex::with_block_bytes(true, 128);
        let old_block = "  1 | fn old_helper(x: i32) -> i32 {\n  2 |     x * 2\n  3 | }\n";
        let filler = "plain filler line without numbers or escapes\n".repeat(4);
        let recent_json = r#"{"file":"main.rs","body":"fn fast_path(v: usize) -> usize {\n    v.saturating_add(1)\n}"}"#;
        let full_prompt = format!("{old_block}{filler}{recent_json}");

        idx.push_prompt_text(&full_prompt);
        let total_blocks = idx.pending_blocks();
        assert!(total_blocks >= 2, "expected multiple bounded blocks, got {total_blocks}");
        assert_eq!(idx.blocks_indexed(), 0, "push_prompt_text must remain lazy (0 indexed upfront)");

        // Querying code from the MOST RECENT JSON block hits after indexing only the newest block!
        let query_recent = tok_bytes("fn fast_path(v: usize) -> usize {\n    ");
        let cont = idx
            .propose_lazy(&query_recent, 16, 8, 8, tok_bytes)
            .expect("expected unescaped JSON match");
        let cont_str: String = cont.iter().map(|&b| b as u8 as char).collect();
        assert_eq!(cont_str, "v.saturating_add");
        assert_eq!(
            idx.blocks_indexed(),
            1,
            "lazy index should stop immediately on first matching block"
        );
        assert!(idx.pending_blocks() >= 1, "older blocks must remain unindexed until needed");

        // Querying code from the OLDER line-numbered block lazily indexes remaining blocks and hits!
        let query_old = tok_bytes("fn old_helper(x: i32) -> i32 {\n");
        let cont_old = idx
            .propose_lazy(&query_old, 12, 8, 8, tok_bytes)
            .expect("expected line-number-stripped match from older block");
        let cont_old_str: String = cont_old.iter().map(|&b| b as u8 as char).collect();
        assert_eq!(cont_old_str, "    x * 2\n}\n");
        assert_eq!(idx.blocks_indexed(), total_blocks);
    }

    #[test]
    fn sam_follow_chains_consecutive_suffix_continuations_and_handles_divergence() {
        let mut sam = SuffixAutomatonDrafter::new();
        // History has anchor [10, 20, 30, 40] followed by 12 continuation tokens [50..=160 step 10],
        // separated by unrelated tokens [999, 888], ending with [10, 20, 30, 40].
        let ctx = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 999, 888, 10,
            20, 30, 40,
        ];
        sam.feed_slice(&ctx);

        // Initial proposal returns first 4 continuation tokens and positions cursor.
        let d1 = sam.propose(4).expect("expected initial SAM proposal");
        assert_eq!(d1, vec![50, 60, 70, 80]);

        // Chained follow #1 extends immediately after d1!
        let d2 = sam.follow(&d1).expect("expected first chained follow");
        assert_eq!(d2, vec![90, 100, 110, 120]);

        // Chained follow #2 extends immediately after d2!
        let d3 = sam.follow(&d2).expect("expected second chained follow");
        assert_eq!(d3, vec![130, 140, 150, 160]);

        // Chained follow #3 clamps strictly before active suffix [10, 20, 30, 40] -> [999, 888].
        let d4 = sam.follow(&d3).expect("expected clamped tail before active suffix");
        assert_eq!(d4, vec![999, 888]);

        // Past suffix_bound with only 2-token tail [999, 888] (< min_match=4) -> stops cleanly with None.
        assert_eq!(sam.follow(&d4), None);

        // Fallback path when calling follow directly without a prior propose cursor:
        let mut sam_fresh = SuffixAutomatonDrafter::new();
        sam_fresh.feed_slice(&ctx);
        let d_direct = sam_fresh
            .follow_with_limit(&[50, 60, 70, 80], 4)
            .expect("follow without prior cursor must recover via SAM walk");
        assert_eq!(d_direct, vec![90, 100, 110, 120]);
        // Subsequent follow now rides the O(k) cursor fast path!
        assert_eq!(sam_fresh.follow(&d_direct), Some(vec![130, 140, 150, 160]));

        // Divergent draft tokens that never occurred after anchor return None cleanly.
        assert_eq!(sam_fresh.follow(&[7777, 8888, 9999]), None);
    }
}
