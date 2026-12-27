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

use std::collections::HashMap;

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
    /// suffix-link chain for the longest non-overlapping, non-cyclic continuation `(cont_start, take)`.
    fn find_best_continuation(
        &self,
        start_state: usize,
        start_len: usize,
        total_len: usize,
        cur_end_exclusive: usize,
        max_draft: usize,
    ) -> Option<(usize, usize)> {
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
                    return Some((cont_start, take));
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
            return None;
        }
        let su = link as usize;
        let total_len = self.tokens.len();
        let cur_end = total_len.saturating_sub(1);
        let (cont_start, take) =
            self.find_best_continuation(su, self.states[su].len, total_len, cur_end, max_draft)?;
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
            return 0;
        }
        let su = link as usize;
        let total_len = self.tokens.len();
        let cur_end = total_len.saturating_sub(1);
        let Some((cont_start, take)) =
            self.find_best_continuation(su, self.states[su].len, total_len, cur_end, out.len())
        else {
            return 0;
        };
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
            return None;
        }
        let pu = p as usize;
        let q = self.states[pu].next.get(cur_tok)?;
        let matched_len = self.states[pu].len + 1;
        let total_len = self.tokens.len() + 1;
        let cur_end_exclusive = self.tokens.len();
        let (cont_start, take) =
            self.find_best_continuation(q, matched_len, total_len, cur_end_exclusive, max_draft)?;
        Some(self.tokens[cont_start..cont_start + take].to_vec())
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
}
