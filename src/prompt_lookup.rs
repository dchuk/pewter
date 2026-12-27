//! Ultra-fast (`< 0.01 ms`) CPU prompt-lookup / suffix-match speculative drafter.
//!
//! Searches backwards over `fed_tokens` for the longest non-overlapping suffix matching
//! `fed_tokens[len - (n - 1)..len] ++ [cur_tok]` (`n = 5`, then `n = 4` by default) and
//! proposes up to `k_draft` (`<= 7`) verbatim continuation tokens directly from CPU L1/L2
//! cache, skipping DFlash2 GPU drafting completely on hit while remaining 100% lossless
//! under greedy target verification.

/// Maximum speculative draft length supported per lookup (matches `DFLASH_NUM_PROPOSALS`).
pub const MAX_PROMPT_LOOKUP_DRAFT: usize = 7;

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
}
