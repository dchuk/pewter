//! Temperature / top-p sampling and mathematically lossless Leviathan-Chen speculative
//! rejection sampling with residual correction `(p - q)_+` for DFlash2.
//!
//! When `temperature <= 0.0`, callers use the zero-overhead GPU argmax / greedy verify path.
//! When `temperature > 0.0`, both standalone decoding and DFlash2 speculative decoding draw
//! from the exact same `(temperature, top_p)` target distribution over `0..valid_vocab`.

use crate::dflash::DFLASH_NUM_PROPOSALS;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DFLASH_TOPK: usize = 16;

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_greedy(&self) -> bool {
        !self.temperature.is_finite() || self.temperature <= 1e-5
    }
}

/// Lightweight SplitMix64 PRNG (zero extra crate dependencies).
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn from_entropy() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self::new(nanos ^ 0xA076_1D64_78BD_642F)
    }

    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

/// Compute exact `(temperature, top_p)` probability distribution over `logits[0..valid_vocab]`.
///
/// Optimized for 248K-vocab models: only tokens with probability > `1e-7` are sorted when
/// applying `top_p` nucleus filtering (typically < 300 tokens), keeping full-vocab sampling
/// under ~0.35 ms on Apple Silicon CPU.
pub fn compute_probs_top_p(logits: &[f32], params: SamplingParams) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    let inv_t = 1.0f32 / params.temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &x in logits {
        if x > max_l {
            max_l = x;
        }
    }

    let mut probs = vec![0.0f32; n];
    let mut sum = 0.0f64;
    for (p, &x) in probs.iter_mut().zip(logits.iter()) {
        let scaled = (x - max_l) * inv_t;
        // exp(-18.0) ≈ 1.5e-8 is below FP32 significance relative to exp(0) = 1.0;
        // skipping tail `exp()` avoids ~99.5% of transcendental calls on 248K vocab.
        if scaled > -18.0 {
            let v = scaled.exp();
            *p = v;
            sum += v as f64;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        probs[0] = 1.0;
        return probs;
    }
    let inv_sum = (1.0 / sum) as f32;
    for p in &mut probs {
        *p *= inv_sum;
    }

    let top_p = params.top_p.clamp(0.0, 1.0);
    if top_p < 0.9999 {
        // Collect significant support (captures > 99.99% of mass in O(V), sorts only tiny active set).
        let mut active: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| if p > 1e-7 { Some((i, p)) } else { None })
            .collect();
        if active.is_empty() {
            // Fallback to argmax token
            let best = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            probs.fill(0.0);
            probs[best] = 1.0;
            return probs;
        }
        active.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut cum = 0.0f32;
        let mut keep_n = 0usize;
        for &(_, p) in &active {
            cum += p;
            keep_n += 1;
            if cum >= top_p {
                break;
            }
        }
        probs.fill(0.0);
        let norm = 1.0 / cum.max(1e-12);
        for &(idx, p) in &active[..keep_n] {
            probs[idx] = p * norm;
        }
    }

    probs
}

/// Sample one token index from a normalized probability slice.
pub fn sample_categorical(probs: &[f32], rng: &mut Rng64) -> usize {
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cum += p;
            if u < cum {
                return i;
            }
        }
    }
    last_nz
}

/// Sample one token ID directly from FP32 target logits using `(temperature, top_p)`.
pub fn sample_from_logits(logits: &[f32], params: SamplingParams, rng: &mut Rng64) -> u32 {
    if params.is_greedy() {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    let probs = compute_probs_top_p(logits, params);
    sample_categorical(&probs, rng) as u32
}

/// Draft `k` speculative tokens (`<= 7`) by sampling each slot from DFlash2's top-16 candidate
/// distribution `q_j` at `(temperature, top_p)`.
///
/// Returns `(draft_tokens, draft_probs)` where `draft_probs[j][c]` is `q_j(cand_ids[j][c])`.
pub fn sample_dflash_drafts(
    cand_ids: &[[u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    cand_logits: &[[f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    k: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> ([u32; DFLASH_NUM_PROPOSALS], [[f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS]) {
    let mut drafts = [0u32; DFLASH_NUM_PROPOSALS];
    let mut q_probs = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
    let k = k.min(DFLASH_NUM_PROPOSALS);

    for j in 0..k {
        let q = compute_probs_top_p(&cand_logits[j], params);
        q_probs[j].copy_from_slice(&q[..DFLASH_TOPK]);
        let choice = sample_categorical(&q_probs[j], rng);
        drafts[j] = cand_ids[j][choice];
    }
    (drafts, q_probs)
}

/// Mathematically lossless Leviathan-Chen rejection sampling with residual correction `(p - q)_+`.
///
/// - `drafts[0..k]` were drawn from `q_j` supported on `cand_ids[j][0..16]` with probabilities `q_probs[j]`.
/// - `target_logits_all` holds `[k + 1, vocab_stride]` FP32 target logits (valid rows `0..valid_vocab`).
/// - Returns `(n_accepted, next_token)` where `keep = n_accepted + 1` tokens are committed:
///   `drafts[0..n_accepted]` followed by either the residual-corrected token (on rejection) or
///   a bonus token sampled from `p_k` (if all `k` drafts were accepted).
#[allow(clippy::too_many_arguments)]
pub fn verify_speculative_exact(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    q_probs: &[[f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    let k = drafts.len().min(DFLASH_NUM_PROPOSALS);
    let mut n_accepted = 0usize;

    for j in 0..k {
        let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
        let mut p = compute_probs_top_p(row, params);

        let x = drafts[j] as usize;
        let p_x = p.get(x).copied().unwrap_or(0.0);
        // Find q_j(x) in the 16-candidate draft support.
        let mut q_x = 0.0f32;
        for c in 0..DFLASH_TOPK {
            if cand_ids[j][c] as usize == x {
                q_x += q_probs[j][c];
            }
        }

        let accept_prob = if q_x <= 0.0 {
            if p_x > 0.0 { 1.0 } else { 0.0 }
        } else {
            (p_x / q_x).min(1.0)
        };

        if rng.next_f32() <= accept_prob {
            n_accepted += 1;
            continue;
        }

        // Rejected at position j -> sample exact residual distribution norm(max(0, p_j - q_j)).
        for c in 0..DFLASH_TOPK {
            let cid = cand_ids[j][c] as usize;
            if cid < valid_vocab {
                p[cid] = (p[cid] - q_probs[j][c]).max(0.0);
            }
        }
        let res_sum: f64 = p.iter().map(|&v| v as f64).sum();
        let corrected = if res_sum > 1e-12 {
            let inv = (1.0 / res_sum) as f32;
            for v in &mut p {
                *v *= inv;
            }
            sample_categorical(&p, rng) as u32
        } else {
            // Degenerate numerical fallback: resample directly from target p_j.
            sample_from_logits(row, params, rng)
        };
        return (n_accepted, corrected);
    }

    // All k drafts accepted -> sample bonus token from target distribution p_k.
    let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
    let bonus = sample_from_logits(bonus_row, params, rng);
    (n_accepted, bonus)
}

/// Default per-token confidence truncation threshold in Resident (all-experts-in-RAM) mode
/// when no explicit `--dflash-p-min` override is supplied.
///
/// Conservative (`0.25`): preserves full `k = 7` blocks on confident code/JSON/prose while
/// pruning high-entropy draft slots whose shortlist softmax probability is `< 25%`, saving
/// unnecessary MoE expert DRAM reads on doomed speculative tokens.
pub const DFLASH_RESIDENT_DEFAULT_P_MIN: f32 = 0.25;

/// Minimum confidence threshold applied in `BoundedSlru` mode once SLRU miss rate exceeds `0.20`.
pub const DFLASH_SLRU_P_MIN_LOW: f32 = 0.35;

/// Maximum confidence threshold applied in `BoundedSlru` mode at high SLRU miss rates (`>= 0.80`).
pub const DFLASH_SLRU_P_MIN_HIGH: f32 = 0.65;

/// Compute per-position drafter softmax confidence for `drafts[s]` over DFlash2's top-16
/// shortlist logits (`cand_ids[s]`, `cand_logits[s]`).
///
/// Because DFlash2's bilinear lattice walk (`dflash_lattice_greedy`) can select a non-top-1
/// candidate from `cand_ids[s][0..16]`, this looks up the exact probability of `drafts[s]`
/// in `cand_ids[s]` rather than blindly assuming index `0`. If `drafts[s]` is not present in
/// `cand_ids[s]` (or logits are non-finite), confidence defaults conservatively to `0.0`.
/// Positions `>= drafts.len().min(cand_ids.len()).min(cand_logits.len()).min(7)` are `0.0`.
pub fn dflash_draft_confidences(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_TOPK]],
    cand_logits: &[[f32; DFLASH_TOPK]],
) -> [f32; DFLASH_NUM_PROPOSALS] {
    let mut conf = [0.0f32; DFLASH_NUM_PROPOSALS];
    let n = drafts
        .len()
        .min(cand_ids.len())
        .min(cand_logits.len())
        .min(DFLASH_NUM_PROPOSALS);

    for s in 0..n {
        let logits = &cand_logits[s];
        let ids = &cand_ids[s];
        let mut max_l = f32::NEG_INFINITY;
        for &x in logits {
            if x.is_finite() && x > max_l {
                max_l = x;
            }
        }
        if !max_l.is_finite() {
            continue;
        }

        let target = drafts[s];
        let mut sum = 0.0f64;
        let mut matched = 0.0f64;
        let mut found = false;
        for c in 0..DFLASH_TOPK {
            let x = logits[c];
            if !x.is_finite() {
                continue;
            }
            let e = ((x - max_l) as f64).exp();
            sum += e;
            if ids[c] == target {
                matched += e;
                found = true;
            }
        }

        if found && sum > 0.0 && sum.is_finite() {
            conf[s] = (matched / sum).clamp(0.0, 1.0) as f32;
        }
    }

    conf
}

/// Truncate a DFlash2 draft block at the first proposal position whose drafter softmax confidence
/// falls below `p_min`, clamped to `[min_k.min(max_k), max_k]`.
///
/// Because speculative verification is prefix-serial (a mismatch at slot `s` discards all slots
/// `> s`), stopping at the first uncertain slot eliminates wasted MoE expert DRAM/NVMe reads
/// without sacrificing accepted tokens on confident spans (code, JSON, identifiers).
///
/// - When `p_min <= 0.0` (or non-finite), immediately returns `max_k` with zero overhead.
/// - Otherwise returns the largest `k` in `min_k.min(max_k)..=max_k` such that every position
///   `s < k` has `dflash_draft_confidences(...)[s] >= p_min`, bounded by available slice length.
pub fn truncate_draft_by_confidence(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_TOPK]],
    cand_logits: &[[f32; DFLASH_TOPK]],
    max_k: usize,
    min_k: usize,
    p_min: f32,
) -> usize {
    if !p_min.is_finite() || p_min <= 0.0 {
        return max_k;
    }
    let eff_max = max_k
        .min(drafts.len())
        .min(cand_ids.len())
        .min(cand_logits.len())
        .min(DFLASH_NUM_PROPOSALS);
    let eff_min = min_k.min(eff_max);
    if eff_max <= eff_min {
        return eff_min;
    }

    let conf = dflash_draft_confidences(
        &drafts[..eff_max],
        &cand_ids[..eff_max],
        &cand_logits[..eff_max],
    );
    let mut k = 0usize;
    while k < eff_max && conf[k] >= p_min {
        k += 1;
    }
    k.max(eff_min)
}

/// Resolve the effective DFlash2 per-token confidence truncation threshold `p_min`.
///
/// - If `base_p_min > 0.0` (and finite), respects the caller / `--dflash-p-min` override
///   (clamped to `<= 1.0`).
/// - Otherwise (`base_p_min <= 0.0` = automatic mode):
///   - In `BoundedSlru` (SSD-paged MoE expert cache) mode:
///     - When `miss_rate > 0.20`, smoothly ramps linearly over `miss_rate ∈ (0.20, 0.80]` from
///       `0.35` up to `0.65` (hitting SandRunes' empirical `0.55` sweet spot around
///       `miss_rate = 0.60`), pruning uncertain drafts more aggressively as NVMe miss cost rises.
///     - When `miss_rate <= 0.20` (cache mostly hot), smoothly bridges from `0.25` (at `0.0`)
///       to `0.35` (at `0.20`) with no step discontinuity.
///   - In Resident mode (`!is_bounded_slru`): returns the conservative default
///     [`DFLASH_RESIDENT_DEFAULT_P_MIN`] (`0.25`).
pub fn adaptive_slru_p_min(base_p_min: f32, is_bounded_slru: bool, miss_rate: f64) -> f32 {
    if base_p_min.is_finite() && base_p_min > 0.0 {
        return base_p_min.min(1.0);
    }
    if !is_bounded_slru {
        return DFLASH_RESIDENT_DEFAULT_P_MIN;
    }
    let m = if miss_rate.is_finite() {
        miss_rate.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if m > 0.20 {
        let t = ((m - 0.20) / 0.60).clamp(0.0, 1.0) as f32;
        DFLASH_SLRU_P_MIN_LOW + (DFLASH_SLRU_P_MIN_HIGH - DFLASH_SLRU_P_MIN_LOW) * t
    } else {
        let t = (m / 0.20).clamp(0.0, 1.0) as f32;
        DFLASH_RESIDENT_DEFAULT_P_MIN
            + (DFLASH_SLRU_P_MIN_LOW - DFLASH_RESIDENT_DEFAULT_P_MIN) * t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leviathan_chen_rejection_sampling_matches_exact_target_distribution() {
        // 32-token synthetic vocab: biased draft over 16 candidates vs target distribution at temp=0.7, top_p=0.9
        let valid_vocab = 32usize;
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
        };
        let mut target_logits = vec![-2.0f32; valid_vocab];
        target_logits[2] = 2.4;
        target_logits[5] = 1.9;
        target_logits[11] = 1.5;
        target_logits[19] = 1.2; // intentionally OUTSIDE the 16-candidate draft support!
        target_logits[25] = 0.8;

        let expected_p = compute_probs_top_p(&target_logits, params);

        // Draft proposes from tokens 0..16 with skewed logits (over-weights token 5, misses token 19)
        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[-2.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for c in 0..DFLASH_TOPK {
            cand_ids[0][c] = c as u32;
        }
        cand_logits[0][2] = 1.2;
        cand_logits[0][5] = 3.1; // strongly over-proposed by draft -> triggers rejections!
        cand_logits[0][11] = 1.4;

        // Pack 2 rows of target logits (pos 0 + bonus pos 1)
        let mut logits_all = Vec::with_capacity(2 * valid_vocab);
        logits_all.extend_from_slice(&target_logits);
        logits_all.extend_from_slice(&target_logits);

        let mut rng = Rng64::new(1234567);
        let mut counts = vec![0usize; valid_vocab];
        let trials = 30_000usize;
        for _ in 0..trials {
            let (drafts, q_probs) = sample_dflash_drafts(&cand_ids, &cand_logits, 1, params, &mut rng);
            let (n_acc, next_tok) = verify_speculative_exact(
                &drafts[..1],
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng,
            );
            let first_emitted = if n_acc == 1 { drafts[0] } else { next_tok };
            counts[first_emitted as usize] += 1;
        }

        let l1_err: f32 = expected_p
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(
            l1_err < 0.02,
            "Exact rejection sampling L1 error too large: {l1_err:.4}"
        );
        // Token 19 (outside draft support) must still be sampled via residual correction!
        assert!(counts[19] > 1000, "Residual token 19 under-sampled: {}", counts[19]);
    }

    #[test]
    fn identical_draft_and_target_gives_100_percent_acceptance() {
        let valid_vocab = 16usize;
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
        };
        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..3 {
            for c in 0..DFLASH_TOPK {
                cand_ids[s][c] = c as u32;
                cand_logits[s][c] = (c as f32) * 0.25;
            }
        }
        let mut logits_all = Vec::with_capacity(4 * valid_vocab);
        for _ in 0..4 {
            logits_all.extend_from_slice(&cand_logits[0]);
        }

        let mut rng = Rng64::new(42);
        for _ in 0..200 {
            let (drafts, q_probs) = sample_dflash_drafts(&cand_ids, &cand_logits, 3, params, &mut rng);
            let (n_acc, _) = verify_speculative_exact(
                &drafts[..3],
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng,
            );
            assert_eq!(n_acc, 3);
        }
    }

    fn make_shortlist_ids() -> [[u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS] {
        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            for c in 0..DFLASH_TOPK {
                cand_ids[s][c] = (s as u32) * 100 + (c as u32) + 1;
            }
        }
        cand_ids
    }

    #[test]
    fn truncate_p_min_non_positive_passthrough() {
        let cand_ids = make_shortlist_ids();
        // Completely uniform logits -> softmax prob = 1/16 = 0.0625 everywhere.
        let cand_logits = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let drafts: [u32; DFLASH_NUM_PROPOSALS] = std::array::from_fn(|s| cand_ids[s][0]);

        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 1, 0.0),
            7
        );
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 5, 1, -0.25),
            5
        );
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 4, 1, f32::NAN),
            4
        );
    }

    #[test]
    fn truncate_early_on_flat_and_stops_at_first_uncertain_slot() {
        let cand_ids = make_shortlist_ids();
        let mut cand_logits = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let drafts: [u32; DFLASH_NUM_PROPOSALS] = std::array::from_fn(|s| cand_ids[s][0]);

        // Slots 0, 1 are sharp (~0.99); slot 2 is flat (~0.0625); slots 3..7 are sharp (~0.99).
        for s in [0usize, 1, 3, 4, 5, 6] {
            cand_logits[s][0] = 8.0;
        }

        let conf = dflash_draft_confidences(&drafts, &cand_ids, &cand_logits);
        assert!(conf[0] > 0.99, "slot 0 conf={}", conf[0]);
        assert!(conf[1] > 0.99, "slot 1 conf={}", conf[1]);
        assert!(
            (conf[2] - 1.0 / 16.0).abs() < 1e-5,
            "slot 2 conf={}",
            conf[2]
        );
        assert!(conf[3] > 0.99, "slot 3 conf={}", conf[3]);

        // Must stop at first uncertain slot (s = 2) -> k = 2, NOT include sharp slots 3..7.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 1, 0.55),
            2
        );
        // All-flat logits truncate down to min_k = 1.
        let all_flat = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &all_flat, 7, 1, 0.55),
            1
        );
    }

    #[test]
    fn truncate_retains_full_k7_on_sharp_logits() {
        let cand_ids = make_shortlist_ids();
        let mut cand_logits = [[-2.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let drafts: [u32; DFLASH_NUM_PROPOSALS] = std::array::from_fn(|s| cand_ids[s][0]);
        for s in 0..DFLASH_NUM_PROPOSALS {
            cand_logits[s][0] = 6.0;
        }

        let conf = dflash_draft_confidences(&drafts, &cand_ids, &cand_logits);
        for (s, &p) in conf.iter().enumerate() {
            assert!(p > 0.99, "sharp slot {s} had low confidence {p}");
        }
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 1, 0.65),
            7
        );
        // Respects max_k < 7 even when all 7 slots are confident.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 5, 1, 0.65),
            5
        );
    }

    #[test]
    fn lattice_non_top1_candidate_matching_and_stability() {
        let cand_ids = make_shortlist_ids();
        let mut cand_logits = [[-1000.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];

        // Slot 0: large-magnitude logits (tests shift-by-max numerical stability),
        // top-1 is index 0 (+1000.0), lattice chooses index 3 (+999.0):
        // p(index 3) = exp(-1) / (1 + exp(-1)) ≈ 0.26894
        cand_logits[0].fill(980.0);
        cand_logits[0][0] = 1000.0;
        cand_logits[0][3] = 999.0;

        // Slot 1: lattice chooses index 2 which actually holds the highest logit (unsorted shortlist)
        cand_logits[1].fill(0.0);
        cand_logits[1][2] = 7.0;

        // Slot 2: token not present in cand_ids -> conservative 0.0 confidence
        cand_logits[2].fill(0.0);
        cand_logits[2][0] = 10.0;

        let drafts = [
            cand_ids[0][3],
            cand_ids[1][2],
            999_999, // absent from cand_ids[2]
            cand_ids[3][0],
            cand_ids[4][0],
            cand_ids[5][0],
            cand_ids[6][0],
        ];

        let conf = dflash_draft_confidences(&drafts, &cand_ids, &cand_logits);
        let expected_s0 = (1.0f64 / (1.0 + 1.0f64.exp())) as f32;
        assert!(
            (conf[0] - expected_s0).abs() < 1e-4,
            "expected non-top1 prob {expected_s0:.5}, got {:.5}",
            conf[0]
        );
        assert!(conf[1] > 0.98, "expected slot 1 index 2 prob > 0.98, got {}", conf[1]);
        assert_eq!(conf[2], 0.0, "missing candidate must report 0.0 confidence");

        // At p_min = 0.20, slots 0 (~0.269) and 1 (~0.986) pass, slot 2 (0.0) stops -> k = 2.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 1, 0.20),
            2
        );
        // At p_min = 0.40, slot 0 (~0.269 < 0.40) stops immediately -> clamped to min_k = 1.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 1, 0.40),
            1
        );
    }

    #[test]
    fn truncate_min_k_clamping() {
        let cand_ids = make_shortlist_ids();
        let cand_logits = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let drafts: [u32; DFLASH_NUM_PROPOSALS] = std::array::from_fn(|s| cand_ids[s][0]);

        // All confidences are 0.0625 < 0.55, so result clamps up to min_k.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 3, 0.55),
            3
        );
        // When min_k > max_k, result clamps to min_k.min(max_k) == max_k.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 2, 5, 0.55),
            2
        );
        // Zero max_k returns 0.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 0, 1, 0.55),
            0
        );
        // p_min > 1.0 still clamps cleanly to min_k.
        assert_eq!(
            truncate_draft_by_confidence(&drafts, &cand_ids, &cand_logits, 7, 2, 1.5),
            2
        );
    }

    #[test]
    fn adaptive_slru_p_min_bounds_and_overrides() {
        // Explicit user override (> 0.0) always wins in both Resident and BoundedSlru modes.
        assert_eq!(adaptive_slru_p_min(0.55, false, 0.0), 0.55);
        assert_eq!(adaptive_slru_p_min(0.42, true, 0.90), 0.42);
        assert_eq!(adaptive_slru_p_min(1.50, true, 0.50), 1.0);

        // Resident mode auto default is conservative constant DFLASH_RESIDENT_DEFAULT_P_MIN.
        assert_eq!(
            adaptive_slru_p_min(0.0, false, 0.0),
            DFLASH_RESIDENT_DEFAULT_P_MIN
        );
        assert_eq!(
            adaptive_slru_p_min(0.0, false, 0.95),
            DFLASH_RESIDENT_DEFAULT_P_MIN
        );

        // BoundedSlru auto mode: smooth monotonic ramp in [0.35, 0.65] for miss_rate > 0.20.
        let p_low = adaptive_slru_p_min(0.0, true, 0.2001);
        let p_mid = adaptive_slru_p_min(0.0, true, 0.50);
        let p_60 = adaptive_slru_p_min(0.0, true, 0.60);
        let p_high = adaptive_slru_p_min(0.0, true, 0.80);
        let p_max = adaptive_slru_p_min(0.0, true, 1.0);

        assert!((DFLASH_SLRU_P_MIN_LOW..=DFLASH_SLRU_P_MIN_HIGH).contains(&p_low));
        assert!((DFLASH_SLRU_P_MIN_LOW..=DFLASH_SLRU_P_MIN_HIGH).contains(&p_mid));
        assert!((DFLASH_SLRU_P_MIN_LOW..=DFLASH_SLRU_P_MIN_HIGH).contains(&p_60));
        assert!((DFLASH_SLRU_P_MIN_LOW..=DFLASH_SLRU_P_MIN_HIGH).contains(&p_high));
        assert!((DFLASH_SLRU_P_MIN_LOW..=DFLASH_SLRU_P_MIN_HIGH).contains(&p_max));
        assert!(p_low < p_mid && p_mid < p_60 && p_60 < p_high);
        assert!((p_60 - 0.55).abs() < 1e-5, "miss=0.60 expected ~0.55, got {p_60}");
        assert!((p_high - 0.65).abs() < 1e-5, "miss=0.80 expected 0.65, got {p_high}");
        assert!((p_max - 0.65).abs() < 1e-5, "miss=1.00 expected 0.65, got {p_max}");

        // Continuity at miss_rate = 0.20 and safe handling of low / NaN miss rates.
        let p_at_20 = adaptive_slru_p_min(0.0, true, 0.20);
        assert!((p_at_20 - DFLASH_SLRU_P_MIN_LOW).abs() < 1e-5);
        assert!((p_low - p_at_20).abs() < 1e-3);
        assert_eq!(
            adaptive_slru_p_min(0.0, true, 0.0),
            DFLASH_RESIDENT_DEFAULT_P_MIN
        );
        assert_eq!(
            adaptive_slru_p_min(0.0, true, f64::NAN),
            DFLASH_RESIDENT_DEFAULT_P_MIN
        );
    }
}
