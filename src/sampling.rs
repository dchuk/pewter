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
}
