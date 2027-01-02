//! Temperature / top-p sampling and mathematically lossless Leviathan-Chen speculative
//! rejection sampling with residual correction `(p - q)_+` for DFlash2.
//!
//! When `temperature <= 0.0`, callers use the zero-overhead GPU argmax / greedy verify path.
//! When `temperature > 0.0`, both standalone decoding and DFlash2 speculative decoding draw
//! from the exact same `(temperature, top_p)` target distribution over `0..valid_vocab`.

use crate::dflash::DFLASH_NUM_PROPOSALS;
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DFLASH_TOPK: usize = 16;

/// Logit threshold below `max_l` (after `/ temperature`) beyond which `exp(scaled)` is `< 1.5e-8`
/// (below FP32 significance relative to `exp(0) = 1.0`).
const LOGIT_EXP_CUTOFF: f32 = -18.0;

/// Slightly wider margin used during the single-pass online collector so FP32 rounding never
/// drops any candidate that passes the exact `(x - max_l) * inv_t > LOGIT_EXP_CUTOFF` test.
const COLLECT_MARGIN_MULT: f32 = 18.0625;

thread_local! {
    static SPARSE_SCRATCH: RefCell<Vec<(u32, f32)>> = RefCell::new(Vec::with_capacity(512));
    static BLOCK_SPARSE_SCRATCH: RefCell<[Vec<(u32, f32)>; DFLASH_NUM_PROPOSALS]> =
        RefCell::new(std::array::from_fn(|_| Vec::with_capacity(256)));
}

/// Parse `PEWTER_BLOCK_ACCEPT` environment string (`0` / `false` / `no` / `off` disables
/// Sun et al. 2024 exact joint block verification and reverts to token-by-token Leviathan-Chen;
/// default `true` ON).
#[inline]
pub fn parse_block_accept_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when Sun et al. 2024 exact joint block speculative verification
/// (`PEWTER_BLOCK_ACCEPT`, default `true` ON) is enabled. Set `PEWTER_BLOCK_ACCEPT=0` to revert
/// to token-by-token Leviathan-Chen for paired A/B benchmarking.
#[inline]
pub fn block_accept_enabled() -> bool {
    let raw = std::env::var("PEWTER_BLOCK_ACCEPT").ok();
    parse_block_accept_env_str(raw.as_deref())
}

/// Parse `PEWTER_STOCHASTIC_BULK_COPY` environment string (`0` / `false` / `no` / `off` disables
/// exact stochastic verification over `32..=128`-token `--bulk-copy` draft blocks at
/// `temperature > 0`; default `true` ON, inspired by `Kryzern/ember-engine` `aea68844`).
#[inline]
pub fn parse_stochastic_bulk_copy_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        None => true,
    }
}

/// Returns `true` when exact stochastic `--bulk-copy` verification (`PEWTER_STOCHASTIC_BULK_COPY`,
/// default `true` ON) is enabled for `temperature > 0`.
#[inline]
pub fn stochastic_bulk_copy_enabled() -> bool {
    let raw = std::env::var("PEWTER_STOCHASTIC_BULK_COPY").ok();
    parse_stochastic_bulk_copy_env_str(raw.as_deref())
}

/// Parse `PEWTER_KNOWN_DRAWS` environment string (`1` / `true` / `yes` / `on` enables zero-entropy
/// exponential-race speculative sampling (`kazuho/citri` + `arXiv:2612.25280`); default `false`
/// OFF for paired A/B benchmarking).
#[inline]
pub fn parse_known_draws_env_str(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Returns `true` when zero-entropy exponential-race speculative sampling (`PEWTER_KNOWN_DRAWS`,
/// default `false` OFF) is enabled.
#[inline]
pub fn known_draws_enabled() -> bool {
    let raw = std::env::var("PEWTER_KNOWN_DRAWS").ok();
    parse_known_draws_env_str(raw.as_deref())
}

/// Deterministic zero-entropy exponential-race speculative sampler (`kazuho/citri` +
/// `enigma-labz` `arXiv:2612.25280`, gated by `PEWTER_KNOWN_DRAWS`).
///
/// Maps each `(seed, pos, token_id)` via `SplitMix64` to an independent unit exponential variate
/// `E_i = -ln(U_i)` (`U_i in (0, 1)`), yielding:
/// - Exact categorical draw `argmin_i (E_i / p_i)` (mathematically identical to multinomial `p`!),
/// - Deterministic drafter ranking `0.81 * draft_logit - 0.59 * temp * ln(E_i)` at `T > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownDrawsRace {
    seed: u64,
}

impl KnownDrawsRace {
    /// Create a deterministic exponential-race sampler from a 64-bit sequence `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// Configured 64-bit race seed.
    #[inline]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    fn splitmix64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Deterministic 53-bit uniform variate strictly inside `(0.0, 1.0)` for `(pos, token_id)`.
    #[inline]
    pub fn unit_uniform(&self, pos: u64, token_id: u32) -> f64 {
        const INV_2_POW_53: f64 = 1.0 / 9_007_199_254_740_992.0;
        let h = Self::splitmix64(
            self.seed
                ^ Self::splitmix64(pos.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ Self::splitmix64((token_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
        );
        (((h >> 11) as f64) + 0.5) * INV_2_POW_53
    }

    /// Deterministic unit exponential variate `E = -ln(U) ~ Exp(1)` strictly `> 0.0` and finite.
    #[inline]
    pub fn unit_exp(&self, pos: u64, token_id: u32) -> f64 {
        -self.unit_uniform(pos, token_id).ln()
    }

    /// Exact target draw `argmin_i (E_i / p_i)` over a dense probability slice `probs`.
    pub fn draw_from_probs(&self, pos: u64, probs: &[f32]) -> u32 {
        let mut best_id = 0u32;
        let mut best_key = f64::INFINITY;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 && p.is_finite() {
                let id = i as u32;
                let key = self.unit_exp(pos, id) / (p as f64);
                if key < best_key {
                    best_key = key;
                    best_id = id;
                }
            }
        }
        best_id
    }

    /// Exact target draw `argmin_{(id, p)} (E(pos, id) / p)` over a sparse `(token_id, prob)` slice.
    pub fn draw_from_sparse(&self, pos: u64, entries: &[(u32, f32)]) -> u32 {
        let mut best_id = entries.first().map_or(0, |&(id, _)| id);
        let mut best_key = f64::INFINITY;
        for &(id, p) in entries {
            if p > 0.0 && p.is_finite() {
                let key = self.unit_exp(pos, id) / (p as f64);
                if key < best_key {
                    best_key = key;
                    best_id = id;
                }
            }
        }
        best_id
    }

    /// Exact target draw directly from FP32 `logits` at `(temperature, top_p)` (greedy argmax
    /// when `params.is_greedy()`).
    pub fn draw_from_logits(&self, pos: u64, logits: &[f32], params: SamplingParams) -> u32 {
        if params.is_greedy() {
            return argmax_token(logits);
        }
        SPARSE_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            compute_sparse_probs_into(logits, params, &mut scratch);
            self.draw_from_sparse(pos, &scratch)
        })
    }

    /// Empirical drafter ranking score (`arXiv:2612.25280`) for `T > 0`:
    /// `0.81 * draft_logit - 0.59 * temp * ln(e_i)`.
    #[inline]
    pub fn rank_draft_logit(draft_logit: f32, temp: f32, e_i: f64) -> f32 {
        let t = if temp.is_finite() && temp > 0.0 {
            temp
        } else {
            0.0
        };
        let ln_e = e_i.max(f64::MIN_POSITIVE).ln() as f32;
        0.81 * draft_logit - 0.59 * t * ln_e
    }

    /// Pick the highest-ranked draft token from `(cand_ids, cand_logits)` at position `pos` and `temp`.
    pub fn rank_draft_candidates(
        &self,
        pos: u64,
        cand_ids: &[u32],
        cand_logits: &[f32],
        temp: f32,
    ) -> u32 {
        let n = cand_ids.len().min(cand_logits.len());
        if n == 0 {
            return 0;
        }
        let mut best_id = cand_ids[0];
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..n {
            let id = cand_ids[i];
            let e_i = self.unit_exp(pos, id);
            let score = Self::rank_draft_logit(cand_logits[i], temp, e_i);
            if score > best_score {
                best_score = score;
                best_id = id;
            }
        }
        best_id
    }
}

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

/// OpenAI / HuggingFace sampling penalties and token `logit_bias`, kept separate from
/// [`SamplingParams`] so default greedy GPU argmax has zero overhead when inactive.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingPenalties {
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplingPenalties {
    fn default() -> Self {
        Self {
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplingPenalties {
    /// Returns `true` if any penalty or `logit_bias` entry will modify logits.
    #[inline]
    pub fn is_active(&self) -> bool {
        (self.frequency_penalty.is_finite() && self.frequency_penalty.abs() > 1e-6)
            || (self.presence_penalty.is_finite() && self.presence_penalty.abs() > 1e-6)
            || (self.repetition_penalty.is_finite()
                && self.repetition_penalty > 0.0
                && (self.repetition_penalty - 1.0).abs() > 1e-6)
            || !self.logit_bias.is_empty()
    }

    /// Apply repetition, frequency, presence penalties (for previously generated token `counts`)
    /// and per-token `logit_bias` in-place to `logits`.
    pub fn apply_to_logits(&self, logits: &mut [f32], counts: &HashMap<u32, u32>) {
        if !self.is_active() || logits.is_empty() {
            return;
        }
        let freq = if self.frequency_penalty.is_finite() {
            self.frequency_penalty
        } else {
            0.0
        };
        let pres = if self.presence_penalty.is_finite() {
            self.presence_penalty
        } else {
            0.0
        };
        let rep = if self.repetition_penalty.is_finite() && self.repetition_penalty > 0.0 {
            self.repetition_penalty
        } else {
            1.0
        };
        let has_rep = (rep - 1.0).abs() > 1e-6;
        let has_fp = freq.abs() > 1e-6 || pres.abs() > 1e-6;

        if has_rep || has_fp {
            for (&tok_id, &count) in counts {
                if count == 0 {
                    continue;
                }
                let idx = tok_id as usize;
                if idx >= logits.len() {
                    continue;
                }
                let l = &mut logits[idx];
                if !l.is_finite() {
                    continue;
                }
                if has_rep {
                    if *l > 0.0 {
                        *l /= rep;
                    } else {
                        *l *= rep;
                    }
                }
                if has_fp {
                    *l -= (count as f32) * freq + pres;
                }
            }
        }

        for &(tok_id, bias) in &self.logit_bias {
            let idx = tok_id as usize;
            if idx < logits.len() && bias.is_finite() {
                logits[idx] += bias.clamp(-100.0, 100.0);
            }
        }
    }
}

/// Convert 32 random bits into a 24-bit uniform float strictly inside `(0.0, 1.0)`
/// (`trymirai/uzu` PR #1513): computes `(bits >> 8) as f32 * (1.0 / 16_777_216.0)` clamped to
/// `[f32::MIN_POSITIVE, 1.0 - f32::EPSILON]`.
///
/// Guarantees `u` NEVER equals `0.0` or rounds to `1.0`, so Gumbel-max transforms
/// `-(-u.ln()).ln()` can never produce `inf` or `0.0 * inf = NaN`.
#[inline]
pub fn uniform_f32_from_u32(bits: u32) -> f32 {
    const INV_2_POW_24: f32 = 1.0 / 16_777_216.0;
    let raw = ((bits >> 8) as f32) * INV_2_POW_24;
    raw.clamp(f32::MIN_POSITIVE, 1.0 - f32::EPSILON)
}

/// Convert 64 random bits into a 24-bit uniform float strictly inside `(0.0, 1.0)` via
/// [`uniform_f32_from_u32`].
#[inline]
pub fn uniform_f32_from_u64(bits: u64) -> f32 {
    uniform_f32_from_u32((bits >> 32) as u32)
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

    /// 24-bit uniform float strictly inside `(0.0, 1.0)` (`[f32::MIN_POSITIVE, 1.0 - f32::EPSILON]`).
    /// Never emits `0.0` or `1.0`, eliminating `ln(0)` and `-ln(-ln(1.0)) = inf` / `NaN` hazards.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        uniform_f32_from_u64(self.next_u64())
    }

    /// Standard Gumbel(0, 1) variate `-ln(-ln(u))`, guaranteed finite for every RNG state.
    #[inline]
    pub fn next_gumbel_f32(&mut self) -> f32 {
        let u = self.next_f32();
        -(-u.ln()).ln()
    }
}

/// Compact sparse probability distribution over active vocabulary entries `(token_id, prob)`.
///
/// Built via a single scan over `logits` using an online running-max threshold filter
/// (`(logit - max_l) * inv_t > -18.0`), running `exp`, softmax normalization, and `top_p`
/// nucleus truncation strictly on the tiny active set (typically 50–300 entries out of 248K)
/// with zero `O(V)` dense buffer allocation.
#[derive(Debug, Clone)]
pub struct SparseProbs {
    entries: Vec<(u32, f32)>,
}

impl SparseProbs {
    /// Compute the exact sparse `(temperature, top_p)` distribution over `logits[0..valid_vocab]`.
    pub fn from_logits(logits: &[f32], params: SamplingParams) -> Self {
        let mut entries = Vec::with_capacity(256);
        compute_sparse_probs_into(logits, params, &mut entries);
        Self { entries }
    }

    /// Active `(token_id, probability)` pairs summing to `1.0`.
    #[inline]
    pub fn entries(&self) -> &[(u32, f32)] {
        &self.entries
    }

    /// Number of active tokens with non-zero probability.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up the probability of `token_id` in the compact active support (`0.0` if pruned).
    #[inline]
    pub fn prob_of(&self, token_id: u32) -> f32 {
        sparse_prob_of(&self.entries, token_id)
    }

    /// Sample one token ID directly from the compact active support.
    #[inline]
    pub fn sample(&self, rng: &mut Rng64) -> u32 {
        sample_sparse(&self.entries, rng)
    }

    /// Materialize a dense `[vocab_size]` probability vector (mostly for tests / diagnostics).
    pub fn to_dense(&self, vocab_size: usize) -> Vec<f32> {
        let mut probs = vec![0.0f32; vocab_size];
        for &(idx, p) in &self.entries {
            let i = idx as usize;
            if i < vocab_size {
                probs[i] = p;
            }
        }
        probs
    }
}

#[inline]
fn sparse_prob_of(entries: &[(u32, f32)], token_id: u32) -> f32 {
    for &(id, p) in entries {
        if id == token_id {
            return p;
        }
    }
    0.0
}

#[inline]
fn sample_sparse(entries: &[(u32, f32)], rng: &mut Rng64) -> u32 {
    if entries.is_empty() {
        return 0;
    }
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    let mut last_nz = entries[0].0;
    for &(id, p) in entries {
        if p > 0.0 {
            last_nz = id;
            cum += p;
            if u < cum {
                return id;
            }
        }
    }
    last_nz
}

/// Branchless 32-wide predicate (`Niko1221/Strata` `7b9a422`): returns `true` iff at least
/// one lane in `chunk` satisfies `x >= limit` (NaN-safe, uses NEON `vcgeq_f32` on aarch64).
#[inline(always)]
fn chunk32_any_ge(chunk: &[f32; 32], limit: f32) -> bool {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::{
            vcgeq_f32, vdupq_n_f32, vld1q_f32, vmaxvq_u32, vorrq_u32,
        };
        let ptr = chunk.as_ptr();
        let vlim = vdupq_n_f32(limit);
        let m0 = vcgeq_f32(vld1q_f32(ptr.add(0)), vlim);
        let m1 = vcgeq_f32(vld1q_f32(ptr.add(4)), vlim);
        let m2 = vcgeq_f32(vld1q_f32(ptr.add(8)), vlim);
        let m3 = vcgeq_f32(vld1q_f32(ptr.add(12)), vlim);
        let m4 = vcgeq_f32(vld1q_f32(ptr.add(16)), vlim);
        let m5 = vcgeq_f32(vld1q_f32(ptr.add(20)), vlim);
        let m6 = vcgeq_f32(vld1q_f32(ptr.add(24)), vlim);
        let m7 = vcgeq_f32(vld1q_f32(ptr.add(28)), vlim);
        let m01 = vorrq_u32(m0, m1);
        let m23 = vorrq_u32(m2, m3);
        let m45 = vorrq_u32(m4, m5);
        let m67 = vorrq_u32(m6, m7);
        let m03 = vorrq_u32(m01, m23);
        let m47 = vorrq_u32(m45, m67);
        vmaxvq_u32(vorrq_u32(m03, m47)) != 0
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut any = 0u32;
        for &x in chunk {
            any |= u32::from(x >= limit);
        }
        any != 0
    }
}

/// Exact 32-wide block-pruned `top_k` over `logits` (`Niko1221/Strata` `7b9a422`).
///
/// Maintains a running threshold `limit`, skips 99%+ of 32-element blocks via branchless
/// NEON `chunk32_any_ge`, and periodically tightens `limit` via `select_nth_unstable_by`.
/// Writes the exact top-`k` `(token_id, logit)` pairs sorted descending by `(logit, -idx)`.
pub fn top_k_block_pruned(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    out.clear();
    let n = logits.len();
    if n == 0 || k == 0 {
        return;
    }
    let k = k.min(n);
    let compact_at = (k.saturating_mul(2)).max(256);

    let mut limit = f32::NEG_INFINITY;
    let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };

    let (chunks, rem) = logits.as_chunks::<32>();
    for (ci, chunk) in chunks.iter().enumerate() {
        if limit.is_finite() && !chunk32_any_ge(chunk, limit) {
            continue;
        }
        let base = ci * 32;
        for (j, &x) in chunk.iter().enumerate() {
            if x >= limit && x.is_finite() {
                out.push(((base + j) as u32, x));
            }
        }
        if out.len() >= compact_at {
            out.select_nth_unstable_by(k - 1, cmp_desc);
            out.truncate(k);
            limit = out[k - 1].1;
        }
    }

    let rem_base = chunks.len() * 32;
    for (j, &x) in rem.iter().enumerate() {
        if x >= limit && x.is_finite() {
            out.push(((rem_base + j) as u32, x));
        }
    }

    if out.len() > k {
        out.select_nth_unstable_by(k - 1, cmp_desc);
        out.truncate(k);
    }
    out.sort_unstable_by(cmp_desc);
}

/// 32-wide block-pruned exponential-race (`Gumbel-Max`) single-row categorical draw
/// (`Niko1221/Strata` `7b9a422`) supporting `(temperature, top_k, top_p)` with zero `O(V)` heap alloc.
pub fn exp_race_draw_row(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Rng64,
) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    if !temperature.is_finite() || temperature <= 1e-5 {
        return argmax_token(logits);
    }
    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        if top_k > 0 && top_k < n {
            top_k_block_pruned(logits, top_k, &mut scratch);
            if scratch.is_empty() {
                return 0;
            }
            let max_l = scratch[0].1;
            let inv_t = 1.0f32 / temperature.max(1e-5);
            let mut sum = 0.0f64;
            let mut write = 0usize;
            for read in 0..scratch.len() {
                let (idx, x) = scratch[read];
                let scaled = (x - max_l) * inv_t;
                if scaled > LOGIT_EXP_CUTOFF {
                    let v = scaled.exp();
                    scratch[write] = (idx, v);
                    write += 1;
                    sum += v as f64;
                }
            }
            scratch.truncate(write);
            if sum <= 0.0 || !sum.is_finite() || scratch.is_empty() {
                return argmax_token(logits);
            }
            let inv_sum = (1.0 / sum) as f32;
            for (_, p) in scratch.iter_mut() {
                *p *= inv_sum;
            }
            let tp = top_p.clamp(0.0, 1.0);
            if tp < 0.9999 {
                let mut cum = 0.0f32;
                let mut keep_n = 0usize;
                for &(_, p) in scratch.iter() {
                    cum += p;
                    keep_n += 1;
                    if cum >= tp {
                        break;
                    }
                }
                scratch.truncate(keep_n);
            }
        } else {
            compute_sparse_probs_into(
                logits,
                SamplingParams { temperature, top_p },
                &mut scratch,
            );
            if scratch.is_empty() {
                return 0;
            }
        }

        // Exponential race draw: `argmin_i (-ln(u_i) / p_i)` equals exact categorical draw `P(i) = p_i / sum(p)`.
        let mut best_id = scratch[0].0;
        let mut best_key = f32::INFINITY;
        for &(id, p) in scratch.iter() {
            if p > 0.0 {
                let u = rng.next_f32();
                let exp1 = -u.ln();
                let key = exp1 / p;
                if key < best_key {
                    best_key = key;
                    best_id = id;
                }
            }
        }
        best_id
    })
}

/// Single-pass 32-wide NEON block-pruned threshold filter + compact `exp` / softmax / `top_p`
/// into reusable `out` (`Niko1221/Strata` `7b9a422`).
///
/// 100% bit-exact equivalent to scalar scanning: skips 99%+ of 32-element blocks in 202K–248K
/// vocabularies via branchless `chunk32_any_ge(chunk, cutoff)` while producing the identical
/// active candidate sequence, sum, and probabilities.
fn compute_sparse_probs_into(
    logits: &[f32],
    params: SamplingParams,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    let n = logits.len();
    if n == 0 {
        return;
    }

    let temp = params.temperature.max(1e-5);
    let inv_t = 1.0f32 / temp;
    let margin = COLLECT_MARGIN_MULT * temp;

    // Single 32-wide block-pruned scan over `logits` to track global `max_l` while collecting
    // all entries that could possibly satisfy `(x - max_l) * inv_t > -18.0`. Because `max_l` only
    // increases, `cutoff <= final_cutoff` and `cutoff <= max_l`, so if no lane in a 32-element
    // chunk satisfies `x >= cutoff`, the entire chunk can be skipped with 0-ULP bit-exact parity!
    let mut max_l = f32::NEG_INFINITY;
    let mut cutoff = f32::NEG_INFINITY;
    let mut prune_at = 8192usize;

    let (chunks, rem) = logits.as_chunks::<32>();
    for (ci, chunk) in chunks.iter().enumerate() {
        if cutoff.is_finite() && !chunk32_any_ge(chunk, cutoff) {
            continue;
        }
        let base = ci * 32;
        for (j, &x) in chunk.iter().enumerate() {
            if x > max_l {
                max_l = x;
                let c = max_l - margin;
                cutoff = if c.is_finite() { c } else { f32::NEG_INFINITY };
                out.push(((base + j) as u32, x));
                if out.len() >= prune_at {
                    out.retain(|&(_, l)| l >= cutoff);
                    prune_at = (out.len().saturating_mul(2)).max(8192);
                }
            } else if x >= cutoff && x.is_finite() {
                out.push(((base + j) as u32, x));
            }
        }
    }
    let rem_base = chunks.len() * 32;
    for (j, &x) in rem.iter().enumerate() {
        if x > max_l {
            max_l = x;
            let c = max_l - margin;
            cutoff = if c.is_finite() { c } else { f32::NEG_INFINITY };
            out.push(((rem_base + j) as u32, x));
            if out.len() >= prune_at {
                out.retain(|&(_, l)| l >= cutoff);
                prune_at = (out.len().saturating_mul(2)).max(8192);
            }
        } else if x >= cutoff && x.is_finite() {
            out.push(((rem_base + j) as u32, x));
        }
    }

    if !max_l.is_finite() || out.is_empty() {
        out.clear();
        out.push((0, 1.0));
        return;
    }

    // Exact threshold check + `exp` + sum strictly over the compact active candidate set.
    let mut sum = 0.0f64;
    let mut write = 0usize;
    let mut best_idx = 0u32;
    let mut best_l = f32::NEG_INFINITY;
    for read in 0..out.len() {
        let (idx, x) = out[read];
        if x > best_l {
            best_l = x;
            best_idx = idx;
        }
        let scaled = (x - max_l) * inv_t;
        if scaled > LOGIT_EXP_CUTOFF {
            let v = scaled.exp();
            out[write] = (idx, v);
            write += 1;
            sum += v as f64;
        }
    }
    out.truncate(write);

    if sum <= 0.0 || !sum.is_finite() || out.is_empty() {
        out.clear();
        out.push((best_idx, 1.0));
        return;
    }

    let inv_sum = (1.0 / sum) as f32;
    for (_, p) in out.iter_mut() {
        *p *= inv_sum;
    }

    let top_p = params.top_p.clamp(0.0, 1.0);
    if top_p < 0.9999 {
        // Keep significant support (`p > 1e-7`) and sort only the compact active set.
        out.retain(|&(_, p)| p > 1e-7);
        if out.is_empty() {
            out.push((best_idx, 1.0));
            return;
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut cum = 0.0f32;
        let mut keep_n = 0usize;
        for &(_, p) in out.iter() {
            cum += p;
            keep_n += 1;
            if cum >= top_p {
                break;
            }
        }
        out.truncate(keep_n);
        let norm = 1.0 / cum.max(1e-12);
        for (_, p) in out.iter_mut() {
            *p *= norm;
        }
    }
}

/// Compute exact `(temperature, top_p)` probability distribution over `logits[0..valid_vocab]`.
///
/// Optimized for 248K-vocab models: performs a single threshold-filtered scan into a reusable
/// thread-local compact active set (typically 50–300 entries), runs `exp` / softmax / `top_p`
/// solely on that compact set, and scatters only active entries into the returned dense vector.
pub fn compute_probs_top_p(logits: &[f32], params: SamplingParams) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        compute_sparse_probs_into(logits, params, &mut scratch);
        let mut probs = vec![0.0f32; n];
        for &(idx, p) in scratch.iter() {
            let i = idx as usize;
            if i < n {
                probs[i] = p;
            }
        }
        probs
    })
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

#[inline]
fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Sample one token ID directly from FP32 target logits using `(temperature, top_p)`.
///
/// Zero per-token heap allocation: reuses a thread-local sparse active buffer rather than
/// allocating a full `O(V)` (`~1 MB`) probability vector.
pub fn sample_from_logits(logits: &[f32], params: SamplingParams, rng: &mut Rng64) -> u32 {
    if params.is_greedy() {
        return argmax_token(logits);
    }
    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        compute_sparse_probs_into(logits, params, &mut scratch);
        sample_sparse(&scratch, rng)
    })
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

    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        for j in 0..k {
            compute_sparse_probs_into(&cand_logits[j], params, &mut scratch);
            for &(idx, p) in scratch.iter() {
                let c = idx as usize;
                if c < DFLASH_TOPK {
                    q_probs[j][c] = p;
                }
            }
            let choice = sample_categorical(&q_probs[j], rng);
            drafts[j] = cand_ids[j][choice];
        }
    });
    (drafts, q_probs)
}

/// Exact deterministic greedy verification (`temperature <= 0.0`): 0-ULP argmax match.
#[inline]
fn verify_speculative_greedy(
    drafts: &[u32],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
) -> (usize, u32) {
    let k = drafts.len().min(DFLASH_NUM_PROPOSALS);
    for j in 0..k {
        let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
        let target_tok = argmax_token(row);
        if drafts[j] != target_tok {
            return (j, target_tok);
        }
    }
    let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
    (k, argmax_token(bonus_row))
}

/// Mathematically lossless speculative rejection sampling dispatcher.
///
/// - When `params.is_greedy()` (`temperature <= 0.0`), runs exact deterministic greedy argmax
///   verification (0-ULP unchanged).
/// - When `temperature > 0.0` and `PEWTER_BLOCK_ACCEPT` is enabled (default `true` ON), runs
///   Sun et al. 2024 (arXiv:2403.10444) exact joint block verification ([`block_accept`]).
/// - When `PEWTER_BLOCK_ACCEPT=0`, runs token-by-token Leviathan-Chen rejection sampling
///   ([`verify_speculative_leviathan_chen`]).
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
    if params.is_greedy() {
        return verify_speculative_greedy(drafts, target_logits_all, vocab_stride, valid_vocab);
    }
    if block_accept_enabled() {
        block_accept(
            drafts,
            cand_ids,
            q_probs,
            target_logits_all,
            vocab_stride,
            valid_vocab,
            params,
            rng,
        )
    } else {
        verify_speculative_leviathan_chen(
            drafts,
            cand_ids,
            q_probs,
            target_logits_all,
            vocab_stride,
            valid_vocab,
            params,
            rng,
        )
    }
}

/// Sun et al. 2024 (arXiv:2403.10444) exact joint block speculative verification (`block_accept`).
///
/// Computes cumulative capped probability ratios `ratio[j+1] = min(1.0, ratio[j] * p_j(d_j) / q_j(d_j))`
/// forward over `0..k`, tests full-block acceptance at `k` with probability `ratio[k]`, and on
/// rejection performs a reverse scan over exact residuals `(ratio[j] * p_j - q_j)_+` with
/// acceptance probability `Z_j / (Z_j + 1 - ratio[j])`.
///
/// Preserves the exact joint target distribution `p_0 * p_1 * ... * p_k` (0 approximation error)
/// while strictly matching or improving expected accepted tokens over token-by-token
/// Leviathan-Chen when correlated draft/target ratios compensate across consecutive slots.
/// Zero `O(V)` heap allocation per call via thread-local sparse buffers.
#[allow(clippy::too_many_arguments)]
pub fn block_accept(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    q_probs: &[[f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    if params.is_greedy() {
        return verify_speculative_greedy(drafts, target_logits_all, vocab_stride, valid_vocab);
    }
    let k = drafts.len().min(DFLASH_NUM_PROPOSALS);
    if k == 0 {
        let bonus_row = &target_logits_all[0..valid_vocab];
        return (0, sample_from_logits(bonus_row, params, rng));
    }

    BLOCK_SPARSE_SCRATCH.with(|cell| {
        let mut slots = cell.borrow_mut();

        // Forward pass: compute sparse target distributions `p_0..p_{k-1}` and cumulative capped
        // ratios `ratio[j+1] = min(1.0, ratio[j] * p_j(d_j) / q_j(d_j))`.
        let mut ratios = [0.0f64; DFLASH_NUM_PROPOSALS + 1];
        let mut p_sums = [0.0f64; DFLASH_NUM_PROPOSALS];
        let mut q_sums = [0.0f64; DFLASH_NUM_PROPOSALS];
        ratios[0] = 1.0;

        for j in 0..k {
            let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
            compute_sparse_probs_into(row, params, &mut slots[j]);

            let mut p_sum = 0.0f64;
            for &(_, pv) in slots[j].iter() {
                p_sum += pv as f64;
            }
            p_sums[j] = p_sum;

            let x = drafts[j];
            let p_x = sparse_prob_of(&slots[j], x) as f64;
            let mut q_x = 0.0f64;
            let mut q_sum = 0.0f64;
            for c in 0..DFLASH_TOPK {
                let qv = q_probs[j][c] as f64;
                q_sum += qv;
                if cand_ids[j][c] == x {
                    q_x += qv;
                }
            }
            q_sums[j] = q_sum;

            ratios[j + 1] = if ratios[j] <= 0.0 || p_x <= 0.0 {
                0.0
            } else if q_x <= 0.0 {
                1.0
            } else {
                (ratios[j] * (p_x / q_x)).min(1.0)
            };
        }

        // Full-block acceptance check at position k with probability `ratios[k]`.
        if ratios[k] >= 1.0 || (ratios[k] > 0.0 && (rng.next_f32() as f64) < ratios[k]) {
            let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
            let bonus = SPARSE_SCRATCH.with(|s_cell| {
                let mut scratch = s_cell.borrow_mut();
                compute_sparse_probs_into(bonus_row, params, &mut scratch);
                sample_sparse(&scratch, rng)
            });
            return (k, bonus);
        }

        // Reverse scan from j = k - 1 down to 0 over exact residuals `(ratios[j] * p_j - q_j)_+`.
        for j in (0..k).rev() {
            let r_j = ratios[j];
            if j > 0 && r_j <= 0.0 {
                continue;
            }

            let mut z_j = 0.0f64;
            for &mut (tid, ref mut p_val) in slots[j].iter_mut() {
                let mut q_tid = 0.0f64;
                for c in 0..DFLASH_TOPK {
                    if cand_ids[j][c] == tid {
                        q_tid += q_probs[j][c] as f64;
                    }
                }
                let res = (r_j * (*p_val as f64) - q_tid).max(0.0);
                *p_val = res as f32;
                z_j += res;
            }

            let accept_here = if j == 0 {
                true
            } else if z_j <= 1e-15 {
                false
            } else {
                // `s_j = sum(q_j - min(q_j, r_j * p_j)) = q_sum - r_j * p_sum + z_j`
                // equals `z_j + (1 - r_j)` for normalized distributions.
                let s_j = (q_sums[j] - r_j * p_sums[j] + z_j).max(z_j);
                if s_j <= z_j {
                    true
                } else {
                    let beta_j = (z_j / s_j).clamp(0.0, 1.0);
                    (rng.next_f32() as f64) < beta_j
                }
            };

            if accept_here {
                let corrected = if z_j > 1e-12 {
                    let inv = (1.0 / z_j) as f32;
                    for (_, v) in slots[j].iter_mut() {
                        *v *= inv;
                    }
                    sample_sparse(&slots[j], rng)
                } else {
                    let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
                    sample_from_logits(row, params, rng)
                };
                return (j, corrected);
            }
        }

        // Unreachable because j == 0 always terminates above, kept as defensive fallback.
        let row0 = &target_logits_all[0..valid_vocab];
        (0, sample_from_logits(row0, params, rng))
    })
}

/// Token-by-token Leviathan-Chen rejection sampling with residual correction `(p - q)_+`.
///
/// Zero `O(V)` allocation per verify slot: computes `p_j` and the exact residual distribution
/// `norm(max(0, p_j - q_j))` strictly over the compact sparse support of `p_j`.
#[allow(clippy::too_many_arguments)]
pub fn verify_speculative_leviathan_chen(
    drafts: &[u32],
    cand_ids: &[[u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    q_probs: &[[f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    if params.is_greedy() {
        return verify_speculative_greedy(drafts, target_logits_all, vocab_stride, valid_vocab);
    }
    let k = drafts.len().min(DFLASH_NUM_PROPOSALS);
    let mut n_accepted = 0usize;

    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();

        for j in 0..k {
            let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
            compute_sparse_probs_into(row, params, &mut scratch);

            let x = drafts[j];
            let p_x = sparse_prob_of(&scratch, x);
            // Find q_j(x) in the 16-candidate draft support.
            let mut q_x = 0.0f32;
            for c in 0..DFLASH_TOPK {
                if cand_ids[j][c] == x {
                    q_x += q_probs[j][c];
                }
            }

            let accept_prob = if q_x <= 0.0 {
                if p_x > 0.0 { 1.0 } else { 0.0 }
            } else {
                (p_x / q_x).min(1.0)
            };

            if accept_prob >= 1.0 || (accept_prob > 0.0 && rng.next_f32() < accept_prob) {
                n_accepted += 1;
                continue;
            }

            // Rejected at position j -> sample exact residual distribution norm(max(0, p_j - q_j))
            // strictly over the compact active support of p_j (zero dense vocab allocation).
            let mut res_sum = 0.0f64;
            for &mut (tid, ref mut p_val) in scratch.iter_mut() {
                let mut v = *p_val;
                for c in 0..DFLASH_TOPK {
                    if cand_ids[j][c] == tid {
                        v = (v - q_probs[j][c]).max(0.0);
                    }
                }
                *p_val = v;
                res_sum += v as f64;
            }

            let corrected = if res_sum > 1e-12 {
                let inv = (1.0 / res_sum) as f32;
                for (_, v) in scratch.iter_mut() {
                    *v *= inv;
                }
                sample_sparse(&scratch, rng)
            } else {
                // Degenerate numerical fallback: resample directly from target p_j.
                compute_sparse_probs_into(row, params, &mut scratch);
                sample_sparse(&scratch, rng)
            };
            return (n_accepted, corrected);
        }

        // All k drafts accepted -> sample bonus token from target distribution p_k.
        let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
        compute_sparse_probs_into(bonus_row, params, &mut scratch);
        let bonus = sample_sparse(&scratch, rng);
        (n_accepted, bonus)
    })
}

/// Exact temperature/top-p stochastic verification over an arbitrary-length (e.g. `32..=128`-token)
/// `--bulk-copy` verbatim draft block (`PEWTER_STOCHASTIC_BULK_COPY`, default `true` ON;
/// `Kryzern/ember-engine` `aea68844`).
///
/// For deterministic bulk-copy proposals (`q_j = δ_{drafts[j]}` point-mass at each slot `j`),
/// exact Sun et al. 2024 `block_accept` and Leviathan-Chen rejection sampling both reduce
/// identically to:
/// - Accept `drafts[j]` with exact probability `p_j(drafts[j])`,
/// - On the first rejection at slot `j`, sample from the exact normalized residual
///   `(p_j - δ_{drafts[j]})_+ / (1 - p_j(drafts[j]))` (zeroing out `drafts[j]` and renormalizing
///   the remaining active support),
/// - If all `k` draft tokens are accepted, sample a bonus token from `p_k`.
///
/// Preserves the exact joint target distribution `p_0 * p_1 * ... * p_k` with zero approximation
/// error and zero `O(V)` heap allocation (reusing thread-local `SPARSE_SCRATCH`). When
/// `params.is_greedy()` (`temperature <= 0.0`), performs exact 0-ULP greedy argmax verification
/// across the full `k`-token block.
pub fn verify_bulk_copy_stochastic(
    drafts: &[u32],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    let max_rows = if vocab_stride == 0 {
        0
    } else {
        target_logits_all.len() / vocab_stride
    };
    if max_rows == 0 || valid_vocab == 0 {
        return (0, 0);
    }
    let k = drafts.len().min(max_rows.saturating_sub(1));

    if params.is_greedy() {
        for (j, &draft_tok) in drafts.iter().take(k).enumerate() {
            let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
            let target_tok = argmax_token(row);
            if draft_tok != target_tok {
                return (j, target_tok);
            }
        }
        let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
        return (k, argmax_token(bonus_row));
    }

    if k == 0 {
        let row0 = &target_logits_all[0..valid_vocab];
        return (0, sample_from_logits(row0, params, rng));
    }

    SPARSE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();

        for (j, &draft_tok) in drafts.iter().take(k).enumerate() {
            let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
            compute_sparse_probs_into(row, params, &mut scratch);

            let p_x = sparse_prob_of(&scratch, draft_tok);
            if p_x >= 1.0 - 1e-7 || (p_x > 0.0 && rng.next_f32() < p_x) {
                continue;
            }

            // Rejected at slot j -> exact point-mass residual `(p_j - δ_{draft_tok})_+`:
            // zero out `draft_tok` and renormalize remaining support.
            let mut res_sum = 0.0f64;
            for &mut (tid, ref mut p_val) in scratch.iter_mut() {
                if tid == draft_tok {
                    *p_val = 0.0;
                } else {
                    res_sum += *p_val as f64;
                }
            }

            let corrected = if res_sum > 1e-12 {
                let inv = (1.0 / res_sum) as f32;
                for (_, v) in scratch.iter_mut() {
                    *v *= inv;
                }
                sample_sparse(&scratch, rng)
            } else {
                // Degenerate numerical edge: all probability mass was on `draft_tok`.
                draft_tok
            };
            return (j, corrected);
        }

        // All k bulk-copy drafts accepted -> sample exact bonus token from p_k.
        let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
        compute_sparse_probs_into(bonus_row, params, &mut scratch);
        let bonus = sample_sparse(&scratch, rng);
        (k, bonus)
    })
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

    fn reference_dense_probs_top_p(logits: &[f32], params: SamplingParams) -> Vec<f32> {
        let n = logits.len();
        if n == 0 {
            return Vec::new();
        }
        let inv_t = 1.0f32 / params.temperature.max(1e-5);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; n];
        let mut sum = 0.0f64;
        for (p, &x) in probs.iter_mut().zip(logits.iter()) {
            let scaled = (x - max_l) * inv_t;
            if scaled > LOGIT_EXP_CUTOFF {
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
            let mut active: Vec<(usize, f32)> = probs
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| if p > 1e-7 { Some((i, p)) } else { None })
                .collect();
            if active.is_empty() {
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

    #[test]
    fn sparse_probs_matches_dense_reference_on_large_vocab() {
        let vocab = 65_536usize;
        let mut logits = vec![-25.0f32; vocab];
        // Realistic peaked LLM logit tail scattered across a large vocab.
        let hot = [
            (17usize, 14.2f32),
            (1024, 13.8),
            (9999, 13.1),
            (32768, 12.6),
            (65530, 11.9),
            (4096, 10.5),
            (55555, 8.2),
            (12345, 5.0),
        ];
        for &(idx, val) in &hot {
            logits[idx] = val;
        }

        for params in [
            SamplingParams { temperature: 0.7, top_p: 0.9 },
            SamplingParams { temperature: 0.7, top_p: 1.0 },
            SamplingParams { temperature: 1.2, top_p: 0.95 },
            SamplingParams { temperature: 0.2, top_p: 0.8 },
        ] {
            let sp = SparseProbs::from_logits(&logits, params);
            assert!(
                sp.len() <= hot.len(),
                "expected compact sparse support <= {}, got {}",
                hot.len(),
                sp.len()
            );
            let expected = reference_dense_probs_top_p(&logits, params);
            let dense_from_sp = sp.to_dense(vocab);
            let dense_direct = compute_probs_top_p(&logits, params);

            let max_err_sp = expected
                .iter()
                .zip(dense_from_sp.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_err_direct = expected
                .iter()
                .zip(dense_direct.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err_sp < 1e-6, "SparseProbs mismatch: {max_err_sp}");
            assert!(max_err_direct < 1e-6, "compute_probs_top_p mismatch: {max_err_direct}");

            for &(idx, _) in &hot {
                assert!(
                    (sp.prob_of(idx as u32) - expected[idx]).abs() < 1e-6,
                    "prob_of({idx}) mismatch"
                );
            }
            assert_eq!(sp.prob_of(0), 0.0);
        }
    }

    #[test]
    fn sparse_probs_handles_monotonic_increase_and_degenerate_logits() {
        // Monotonically increasing logits trigger online pruning in the single-pass collector.
        let mono: Vec<f32> = (0..20_000usize).map(|i| (i as f32) * 0.01).collect();
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.92,
        };
        let expected = reference_dense_probs_top_p(&mono, params);
        let sp = SparseProbs::from_logits(&mono, params);
        let got = sp.to_dense(mono.len());
        let max_err = expected
            .iter()
            .zip(got.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "monotonic logits max_err={max_err}");

        // Degenerate all-NaN and all -inf inputs safely fall back to token 0 with prob 1.0.
        let nans = vec![f32::NAN; 16];
        let sp_nan = SparseProbs::from_logits(&nans, params);
        assert_eq!(sp_nan.entries(), &[(0, 1.0)]);

        let neg_infs = vec![f32::NEG_INFINITY; 16];
        let sp_inf = SparseProbs::from_logits(&neg_infs, params);
        assert_eq!(sp_inf.entries(), &[(0, 1.0)]);

        // Empty slice produces empty sparse distribution.
        assert!(SparseProbs::from_logits(&[], params).is_empty());
    }

    #[test]
    fn sample_from_logits_sparse_matches_exact_distribution() {
        let vocab = 1024usize;
        let mut logits = vec![-30.0f32; vocab];
        logits[10] = 3.0;
        logits[250] = 2.5;
        logits[999] = 2.0;
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
        };
        let expected = reference_dense_probs_top_p(&logits, params);

        let mut rng = Rng64::new(777_888);
        let mut counts = vec![0usize; vocab];
        let trials = 20_000usize;
        for _ in 0..trials {
            let tok = sample_from_logits(&logits, params, &mut rng) as usize;
            counts[tok] += 1;
        }
        let l1: f32 = expected
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(l1 < 0.02, "sparse sample_from_logits L1 error too large: {l1:.4}");
    }

    #[test]
    fn sampling_penalties_default_is_inactive_and_noop() {
        let p = SamplingPenalties::default();
        assert!(!p.is_active());
        let mut logits = vec![1.0, -2.0, 3.5, 0.0];
        let orig = logits.clone();
        let mut counts = HashMap::new();
        counts.insert(0, 5);
        counts.insert(2, 2);
        p.apply_to_logits(&mut logits, &counts);
        assert_eq!(logits, orig);
    }

    #[test]
    fn sampling_penalties_apply_frequency_presence_repetition_and_logit_bias() {
        let mut counts = HashMap::new();
        counts.insert(1, 3); // positive logit token repeated 3x
        counts.insert(2, 2); // negative logit token repeated 2x
        counts.insert(99, 4); // out-of-bounds token safely ignored

        let p = SamplingPenalties {
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            repetition_penalty: 2.0,
            logit_bias: vec![(0, 1.5), (3, -100.0), (500, 10.0)],
        };
        assert!(p.is_active());

        let mut logits = vec![2.0, 4.0, -1.5, 3.0];
        p.apply_to_logits(&mut logits, &counts);

        // Token 0: untouched by penalties, +1.5 logit_bias -> 3.5
        assert!((logits[0] - 3.5).abs() < 1e-6, "tok0={}", logits[0]);
        // Token 1: positive 4.0 / 2.0 = 2.0, then -(3*0.5 + 0.25) = 2.0 - 1.75 = 0.25
        assert!((logits[1] - 0.25).abs() < 1e-6, "tok1={}", logits[1]);
        // Token 2: negative -1.5 * 2.0 = -3.0, then -(2*0.5 + 0.25) = -3.0 - 1.25 = -4.25
        assert!((logits[2] - (-4.25)).abs() < 1e-6, "tok2={}", logits[2]);
        // Token 3: +(-100.0) logit_bias -> -97.0
        assert!((logits[3] - (-97.0)).abs() < 1e-6, "tok3={}", logits[3]);

        // Greedy selection after penalties/bias now picks token 0 (3.5) instead of formerly highest token 1 (4.0).
        let mut rng = Rng64::new(1);
        assert_eq!(sample_from_logits(&logits, SamplingParams::default(), &mut rng), 0);
    }

    #[test]
    fn block_accept_env_toggle_and_greedy_zero_ulp_identical() {
        assert!(parse_block_accept_env_str(None));
        assert!(parse_block_accept_env_str(Some("1")));
        assert!(parse_block_accept_env_str(Some("true")));
        assert!(!parse_block_accept_env_str(Some("0")));
        assert!(!parse_block_accept_env_str(Some("false")));
        assert!(!parse_block_accept_env_str(Some("NO")));
        assert!(!parse_block_accept_env_str(Some("off")));

        // Greedy (temp <= 0.0) must match 0-ULP identically across block_accept, Leviathan-Chen,
        // and verify_speculative_exact for partial accept, 0 accept, and all-k accept.
        let valid_vocab = 16usize;
        let greedy = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
        };
        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut q_probs = [[0.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..DFLASH_NUM_PROPOSALS {
            for c in 0..DFLASH_TOPK {
                cand_ids[s][c] = c as u32;
            }
            q_probs[s][0] = 1.0;
        }

        // Target argmaxes: row 0 -> 3, row 1 -> 7, row 2 -> 11, bonus row 3 -> 14.
        let mut logits_all = vec![-5.0f32; 4 * valid_vocab];
        logits_all[0 * valid_vocab + 3] = 5.0;
        logits_all[1 * valid_vocab + 7] = 5.0;
        logits_all[2 * valid_vocab + 11] = 5.0;
        logits_all[3 * valid_vocab + 14] = 5.0;

        for (drafts, expected) in [
            (&[3u32, 7, 11][..], (3usize, 14u32)),
            (&[3u32, 7, 9][..], (2usize, 11u32)),
            (&[1u32, 7, 11][..], (0usize, 3u32)),
        ] {
            let mut rng_a = Rng64::new(99);
            let mut rng_b = Rng64::new(99);
            let mut rng_c = Rng64::new(99);
            let r_block = block_accept(
                drafts,
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                greedy,
                &mut rng_a,
            );
            let r_lc = verify_speculative_leviathan_chen(
                drafts,
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                greedy,
                &mut rng_b,
            );
            let r_exact = verify_speculative_exact(
                drafts,
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                greedy,
                &mut rng_c,
            );
            assert_eq!(r_block, expected);
            assert_eq!(r_lc, expected);
            assert_eq!(r_exact, expected);
        }
    }

    #[test]
    fn block_accept_preserves_exact_2_token_joint_and_marginal_target_distribution() {
        // 2-token synthetic verification with:
        // - pos 0: draft over-proposes token 0 (q0=0.8 vs p0=0.4) and omits token 19 (outside support!)
        // - pos 1: draft under-proposes token 2 (q1=0.3 vs p1=0.7) -> correlated ratio compensation!
        let valid_vocab = 24usize;
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
        };

        let mut p0_logits = vec![-30.0f32; valid_vocab];
        p0_logits[0] = 0.4f32.ln();
        p0_logits[1] = 0.35f32.ln();
        p0_logits[19] = 0.25f32.ln(); // outside 16-candidate draft support

        let mut p1_logits = vec![-30.0f32; valid_vocab];
        p1_logits[2] = 0.7f32.ln();
        p1_logits[3] = 0.2f32.ln();
        p1_logits[20] = 0.1f32.ln(); // outside 16-candidate draft support

        let mut p2_logits = vec![-30.0f32; valid_vocab];
        p2_logits[0] = 0.0;

        let p0 = compute_probs_top_p(&p0_logits, params);
        let p1 = compute_probs_top_p(&p1_logits, params);

        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[-30.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..2 {
            for c in 0..DFLASH_TOPK {
                cand_ids[s][c] = c as u32;
            }
        }
        cand_logits[0][0] = 0.8f32.ln();
        cand_logits[0][1] = 0.2f32.ln();
        cand_logits[1][2] = 0.3f32.ln();
        cand_logits[1][3] = 0.7f32.ln();

        // Analytical 2-token exactness verification over all (y0, y1) pairs!
        let q0 = compute_probs_top_p(&cand_logits[0], params);
        let q1 = compute_probs_top_p(&cand_logits[1], params);
        let mut analytical_joint = vec![vec![0.0f64; valid_vocab]; valid_vocab];
        for d0 in 0..DFLASH_TOPK {
            let q0_d0 = q0[d0] as f64;
            if q0_d0 <= 0.0 {
                continue;
            }
            let r1 = (p0[d0] as f64 / q0_d0).min(1.0);
            let mut z1 = 0.0f64;
            for y1 in 0..valid_vocab {
                let q1_y1 = if y1 < DFLASH_TOPK { q1[y1] as f64 } else { 0.0 };
                z1 += (r1 * (p1[y1] as f64) - q1_y1).max(0.0);
            }
            let s1 = z1 + (1.0 - r1);
            let beta1 = if s1 > 0.0 { z1 / s1 } else { 0.0 };

            for d1 in 0..DFLASH_TOPK {
                let q1_d1 = q1[d1] as f64;
                if q1_d1 <= 0.0 {
                    continue;
                }
                let r2 = (r1 * (p1[d1] as f64) / q1_d1).min(1.0);
                // L = 2 emits (d0, d1)
                analytical_joint[d0][d1] += q0_d0 * q1_d1 * r2;
                // L = 1 emits (d0, y1 ~ residual_1)
                if z1 > 0.0 {
                    for y1 in 0..valid_vocab {
                        let q1_y1 = if y1 < DFLASH_TOPK { q1[y1] as f64 } else { 0.0 };
                        let res = (r1 * (p1[y1] as f64) - q1_y1).max(0.0);
                        analytical_joint[d0][y1] += q0_d0 * q1_d1 * (1.0 - r2) * beta1 * (res / z1);
                    }
                }
                // L = 0 resamples y0 ~ (p0 - q0)_+, then next step samples y1 ~ p1
                let rej_to_0 = q0_d0 * q1_d1 * (1.0 - r2) * (1.0 - beta1);
                let mut z0 = 0.0f64;
                for y0 in 0..valid_vocab {
                    let q0_y0 = if y0 < DFLASH_TOPK { q0[y0] as f64 } else { 0.0 };
                    z0 += ((p0[y0] as f64) - q0_y0).max(0.0);
                }
                if z0 > 0.0 {
                    for y0 in 0..valid_vocab {
                        let q0_y0 = if y0 < DFLASH_TOPK { q0[y0] as f64 } else { 0.0 };
                        let res0 = ((p0[y0] as f64) - q0_y0).max(0.0);
                        for y1 in 0..valid_vocab {
                            analytical_joint[y0][y1] += rej_to_0 * (res0 / z0) * (p1[y1] as f64);
                        }
                    }
                }
            }
        }
        let mut max_analytical_err = 0.0f64;
        for y0 in 0..valid_vocab {
            for y1 in 0..valid_vocab {
                let target_p = (p0[y0] as f64) * (p1[y1] as f64);
                max_analytical_err = max_analytical_err.max((analytical_joint[y0][y1] - target_p).abs());
            }
        }
        assert!(
            max_analytical_err < 1e-6,
            "analytical 2-token block_accept distribution error too large: {max_analytical_err:.3e}"
        );

        // Monte Carlo verification of the actual `block_accept` implementation.
        let mut logits_all = Vec::with_capacity(3 * valid_vocab);
        logits_all.extend_from_slice(&p0_logits);
        logits_all.extend_from_slice(&p1_logits);
        logits_all.extend_from_slice(&p2_logits);

        let mut rng = Rng64::new(2024_0310);
        let trials = 60_000usize;
        let mut counts_y0 = vec![0usize; valid_vocab];
        let mut counts_y1 = vec![0usize; valid_vocab];
        for _ in 0..trials {
            let (drafts, q_probs) = sample_dflash_drafts(&cand_ids, &cand_logits, 2, params, &mut rng);
            let (n_acc, next_tok) = block_accept(
                &drafts[..2],
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng,
            );
            let (y0, y1) = match n_acc {
                2 => (drafts[0], drafts[1]),
                1 => (drafts[0], next_tok),
                _ => (next_tok, sample_from_logits(&p1_logits, params, &mut rng)),
            };
            counts_y0[y0 as usize] += 1;
            counts_y1[y1 as usize] += 1;
        }

        let l1_y0: f32 = p0
            .iter()
            .zip(counts_y0.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        let l1_y1: f32 = p1
            .iter()
            .zip(counts_y1.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(l1_y0 < 0.02, "block_accept marginal y0 L1 error too large: {l1_y0:.4}");
        assert!(l1_y1 < 0.02, "block_accept marginal y1 L1 error too large: {l1_y1:.4}");
        assert!(counts_y0[19] > 12_000, "outside-support token 19 under-sampled: {}", counts_y0[19]);
        assert!(counts_y1[20] > 4_500, "outside-support token 20 under-sampled: {}", counts_y1[20]);
    }

    #[test]
    fn block_accept_beats_leviathan_chen_acceptance_on_correlated_distributions() {
        // Correlated 2-slot setup:
        // Slot 0: draft over-proposes token 0 (q0[0]=0.8 vs p0[0]=0.4 -> ratio=0.5).
        // Slot 1: draft under-proposes token 0 (q1[0]=0.4 vs p1[0]=0.8 -> ratio=2.0).
        // Joint ratio on (0, 0) is 0.5 * 2.0 = 1.0, so block_accept accepts BOTH tokens with
        // probability 1.0 whenever (0, 0) is drafted, whereas Leviathan-Chen rejects slot 0 50% of the time!
        let valid_vocab = 16usize;
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
        };

        let mut p0_logits = vec![-30.0f32; valid_vocab];
        p0_logits[0] = 0.4f32.ln();
        p0_logits[1] = 0.6f32.ln();

        let mut p1_logits = vec![-30.0f32; valid_vocab];
        p1_logits[0] = 0.8f32.ln();
        p1_logits[1] = 0.2f32.ln();

        let mut p2_logits = vec![-30.0f32; valid_vocab];
        p2_logits[0] = 0.0;

        let mut logits_all = Vec::with_capacity(3 * valid_vocab);
        logits_all.extend_from_slice(&p0_logits);
        logits_all.extend_from_slice(&p1_logits);
        logits_all.extend_from_slice(&p2_logits);

        let mut cand_ids = [[0u32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[-30.0f32; DFLASH_TOPK]; DFLASH_NUM_PROPOSALS];
        for s in 0..2 {
            for c in 0..DFLASH_TOPK {
                cand_ids[s][c] = c as u32;
            }
        }
        cand_logits[0][0] = 0.8f32.ln();
        cand_logits[0][1] = 0.2f32.ln();
        cand_logits[1][0] = 0.4f32.ln();
        cand_logits[1][1] = 0.6f32.ln();

        let trials = 25_000usize;
        let mut rng_block = Rng64::new(777);
        let mut rng_lc = Rng64::new(777);
        let mut acc_block = 0usize;
        let mut acc_lc = 0usize;

        for _ in 0..trials {
            let (d_b, q_b) = sample_dflash_drafts(&cand_ids, &cand_logits, 2, params, &mut rng_block);
            let (n_b, _) = block_accept(
                &d_b[..2],
                &cand_ids,
                &q_b,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng_block,
            );
            acc_block += n_b;

            let (d_l, q_l) = sample_dflash_drafts(&cand_ids, &cand_logits, 2, params, &mut rng_lc);
            let (n_l, _) = verify_speculative_leviathan_chen(
                &d_l[..2],
                &cand_ids,
                &q_l,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng_lc,
            );
            acc_lc += n_l;
        }

        let mean_block = acc_block as f64 / trials as f64;
        let mean_lc = acc_lc as f64 / trials as f64;
        assert!(
            mean_block > mean_lc + 0.10,
            "expected block_accept ({mean_block:.4}) > Leviathan-Chen ({mean_lc:.4}) + 0.10"
        );
    }

    #[test]
    fn rng_24bit_uniform_strictly_inside_open_unit_interval_and_gumbel_finite() {
        // Exhaustive boundary & extremal 32-bit patterns must NEVER yield 0.0 or 1.0.
        for bits in [
            0u32,
            1,
            0xFF,
            0x100,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FEFF,
            0xFFFF_FF00,
            u32::MAX - 1,
            u32::MAX,
        ] {
            let u = uniform_f32_from_u32(bits);
            assert!(u > 0.0, "u must be strictly > 0.0 for bits={bits:#x}, got {u}");
            assert!(u < 1.0, "u must be strictly < 1.0 for bits={bits:#x}, got {u}");
            assert!(u >= f32::MIN_POSITIVE);
            assert!(u <= 1.0 - f32::EPSILON);
            let gumbel = -(-u.ln()).ln();
            assert!(
                gumbel.is_finite(),
                "Gumbel(-ln(-ln(u))) must be finite for bits={bits:#x}, u={u}, gumbel={gumbel}"
            );
            assert!((0.0f32 * gumbel).is_finite());
        }

        // Sweep 100k draws from Rng64 verifying strict (0.0, 1.0) and finite Gumbel outputs.
        let mut rng = Rng64::new(0xDEAD_BEEF_CAFE_BABE);
        for _ in 0..100_000 {
            let u = rng.next_f32();
            assert!(u > 0.0 && u < 1.0);
            let g = rng.next_gumbel_f32();
            assert!(g.is_finite());
        }
    }

    #[test]
    fn verify_bulk_copy_stochastic_exact_distribution_and_64_token_blocks() {
        // 1. Env toggle defaults to true ON; 0/false/no/off disables.
        assert!(parse_stochastic_bulk_copy_env_str(None));
        assert!(parse_stochastic_bulk_copy_env_str(Some("1")));
        assert!(parse_stochastic_bulk_copy_env_str(Some("true")));
        assert!(!parse_stochastic_bulk_copy_env_str(Some("0")));
        assert!(!parse_stochastic_bulk_copy_env_str(Some("false")));
        assert!(!parse_stochastic_bulk_copy_env_str(Some("NO")));
        assert!(!parse_stochastic_bulk_copy_env_str(Some("off")));

        // 2. Greedy mode over a 64-token bulk-copy block (far beyond DFLASH_NUM_PROPOSALS=7):
        //    verifies full-accept, mid-block mismatch, and slot-0 mismatch identically.
        let vocab = 128usize;
        let k = 64usize;
        let drafts: Vec<u32> = (0..k).map(|i| (i % vocab) as u32).collect();
        let mut logits_all = vec![-10.0f32; (k + 1) * vocab];
        for j in 0..k {
            logits_all[j * vocab + (drafts[j] as usize)] = 8.0;
        }
        logits_all[k * vocab + 99] = 8.0; // bonus token = 99

        let greedy = SamplingParams::default();
        let mut rng = Rng64::new(101);
        assert_eq!(
            verify_bulk_copy_stochastic(&drafts, &logits_all, vocab, vocab, greedy, &mut rng),
            (64, 99)
        );
        // Force mismatch at slot 41 -> expects (41, 120).
        logits_all[41 * vocab + 120] = 12.0;
        assert_eq!(
            verify_bulk_copy_stochastic(&drafts, &logits_all, vocab, vocab, greedy, &mut rng),
            (41, 120)
        );

        // 3. Stochastic mode (temperature > 0, top_p < 1.0) on a 48-token sharp verbatim block
        //    accepts nearly all 48 tokens in one verify step!
        let k_sharp = 48usize;
        let drafts_sharp: Vec<u32> = (0..k_sharp).map(|i| (i % 32) as u32).collect();
        let mut sharp_logits = vec![-20.0f32; (k_sharp + 1) * 32];
        for j in 0..k_sharp {
            sharp_logits[j * 32 + (drafts_sharp[j] as usize)] = 10.0;
        }
        sharp_logits[k_sharp * 32 + 7] = 10.0;
        let stoch_params = SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
        };
        let (n_acc_sharp, bonus_sharp) = verify_bulk_copy_stochastic(
            &drafts_sharp,
            &sharp_logits,
            32,
            32,
            stoch_params,
            &mut rng,
        );
        assert_eq!(n_acc_sharp, k_sharp);
        assert_eq!(bonus_sharp, 7);

        // 4. Exactness proof via Monte Carlo over a 32-token bulk-copy block with non-trivial
        //    target probabilities at temperature=0.8, top_p=0.92: verify emitted distribution
        //    matches `compute_probs_top_p` within tight L1 tolerance!
        let v = 16usize;
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.92,
        };
        let mut row0 = vec![-3.0f32; v];
        row0[1] = 2.0;
        row0[4] = 1.6;
        row0[9] = 1.2;
        row0[13] = 0.9;
        let expected_p0 = compute_probs_top_p(&row0, params);

        let block_len = 32usize;
        let draft_block = vec![4u32; block_len]; // drafts token 4 at every slot
        let mut logits_mc = Vec::with_capacity((block_len + 1) * v);
        for _ in 0..=block_len {
            logits_mc.extend_from_slice(&row0);
        }

        let trials = 40_000usize;
        let mut counts = vec![0usize; v];
        let mut mc_rng = Rng64::new(2026_0419);
        for _ in 0..trials {
            let (n_acc, next_tok) = verify_bulk_copy_stochastic(
                &draft_block,
                &logits_mc,
                v,
                v,
                params,
                &mut mc_rng,
            );
            let emitted0 = if n_acc >= 1 { draft_block[0] } else { next_tok };
            counts[emitted0 as usize] += 1;
        }
        let l1: f32 = expected_p0
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(
            l1 < 0.02,
            "verify_bulk_copy_stochastic marginal L1 error too large: {l1:.4}"
        );
    }

    #[test]
    fn block_pruned_32wide_sampling_bit_exact_parity_and_topk_speed() {
        fn scalar_sparse_reference(
            logits: &[f32],
            params: SamplingParams,
            out: &mut Vec<(u32, f32)>,
        ) {
            out.clear();
            let temp = params.temperature.max(1e-5);
            let inv_t = 1.0f32 / temp;
            let margin = COLLECT_MARGIN_MULT * temp;
            let mut max_l = f32::NEG_INFINITY;
            let mut cutoff = f32::NEG_INFINITY;
            let mut prune_at = 8192usize;
            for (i, &x) in logits.iter().enumerate() {
                if x > max_l {
                    max_l = x;
                    let c = max_l - margin;
                    cutoff = if c.is_finite() { c } else { f32::NEG_INFINITY };
                    out.push((i as u32, x));
                    if out.len() >= prune_at {
                        out.retain(|&(_, l)| l >= cutoff);
                        prune_at = (out.len().saturating_mul(2)).max(8192);
                    }
                } else if x >= cutoff && x.is_finite() {
                    out.push((i as u32, x));
                }
            }
            let mut sum = 0.0f64;
            let mut write = 0usize;
            for read in 0..out.len() {
                let (idx, x) = out[read];
                let scaled = (x - max_l) * inv_t;
                if scaled > LOGIT_EXP_CUTOFF {
                    let v = scaled.exp();
                    out[write] = (idx, v);
                    write += 1;
                    sum += v as f64;
                }
            }
            out.truncate(write);
            let inv_sum = (1.0 / sum) as f32;
            for (_, p) in out.iter_mut() {
                *p *= inv_sum;
            }
            let top_p = params.top_p.clamp(0.0, 1.0);
            if top_p < 0.9999 {
                out.retain(|&(_, p)| p > 1e-7);
                out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let mut cum = 0.0f32;
                let mut keep_n = 0usize;
                for &(_, p) in out.iter() {
                    cum += p;
                    keep_n += 1;
                    if cum >= top_p {
                        break;
                    }
                }
                out.truncate(keep_n);
                let norm = 1.0 / cum.max(1e-12);
                for (_, p) in out.iter_mut() {
                    *p *= norm;
                }
            }
        }

        // Realistic 248,320-vocab distribution with peaks scattered across chunks + tail remainder.
        let vocab = 248_333usize;
        let mut rng = Rng64::new(0x57A7_A7B9);
        let mut logits = vec![-12.0f32; vocab];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = -14.0 + ((i % 97) as f32) * 0.05;
        }
        // Inject 64 high-probability peaks across the vocabulary + NaN / -inf edge lanes.
        for j in 0..64usize {
            let idx = (j * 3877 + 17) % vocab;
            logits[idx] = 6.0 + (j as f32) * 0.15;
        }
        logits[5] = f32::NAN;
        logits[65] = f32::NEG_INFINITY;
        logits[vocab - 1] = 14.25;

        for &(temp, top_p) in &[(0.7f32, 0.95f32), (1.0, 1.0), (0.3, 0.8)] {
            let params = SamplingParams {
                temperature: temp,
                top_p,
            };
            let mut fast = Vec::new();
            let mut ref_out = Vec::new();
            compute_sparse_probs_into(&logits, params, &mut fast);
            scalar_sparse_reference(&logits, params, &mut ref_out);
            assert_eq!(fast.len(), ref_out.len());
            for (a, b) in fast.iter().zip(ref_out.iter()) {
                assert_eq!(a.0, b.0);
                assert_eq!(
                    a.1.to_bits(),
                    b.1.to_bits(),
                    "32-wide NEON block-pruned sampling must be 100% bit-exact"
                );
            }
        }

        // Exact top_k_block_pruned parity against full sort.
        let k = 40usize;
        let mut topk_fast = Vec::new();
        top_k_block_pruned(&logits, k, &mut topk_fast);
        let mut topk_ref: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, x)| x.is_finite())
            .map(|(i, &x)| (i as u32, x))
            .collect();
        topk_ref.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        topk_ref.truncate(k);
        assert_eq!(topk_fast.len(), k);
        for (a, b) in topk_fast.iter().zip(topk_ref.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }

        // Verify exp_race_draw_row matches target categorical distribution accurately!
        let small_logits = [-5.0f32, 2.0, 1.5, 1.0, 0.5, -4.0, -3.0, 0.0];
        let p_ref = compute_probs_top_p(
            &small_logits,
            SamplingParams {
                temperature: 0.8,
                top_p: 0.95,
            },
        );
        let mut counts = vec![0usize; small_logits.len()];
        let trials = 30_000usize;
        for _ in 0..trials {
            let tok = exp_race_draw_row(&small_logits, 0.8, 0, 0.95, &mut rng) as usize;
            counts[tok] += 1;
        }
        let l1: f32 = p_ref
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(l1 < 0.03, "exp_race_draw_row L1 error too high: {l1:.4}");

        // Smoke timing check: 32-wide block-pruned scan skips >99% of blocks quickly.
        let t0 = std::time::Instant::now();
        let mut tmp = Vec::with_capacity(256);
        for _ in 0..10 {
            compute_sparse_probs_into(
                &logits,
                SamplingParams {
                    temperature: 0.7,
                    top_p: 0.95,
                },
                &mut tmp,
            );
        }
        assert!(
            t0.elapsed().as_secs_f64() < 5.0 && !tmp.is_empty(),
            "block-pruned scan should complete rapidly with non-empty support"
        );
    }

    #[test]
    fn known_draws_race_exact_categorical_chi_squared_and_rank_formula() {
        // 1. Env toggle defaults OFF for paired A/B testing.
        assert!(!parse_known_draws_env_str(None));
        assert!(!parse_known_draws_env_str(Some("0")));
        assert!(!parse_known_draws_env_str(Some("false")));
        assert!(parse_known_draws_env_str(Some("1")));
        assert!(parse_known_draws_env_str(Some("true")));
        assert!(parse_known_draws_env_str(Some("yes")));

        let race = KnownDrawsRace::new(0xC17A_1234_5678_9ABC);

        // 2. Determinism and strict (0, 1) / (0, inf) bounds.
        for pos in 0..64u64 {
            for tok in [0u32, 1, 7, 42, 248_044] {
                let u = race.unit_uniform(pos, tok);
                let e = race.unit_exp(pos, tok);
                assert!(u > 0.0 && u < 1.0 && u.is_finite());
                assert!(e > 0.0 && e.is_finite());
                assert_eq!(e.to_bits(), race.unit_exp(pos, tok).to_bits());
            }
        }

        // 3. Pearson chi-squared goodness-of-fit test confirming argmin_i (E_i / p_i)
        //    matches exact multinomial probabilities p_i!
        let probs = [0.05f32, 0.12, 0.23, 0.35, 0.15, 0.07, 0.03];
        let sparse: Vec<(u32, f32)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p))
            .collect();
        let trials = 50_000usize;
        let mut counts = [0usize; 7];
        for pos in 0..trials as u64 {
            let d = race.draw_from_probs(pos, &probs);
            if pos < 1000 {
                // Sparse & dense draws must be 100% identical!
                assert_eq!(d, race.draw_from_sparse(pos, &sparse));
            }
            counts[d as usize] += 1;
        }
        let chi2: f64 = probs
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| {
                let exp = (trials as f64) * (p as f64);
                let diff = (c as f64) - exp;
                (diff * diff) / exp
            })
            .sum();
        let l1: f64 = probs
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| ((p as f64) - (c as f64) / (trials as f64)).abs())
            .sum();
        // df = 6 -> critical value at alpha = 0.001 is 22.46 (mean = 6.0).
        assert!(
            chi2 < 22.46,
            "KnownDrawsRace chi-squared {chi2:.3} exceeded df=6 critical threshold 22.46 (counts={counts:?})"
        );
        assert!(
            l1 < 0.015,
            "KnownDrawsRace L1 error {l1:.5} too high (counts={counts:?})"
        );

        // 4. Verify `rank_draft_logit` exact formula: 0.81 * draft_logit - 0.59 * temp * ln(e_i).
        let r_small_e = KnownDrawsRace::rank_draft_logit(2.0, 0.8, 0.1);
        let r_large_e = KnownDrawsRace::rank_draft_logit(2.0, 0.8, 3.0);
        let expected_small = 0.81f32 * 2.0 - 0.59 * 0.8 * (0.1f64.ln() as f32);
        assert!((r_small_e - expected_small).abs() < 1e-6);
        assert!(
            r_small_e > r_large_e,
            "smaller exponential draw e_i must boost draft rank"
        );
        let r_greedy = KnownDrawsRace::rank_draft_logit(4.0, 0.0, 0.01);
        assert!((r_greedy - 0.81 * 4.0).abs() < 1e-6);
    }
}
