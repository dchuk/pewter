//! AtomicBot Muse Glimmer neural tree selector (`MUSETR01`, `selector.bin`) and
//! pruned dynamic draft vocabulary (`vocab.bin`, 70,659 base IDs + history augmentation).
//!
//! Reference layout matches `AtomicBot-ai/atomic-engine`:
//! - `selector.bin` (`MUSETR01`, 1,634 FP32 weights, 6,544 bytes):
//!   32 -> 32 (SiLU) -> 16 (SiLU) -> candidate score (`4.0 * f[0] + linear`) +
//!   pooled `[mean(16), max(16)] -> 1` miss/stop logit, driving greedy best-first
//!   7-node tree expansion (`1` anchor + `7` selected nodes = 8-position verify window).
//! - `vocab.bin` (70,659 little-endian `i32` token IDs, 282,636 bytes):
//!   pruned draft vocabulary augmented on the fly with unseen prompt/generated tokens
//!   for a ~2.7–2.86× smaller DFlash-2 draft `lm_head` while target verification stays
//!   over the full 202,048-token vocabulary (100% lossless).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// 8-byte binary header magic for `selector.bin`.
pub const MUSE_TREE_MAGIC: &[u8; 8] = b"MUSETR01";

/// Exact FP32 parameter count of the `MUSETR01` neural tree selector MLP.
pub const MUSE_TREE_WEIGHTS: usize = 1634;

/// Exact byte length of `selector.bin` (`8 + 1634 * 4 = 6544`).
pub const MUSE_TREE_FILE_BYTES: usize = 8 + MUSE_TREE_WEIGHTS * 4;

/// Number of input features per candidate in `MUSETR01`.
pub const MUSE_TREE_FEATURES: usize = 32;

/// Number of candidates scored per frontier depth in `MUSETR01`.
pub const MUSE_TREE_TOPK: usize = 16;

/// Maximum child expansion steps / frontier depth in `MUSETR01` (`0..7`).
pub const MUSE_TREE_DEPTHS: usize = 7;

/// Maximum total nodes in a `MUSETR01` tree (`1` anchor + `7` drafted nodes).
pub const MUSE_TREE_MAX_NODES: usize = 1 + MUSE_TREE_DEPTHS;

/// Default maximum number of dynamic history tokens appended beyond `vocab.bin`.
pub const DEFAULT_DRAFT_VOCAB_DYNAMIC_CAP: usize = 4096;

/// Maximum recent history window scanned for unigram/bigram context features (`f[28..32]`).
const MUSE_HISTORY_SCAN_WINDOW: usize = 512;

/// Default HuggingFace Hub cache directory name for AtomicChat's Muse Glimmer assets.
const MUSE_ASSETS_HF_REPO: &str = "models--AtomicChat--Muse-Glimmer-1.5-30B-GGUF";

// Weight offsets inside the 1,634-float `MUSETR01` parameter vector:
const W1_OFF: usize = 0; // 32 * 32 = 1024
const B1_OFF: usize = 1024; // 32
const W2_OFF: usize = 1056; // 16 * 32 = 512
const B2_OFF: usize = 1568; // 16
const W3_OFF: usize = 1584; // 16
const B3_OFF: usize = 1600; // 1
const W_MISS_OFF: usize = 1601; // 32
const B_MISS_OFF: usize = 1633; // 1

#[inline]
fn silu_f32(x: f32) -> f32 {
    if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        x * (e / (1.0 + e))
    }
}

/// Summary statistics for a 16-candidate score vector used by `distribution(...)`.
#[derive(Debug, Clone, Copy)]
struct DistStats {
    hi: f32,
    mean: f32,
    entropy: f32,
    top_gap: f32,
    std_norm: f32,
    probs: [f32; MUSE_TREE_TOPK],
}

#[inline]
fn sanitize_score(v: f32) -> f32 {
    if v.is_finite() { v } else { -1.0e9 }
}

fn compute_top_gap(x: &[f32; MUSE_TREE_TOPK]) -> f32 {
    let mut hi = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for &raw in x {
        let v = sanitize_score(raw);
        if v > hi {
            second = hi;
            hi = v;
        } else if v > second {
            second = v;
        }
    }
    if hi.is_finite() && second.is_finite() {
        (hi - second) / 6.0
    } else {
        0.0
    }
}

fn compute_dist_stats(x: &[f32; MUSE_TREE_TOPK]) -> DistStats {
    let mut hi = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    let mut clean = [0.0f32; MUSE_TREE_TOPK];
    for i in 0..MUSE_TREE_TOPK {
        let v = sanitize_score(x[i]);
        clean[i] = v;
        sum += v;
        if v > hi {
            second = hi;
            hi = v;
        } else if v > second {
            second = v;
        }
    }
    let mean = sum / (MUSE_TREE_TOPK as f32);

    let mut exps = [0.0f32; MUSE_TREE_TOPK];
    let mut exp_sum = 0.0f32;
    for i in 0..MUSE_TREE_TOPK {
        let e = ((clean[i] - hi) / 1.5).exp();
        exps[i] = e;
        exp_sum += e;
    }
    let inv_sum = if exp_sum > 0.0 && exp_sum.is_finite() {
        1.0 / exp_sum
    } else {
        1.0 / (MUSE_TREE_TOPK as f32)
    };

    let mut probs = [0.0f32; MUSE_TREE_TOPK];
    let mut entropy = 0.0f32;
    let mut var = 0.0f32;
    for i in 0..MUSE_TREE_TOPK {
        let p = exps[i] * inv_sum;
        probs[i] = p;
        entropy -= p * p.max(1e-12).ln();
        let diff = clean[i] - mean;
        var += diff * diff;
    }

    let top_gap = if hi.is_finite() && second.is_finite() {
        (hi - second) / 6.0
    } else {
        0.0
    };
    let std_norm = (var / 15.0).max(0.0).sqrt() / 6.0;

    DistStats {
        hi,
        mean,
        entropy,
        top_gap,
        std_norm,
        probs,
    }
}

#[inline]
fn fill_distribution_features(
    x: &[f32; MUSE_TREE_TOPK],
    stats: &DistStats,
    k: usize,
    out: &mut [f32],
) {
    let xk = sanitize_score(x[k]);
    out[0] = (xk - stats.hi) / 6.0;
    out[1] = if xk == stats.hi { 1.0 } else { 0.0 };
    out[2] = stats.probs[k];
    out[3] = stats.entropy;
    out[4] = stats.top_gap;
    out[5] = (stats.hi - 44.0) / 10.0;
    out[6] = (xk - stats.mean) / 7.0;
    out[7] = stats.std_norm;
}

/// Topologically-ordered tree (`n <= 8`, node `0` = anchor token) produced by
/// [`MuseNeuralTreeSelector::select_tree`].
#[derive(Debug, Clone)]
pub struct MuseSelectedTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u8>,
    pub cum_probs: Vec<f32>,
    pub step_probs: Vec<f32>,
}

impl MuseSelectedTree {
    /// Returns `(token_id, parent_index)` pairs for each tree node (`parents[0] == -1`).
    pub fn pairs(&self) -> Vec<(u32, i32)> {
        self.tokens
            .iter()
            .copied()
            .zip(self.parents.iter().copied())
            .collect()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// `MUSETR01` 1,634-parameter neural tree selector MLP (`selector.bin`).
#[derive(Debug, Clone)]
pub struct MuseNeuralTreeSelector {
    weights: Box<[f32; MUSE_TREE_WEIGHTS]>,
}

impl MuseNeuralTreeSelector {
    /// Load and validate a `MUSETR01` `selector.bin` file from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to read MUSETR01 selector '{}'", path.display()))?;
        Self::from_bytes(&bytes)
            .with_context(|| format!("Invalid MUSETR01 selector '{}'", path.display()))
    }

    /// Parse and strictly validate raw `MUSETR01` bytes (`8`-byte magic + `1634` finite LE `f32`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != MUSE_TREE_FILE_BYTES {
            bail!(
                "Invalid MUSETR01 file size: got {} bytes, expected {MUSE_TREE_FILE_BYTES}",
                bytes.len()
            );
        }
        if &bytes[..8] != MUSE_TREE_MAGIC {
            bail!("Invalid MUSETR01 magic header (expected {:?})", MUSE_TREE_MAGIC);
        }
        let mut weights = Box::new([0.0f32; MUSE_TREE_WEIGHTS]);
        for (i, chunk) in bytes[8..].chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                bail!("Non-finite weight at index {i} in MUSETR01 selector");
            }
            weights[i] = v;
        }
        Ok(Self { weights })
    }

    /// Access the raw 1,634 FP32 weights.
    #[inline]
    pub fn weights(&self) -> &[f32; MUSE_TREE_WEIGHTS] {
        &self.weights
    }

    /// Compute the exact 32 clamped input features `f[0..32]` for all 16 candidates at depth `d`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_features(
        depth: usize,
        anchor_tok: u32,
        parent_tok: u32,
        parent_cand_rank: usize,
        cand_ids: &[u32; MUSE_TREE_TOPK],
        unary_logits: &[f32; MUSE_TREE_TOPK],
        edge_scores: &[f32; MUSE_TREE_TOPK],
        prev_unary_logits: Option<&[f32; MUSE_TREE_TOPK]>,
        next_unary_logits: Option<&[f32; MUSE_TREE_TOPK]>,
        history: &[u32],
    ) -> [[f32; MUSE_TREE_FEATURES]; MUSE_TREE_TOPK] {
        let mut s = [0.0f32; MUSE_TREE_TOPK];
        let mut edge = [0.0f32; MUSE_TREE_TOPK];
        let mut max_edge = f32::NEG_INFINITY;
        for k in 0..MUSE_TREE_TOPK {
            let uk = sanitize_score(unary_logits[k]);
            let sk = sanitize_score(edge_scores[k]);
            s[k] = sk;
            let ek = sk - uk;
            edge[k] = ek;
            if ek > max_edge {
                max_edge = ek;
            }
        }
        if !max_edge.is_finite() {
            max_edge = 0.0;
        }

        let s_stats = compute_dist_stats(&s);
        let u_stats = compute_dist_stats(unary_logits);

        // f[20]: parent's unary margin at depth d-1
        let f20 = if depth > 0 {
            if let Some(u_prev) = prev_unary_logits {
                let mut hi_prev = f32::NEG_INFINITY;
                for &v in u_prev {
                    let sv = sanitize_score(v);
                    if sv > hi_prev {
                        hi_prev = sv;
                    }
                }
                let cp = parent_cand_rank.min(MUSE_TREE_TOPK - 1);
                (sanitize_score(u_prev[cp]) - hi_prev) / 6.0
            } else {
                0.0
            }
        } else {
            0.0
        };

        // f[21]: next depth's unary top_gap (0.0 at final depth d == 6)
        let f21 = if depth < MUSE_TREE_DEPTHS - 1 {
            next_unary_logits.map(compute_top_gap).unwrap_or(0.0)
        } else {
            0.0
        };

        // Recent history unigram (`np`, `nt[k]`) and bigram (`pair[k]`) counts in one linear pass.
        let hist_slice = if history.len() > MUSE_HISTORY_SCAN_WINDOW {
            &history[history.len() - MUSE_HISTORY_SCAN_WINDOW..]
        } else {
            history
        };
        let mut np = 0u32;
        let mut nt = [0u32; MUSE_TREE_TOPK];
        let mut pair = [0u32; MUSE_TREE_TOPK];
        for i in 0..hist_slice.len() {
            let h = hist_slice[i];
            if h == parent_tok {
                np += 1;
                if i + 1 < hist_slice.len() {
                    let nxt = hist_slice[i + 1];
                    for k in 0..MUSE_TREE_TOPK {
                        if cand_ids[k] == nxt {
                            pair[k] += 1;
                        }
                    }
                }
            }
            for k in 0..MUSE_TREE_TOPK {
                if cand_ids[k] == h {
                    nt[k] += 1;
                }
            }
        }

        let f18 = (depth as f32) / 6.0;
        let f19 = if depth == 0 { 1.0 } else { 0.0 };
        let f27 = if parent_tok < 256 { 1.0 } else { 0.0 };
        let f31 = (np as f32).ln_1p() / 3.0;
        let np_denom = (np as f32) + 0.5;

        let mut feats = [[0.0f32; MUSE_TREE_FEATURES]; MUSE_TREE_TOPK];
        for k in 0..MUSE_TREE_TOPK {
            let tok = cand_ids[k];
            let f = &mut feats[k];
            fill_distribution_features(&s, &s_stats, k, &mut f[0..8]);
            fill_distribution_features(unary_logits, &u_stats, k, &mut f[8..16]);
            f[16] = edge[k] / 8.0;
            f[17] = (edge[k] - max_edge) / 8.0;
            f[18] = f18;
            f[19] = f19;
            f[20] = f20;
            f[21] = f21;
            f[22] = if tok == parent_tok { 1.0 } else { 0.0 };
            f[23] = if tok == anchor_tok { 1.0 } else { 0.0 };
            f[24] = if tok >= 200_000 { 1.0 } else { 0.0 };
            f[25] = if tok < 256 { 1.0 } else { 0.0 };
            f[26] = (tok as f32).ln_1p() / 12.0;
            f[27] = f27;
            f[28] = (nt[k] as f32).ln_1p() / 3.0;
            f[29] = (pair[k] as f32).ln_1p() / 2.0;
            f[30] = (pair[k] as f32) / np_denom;
            f[31] = f31;

            for v in f.iter_mut() {
                *v = if v.is_finite() {
                    v.clamp(-5.0, 5.0)
                } else {
                    0.0
                };
            }
        }
        feats
    }

    /// Evaluate the `MUSETR01` MLP on 16 candidate feature vectors, returning `head[0..17]`
    /// where `head[0..16]` are candidate logits and `head[16]` is the pooled miss/stop logit.
    pub fn eval_candidates(
        &self,
        feats: &[[f32; MUSE_TREE_FEATURES]; MUSE_TREE_TOPK],
    ) -> [f32; MUSE_TREE_TOPK + 1] {
        let w = &self.weights;
        let w1 = &w[W1_OFF..W1_OFF + 32 * 32];
        let b1 = &w[B1_OFF..B1_OFF + 32];
        let w2 = &w[W2_OFF..W2_OFF + 16 * 32];
        let b2 = &w[B2_OFF..B2_OFF + 16];
        let w3 = &w[W3_OFF..W3_OFF + 16];
        let b3 = w[B3_OFF];
        let w_miss = &w[W_MISS_OFF..W_MISS_OFF + 32];
        let b_miss = w[B_MISS_OFF];

        let mut heads = [0.0f32; MUSE_TREE_TOPK + 1];
        let mut mean_pool = [0.0f32; 16];
        let mut max_pool = [f32::NEG_INFINITY; 16];

        for k in 0..MUSE_TREE_TOPK {
            let fk = &feats[k];

            // Layer 1: 32 -> 32, SiLU
            let mut h1 = [0.0f32; 32];
            for o in 0..32 {
                let row = &w1[o * 32..(o + 1) * 32];
                let mut acc = b1[o];
                for i in 0..32 {
                    acc = row[i].mul_add(fk[i], acc);
                }
                h1[o] = silu_f32(acc);
            }

            // Layer 2: 32 -> 16, SiLU
            let mut h2 = [0.0f32; 16];
            for o in 0..16 {
                let row = &w2[o * 32..(o + 1) * 32];
                let mut acc = b2[o];
                for i in 0..32 {
                    acc = row[i].mul_add(h1[i], acc);
                }
                let val = silu_f32(acc);
                h2[o] = val;
                mean_pool[o] += val;
                if val > max_pool[o] {
                    max_pool[o] = val;
                }
            }

            // Candidate head: 4.0 * f[0] + dot(h2, W3, b3)
            let mut cand_logit = b3;
            for o in 0..16 {
                cand_logit = h2[o].mul_add(w3[o], cand_logit);
            }
            heads[k] = 4.0 * fk[0] + cand_logit;
        }

        // Miss / Stop head on [mean_pool(16), max_pool(16)]
        let mut miss_logit = b_miss;
        for o in 0..16 {
            let mp = mean_pool[o] * (1.0 / (MUSE_TREE_TOPK as f32));
            miss_logit = mp.mul_add(w_miss[o], miss_logit);
            miss_logit = max_pool[o].mul_add(w_miss[16 + o], miss_logit);
        }
        heads[MUSE_TREE_TOPK] = miss_logit;
        heads
    }

    /// Greedy best-first 7-node expansion matching `muse_tree.cuh`:
    /// - Starts at node `0` (`anchor_tok`, `depth = 0`, `mass = 0.0`).
    /// - At each step (`0..max_steps`, `max_steps <= 7`), expands the just-selected node `par`
    ///   (if `depth[par] < eff_depth`), computes `log_softmax` over `head[0..17]` (including
    ///   the miss/stop head `head[16]`), updates the open frontier `front[step][k] = mass + log_p[k]`,
    ///   selects the global argmax across all open frontier entries, and appends the child node.
    ///
    /// `edge_bonus_fn(depth, parent_tok, cand_ids_at_depth, edge_out)` supplies the 16 pairwise
    /// CandidateSelector edge bonuses (`s[k] = u[k] + edge_out[k]`). Pass a no-op returning zeros
    /// when scoring unary logits without a `CandidateSelector`.
    #[allow(clippy::too_many_arguments)]
    pub fn select_tree<F>(
        &self,
        anchor_tok: u32,
        cand_ids: &[u32],
        cand_logits: &[f32],
        history: &[u32],
        max_depth: usize,
        max_nodes: usize,
        mut edge_bonus_fn: F,
    ) -> Result<MuseSelectedTree>
    where
        F: FnMut(usize, u32, &[u32; MUSE_TREE_TOPK], &mut [f32; MUSE_TREE_TOPK]) -> Result<()>,
    {
        let avail_depths = (cand_ids.len() / MUSE_TREE_TOPK).min(cand_logits.len() / MUSE_TREE_TOPK);
        let eff_depth = max_depth.min(MUSE_TREE_DEPTHS).min(avail_depths);
        let eff_nodes = max_nodes.clamp(1, MUSE_TREE_MAX_NODES);
        let max_steps = (eff_nodes - 1).min(MUSE_TREE_DEPTHS);

        let mut tokens = Vec::with_capacity(eff_nodes);
        let mut parents = Vec::with_capacity(eff_nodes);
        let mut depths = Vec::with_capacity(eff_nodes);
        let mut cum_probs = Vec::with_capacity(eff_nodes);
        let mut step_probs = Vec::with_capacity(eff_nodes);
        let mut cand_ranks = Vec::with_capacity(eff_nodes);

        // Node 0: anchor token
        tokens.push(anchor_tok);
        parents.push(-1);
        depths.push(0);
        cum_probs.push(1.0);
        step_probs.push(1.0);
        cand_ranks.push(0u8);

        if max_steps == 0 || eff_depth == 0 {
            return Ok(MuseSelectedTree {
                tokens,
                parents,
                depths,
                cum_probs,
                step_probs,
            });
        }

        let mut front = [[f32::NEG_INFINITY; MUSE_TREE_TOPK]; MUSE_TREE_DEPTHS];
        let mut front_step_p = [[0.0f32; MUSE_TREE_TOPK]; MUSE_TREE_DEPTHS];
        let mut front_parent = [0usize; MUSE_TREE_DEPTHS];
        let mut front_depth = [0usize; MUSE_TREE_DEPTHS];

        let mut par = 0usize;
        let mut mass = 0.0f32;

        for step in 0..max_steps {
            let d = depths[par] as usize;
            if d < eff_depth {
                let base = d * MUSE_TREE_TOPK;
                let mut cids = [0u32; MUSE_TREE_TOPK];
                let mut u = [0.0f32; MUSE_TREE_TOPK];
                cids.copy_from_slice(&cand_ids[base..base + MUSE_TREE_TOPK]);
                u.copy_from_slice(&cand_logits[base..base + MUSE_TREE_TOPK]);

                let mut edge = [0.0f32; MUSE_TREE_TOPK];
                edge_bonus_fn(d, tokens[par], &cids, &mut edge)?;
                let mut s = [0.0f32; MUSE_TREE_TOPK];
                for k in 0..MUSE_TREE_TOPK {
                    s[k] = sanitize_score(u[k]) + if edge[k].is_finite() { edge[k] } else { 0.0 };
                }

                let prev_u = if d > 0 {
                    let pbase = (d - 1) * MUSE_TREE_TOPK;
                    let mut arr = [0.0f32; MUSE_TREE_TOPK];
                    arr.copy_from_slice(&cand_logits[pbase..pbase + MUSE_TREE_TOPK]);
                    Some(arr)
                } else {
                    None
                };
                let next_u = if d + 1 < avail_depths {
                    let nbase = (d + 1) * MUSE_TREE_TOPK;
                    let mut arr = [0.0f32; MUSE_TREE_TOPK];
                    arr.copy_from_slice(&cand_logits[nbase..nbase + MUSE_TREE_TOPK]);
                    Some(arr)
                } else {
                    None
                };

                let feats = Self::compute_features(
                    d,
                    anchor_tok,
                    tokens[par],
                    cand_ranks[par] as usize,
                    &cids,
                    &u,
                    &s,
                    prev_u.as_ref(),
                    next_u.as_ref(),
                    history,
                );
                let heads = self.eval_candidates(&feats);

                // Numerically stable log_softmax over head[0..17] (includes miss/stop head[16])
                let mut max_h = f32::NEG_INFINITY;
                for &h in &heads {
                    if h.is_finite() && h > max_h {
                        max_h = h;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &h in &heads {
                    if h.is_finite() {
                        sum_exp += ((h - max_h) as f64).exp();
                    }
                }
                let lse = if sum_exp > 0.0 && sum_exp.is_finite() {
                    max_h + (sum_exp.ln() as f32)
                } else {
                    0.0
                };

                front_parent[step] = par;
                front_depth[step] = d;
                for k in 0..MUSE_TREE_TOPK {
                    // Guard against duplicate sibling tokens under the same parent
                    let dup = cids[..k].contains(&cids[k]);
                    if dup || !u[k].is_finite() || !heads[k].is_finite() {
                        front[step][k] = f32::NEG_INFINITY;
                        front_step_p[step][k] = 0.0;
                    } else {
                        let log_p = heads[k] - lse;
                        front[step][k] = mass + log_p;
                        front_step_p[step][k] = log_p.exp().clamp(0.0, 1.0);
                    }
                }
            }

            // Pick global argmax across all open frontier entries in 0..=step
            let mut best_val = f32::NEG_INFINITY;
            let mut best_s = 0usize;
            let mut best_k = 0usize;
            for s_idx in 0..=step {
                for k in 0..MUSE_TREE_TOPK {
                    let v = front[s_idx][k];
                    if v > best_val {
                        best_val = v;
                        best_s = s_idx;
                        best_k = k;
                    }
                }
            }
            if !best_val.is_finite() {
                break;
            }

            mass = best_val;
            let chosen_step_p = front_step_p[best_s][best_k];
            front[best_s][best_k] = f32::NEG_INFINITY;

            let p_node = front_parent[best_s];
            let c_depth = front_depth[best_s];
            let tok = cand_ids[c_depth * MUSE_TREE_TOPK + best_k];

            tokens.push(tok);
            parents.push(p_node as i32);
            depths.push((c_depth + 1) as u8);
            cum_probs.push(mass.exp().clamp(0.0, 1.0));
            step_probs.push(chosen_step_p);
            cand_ranks.push(best_k as u8);
            par = tokens.len() - 1;
        }

        Ok(MuseSelectedTree {
            tokens,
            parents,
            depths,
            cum_probs,
            step_probs,
        })
    }
}

// =============================================================================
// PrunedDraftVocab (`vocab.bin`, 70,659 base IDs + O(1) dynamic history tail)
// =============================================================================

/// Pruned draft vocabulary loaded from `vocab.bin` with an O(1) bitset for dynamic
/// prompt/output token augmentation (up to `base_len + max_dynamic` active rows).
#[derive(Debug, Clone)]
pub struct PrunedDraftVocab {
    active_ids: Vec<u32>,
    seen: Vec<u8>,
    base_len: usize,
    max_len: usize,
    n_vocab: usize,
    dirty: bool,
}

impl PrunedDraftVocab {
    /// Load and strictly validate `vocab.bin` against target vocabulary size `n_vocab`.
    pub fn load(path: &Path, n_vocab: usize) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("Failed to read draft vocab '{}'", path.display()))?;
        Self::from_bytes(&bytes, n_vocab)
            .with_context(|| format!("Invalid draft vocab '{}'", path.display()))
    }

    /// Parse and strictly validate raw `vocab.bin` bytes (little-endian `i32` IDs):
    /// - non-empty and length multiple of 4
    /// - every ID satisfies `0 <= id < n_vocab`
    /// - strictly no duplicate IDs
    pub fn from_bytes(bytes: &[u8], n_vocab: usize) -> Result<Self> {
        Self::from_bytes_with_cap(bytes, n_vocab, DEFAULT_DRAFT_VOCAB_DYNAMIC_CAP)
    }

    /// Parse and validate raw `vocab.bin` bytes with an explicit dynamic augmentation cap.
    pub fn from_bytes_with_cap(bytes: &[u8], n_vocab: usize, max_dynamic: usize) -> Result<Self> {
        if n_vocab == 0 {
            bail!("Target vocabulary size n_vocab must be > 0");
        }
        if bytes.is_empty() || bytes.len() % 4 != 0 {
            bail!(
                "Invalid draft vocab byte length {} (must be non-empty multiple of 4)",
                bytes.len()
            );
        }
        let n_ids = bytes.len() / 4;
        if n_ids > n_vocab {
            bail!(
                "Draft vocab contains {n_ids} entries, exceeding target vocab size {n_vocab}"
            );
        }

        let mut seen = vec![0u8; n_vocab.div_ceil(8)];
        let max_len = n_ids.saturating_add(max_dynamic).min(n_vocab);
        let mut active_ids = Vec::with_capacity(max_len);

        for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
            let raw = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if raw < 0 || (raw as usize) >= n_vocab {
                bail!(
                    "Draft vocab entry {idx} out of range: {raw} (expected 0..{n_vocab})"
                );
            }
            let id = raw as usize;
            let byte_idx = id >> 3;
            let mask = 1u8 << (id & 7);
            if (seen[byte_idx] & mask) != 0 {
                bail!("Duplicate token ID {id} in draft vocab at entry {idx}");
            }
            seen[byte_idx] |= mask;
            active_ids.push(raw as u32);
        }

        Ok(Self {
            active_ids,
            seen,
            base_len: n_ids,
            max_len,
            n_vocab,
            dirty: true,
        })
    }

    /// Construct directly from validated base token IDs (useful for unit tests).
    pub fn from_base_ids(base_ids: Vec<u32>, n_vocab: usize, max_dynamic: usize) -> Result<Self> {
        if n_vocab == 0 {
            bail!("Target vocabulary size n_vocab must be > 0");
        }
        if base_ids.is_empty() {
            bail!("Draft vocab base_ids must be non-empty");
        }
        let mut seen = vec![0u8; n_vocab.div_ceil(8)];
        for (idx, &id) in base_ids.iter().enumerate() {
            let u = id as usize;
            if u >= n_vocab {
                bail!("Draft vocab entry {idx} out of range: {id} (expected 0..{n_vocab})");
            }
            let byte_idx = u >> 3;
            let mask = 1u8 << (u & 7);
            if (seen[byte_idx] & mask) != 0 {
                bail!("Duplicate token ID {id} in draft vocab at entry {idx}");
            }
            seen[byte_idx] |= mask;
        }
        let base_len = base_ids.len();
        let max_len = base_len.saturating_add(max_dynamic).min(n_vocab);
        let mut active_ids = Vec::with_capacity(max_len);
        active_ids.extend_from_slice(&base_ids);
        Ok(Self {
            active_ids,
            seen,
            base_len,
            max_len,
            n_vocab,
            dirty: true,
        })
    }

    /// Append any unseen valid prompt/output token IDs in O(1) per token up to `max_len`.
    /// Returns the number of newly added token IDs.
    pub fn augment_from_history(&mut self, tokens: &[u32]) -> usize {
        let mut added = 0usize;
        for &tok in tokens {
            if self.active_ids.len() >= self.max_len {
                break;
            }
            let id = tok as usize;
            if id >= self.n_vocab {
                continue;
            }
            let byte_idx = id >> 3;
            let mask = 1u8 << (id & 7);
            if (self.seen[byte_idx] & mask) == 0 {
                self.seen[byte_idx] |= mask;
                self.active_ids.push(tok);
                added += 1;
            }
        }
        if added > 0 {
            self.dirty = true;
        }
        added
    }

    /// Reset dynamic history tokens back to the static `vocab.bin` base set in O(dynamic_len).
    pub fn reset(&mut self) {
        if self.active_ids.len() <= self.base_len {
            return;
        }
        for &tok in &self.active_ids[self.base_len..] {
            let id = tok as usize;
            self.seen[id >> 3] &= !(1u8 << (id & 7));
        }
        self.active_ids.truncate(self.base_len);
        self.dirty = true;
    }

    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        let u = id as usize;
        if u >= self.n_vocab {
            return false;
        }
        (self.seen[u >> 3] & (1u8 << (u & 7))) != 0
    }

    #[inline]
    pub fn active_ids(&self) -> &[u32] {
        &self.active_ids
    }

    #[inline]
    pub fn base_len(&self) -> usize {
        self.base_len
    }

    #[inline]
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    #[inline]
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }

    #[inline]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }
}

// =============================================================================
// HuggingFace Hub Cache Auto-Discovery (`muse-assets/`)
// =============================================================================

fn hf_hub_cache_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE") {
        let p = PathBuf::from(hub);
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME") {
        let p = PathBuf::from(hf_home).join("hub");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let p = PathBuf::from(home).join(".cache/huggingface/hub");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }
    roots
}

/// Auto-discover `muse-assets/` inside the standard HuggingFace Hub cache:
/// `$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub/models--AtomicChat--Muse-Glimmer-1.5-30B-GGUF/snapshots/*/muse-assets`.
pub fn resolve_default_muse_assets_dir() -> Option<PathBuf> {
    for root in hf_hub_cache_roots() {
        let snapshots = root.join(MUSE_ASSETS_HF_REPO).join("snapshots");
        let Ok(rd) = fs::read_dir(&snapshots) else {
            continue;
        };
        let mut snap_dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        snap_dirs.sort();
        snap_dirs.reverse();
        for snap in snap_dirs {
            let assets = snap.join("muse-assets");
            if assets.is_dir()
                && (assets.join("selector.bin").is_file() || assets.join("vocab.bin").is_file())
            {
                return Some(assets);
            }
        }
    }
    None
}

/// Auto-discover cached `selector.bin` inside `muse-assets/`.
pub fn resolve_default_selector_path() -> Option<PathBuf> {
    let p = resolve_default_muse_assets_dir()?.join("selector.bin");
    p.is_file().then_some(p)
}

/// Auto-discover cached `vocab.bin` inside `muse-assets/`.
pub fn resolve_default_draft_vocab_path() -> Option<PathBuf> {
    let p = resolve_default_muse_assets_dir()?.join("vocab.bin");
    p.is_file().then_some(p)
}

/// Parse an opt-in environment variable (`GLIMMER_NEURAL_SELECTOR`):
/// - Unset / `"0"` / `"false"` / `"no"` / `"off"` / `""` -> `None` (off by default)
/// - `"1"` / `"true"` / `"yes"` / `"on"` -> auto-discover `default_file` inside HF cache `muse-assets/`
/// - Any other value -> explicit file path (or directory containing `default_file`).
pub fn resolve_muse_env_asset(env_key: &str, default_file: &str) -> Option<PathBuf> {
    let raw = std::env::var(env_key).ok()?;
    parse_muse_asset_spec(&raw, default_file)
}

/// Resolve `GLIMMER_DRAFT_VOCAB` with **default-on auto-caching**:
/// - Explicit `"0"` / `"false"` / `"no"` / `"off"` -> `None` (disabled)
/// - Explicit `"1"` / `"true"` / `"yes"` / `"on"` -> auto-discover / auto-cache `vocab.bin`
/// - Explicit file or directory path -> use that path directly
/// - Unset / empty -> auto-discover cached `vocab.bin` in shared HF Hub cache (and best-effort
///   cache the 282 KB file once when online; gracefully falls back to `None` when offline).
pub fn resolve_draft_vocab_default_on(env_key: &str) -> Option<PathBuf> {
    match std::env::var(env_key) {
        Ok(raw) if !raw.trim().is_empty() => {
            let trimmed = raw.trim();
            match trimmed.to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => None,
                "1" | "true" | "yes" | "on" => crate::download::ensure_glimmer_draft_vocab_cached(),
                _ => parse_muse_asset_spec(trimmed, "vocab.bin"),
            }
        }
        _ => crate::download::ensure_glimmer_draft_vocab_cached(),
    }
}

/// Parse a CLI or env asset spec (`"0"`, `"1"`, explicit file, or directory containing `default_file`).
pub fn parse_muse_asset_spec(raw: &str, default_file: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => None,
        "1" | "true" | "yes" | "on" => {
            let p = resolve_default_muse_assets_dir()?.join(default_file);
            p.is_file().then_some(p)
        }
        _ => {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                Some(p.join(default_file))
            } else {
                Some(p)
            }
        }
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_selector_bytes(weights: &[f32; MUSE_TREE_WEIGHTS]) -> Vec<u8> {
        let mut out = Vec::with_capacity(MUSE_TREE_FILE_BYTES);
        out.extend_from_slice(MUSE_TREE_MAGIC);
        for &w in weights {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn musetr01_parsing_and_validation() {
        let mut w = [0.0f32; MUSE_TREE_WEIGHTS];
        w[0] = 0.25;
        w[B3_OFF] = -0.5;
        w[B_MISS_OFF] = 1.25;
        let bytes = make_selector_bytes(&w);
        assert_eq!(bytes.len(), 6544);

        let sel = MuseNeuralTreeSelector::from_bytes(&bytes).expect("valid MUSETR01");
        assert_eq!(sel.weights()[0], 0.25);
        assert_eq!(sel.weights()[B3_OFF], -0.5);
        assert_eq!(sel.weights()[B_MISS_OFF], 1.25);

        // Bad magic
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(MuseNeuralTreeSelector::from_bytes(&bad_magic).is_err());

        // Bad length
        assert!(MuseNeuralTreeSelector::from_bytes(&bytes[..bytes.len() - 4]).is_err());

        // NaN weight rejected
        let mut w_nan = w;
        w_nan[123] = f32::NAN;
        assert!(MuseNeuralTreeSelector::from_bytes(&make_selector_bytes(&w_nan)).is_err());

        // Inf weight rejected
        let mut w_inf = w;
        w_inf[B_MISS_OFF] = f32::INFINITY;
        assert!(MuseNeuralTreeSelector::from_bytes(&make_selector_bytes(&w_inf)).is_err());
    }

    #[test]
    fn feature_computation_exact_values_and_clamping() {
        let mut cids = [0u32; MUSE_TREE_TOPK];
        let mut u = [0.0f32; MUSE_TREE_TOPK];
        let mut s = [0.0f32; MUSE_TREE_TOPK];
        for k in 0..MUSE_TREE_TOPK {
            cids[k] = 1000 + k as u32;
            u[k] = 44.0 - (k as f32) * 1.5;
            s[k] = u[k] + if k == 0 { 4.0 } else { 0.0 };
        }
        cids[1] = 42; // byte token (< 256) and parent_tok
        cids[2] = 200_008; // special token (>= 200_000)
        cids[3] = 777; // anchor_tok

        let prev_u = [50.0, 44.0, 40.0, 39.0, 38.0, 37.0, 36.0, 35.0, 34.0, 33.0, 32.0, 31.0, 30.0, 29.0, 28.0, 27.0];
        let next_u = [48.0, 42.0, 36.0, 35.0, 34.0, 33.0, 32.0, 31.0, 30.0, 29.0, 28.0, 27.0, 26.0, 25.0, 24.0, 23.0];
        let history = [777u32, 42, 1000, 42, 1000, 1000, 42]; // np(42)=3, nt(1000)=3, pair(42,1000)=2

        let feats = MuseNeuralTreeSelector::compute_features(
            2,
            777,
            42,
            1, // parent had rank 1 in prev_u -> 44.0 - 50.0 = -6.0 -> -1.0
            &cids,
            &u,
            &s,
            Some(&prev_u),
            Some(&next_u),
            &history,
        );

        // Candidate 0 is argmax of s (`48.0`) and u (`44.0`)
        assert!((feats[0][0] - 0.0).abs() < 1e-6);
        assert_eq!(feats[0][1], 1.0);
        assert!((feats[0][5] - (48.0 - 44.0) / 10.0).abs() < 1e-6);
        assert!((feats[0][8] - 0.0).abs() < 1e-6);
        assert_eq!(feats[0][9], 1.0);
        assert!((feats[0][16] - 0.5).abs() < 1e-6); // edge 4.0 / 8.0
        assert!((feats[0][17] - 0.0).abs() < 1e-6); // edge - max_edge
        assert!((feats[0][18] - 2.0 / 6.0).abs() < 1e-6);
        assert_eq!(feats[0][19], 0.0);
        assert!((feats[0][20] - (-1.0)).abs() < 1e-6);
        assert!((feats[0][21] - 1.0).abs() < 1e-6); // (48 - 42) / 6 = 1.0
        assert_eq!(feats[0][22], 0.0);
        assert_eq!(feats[0][23], 0.0);
        assert_eq!(feats[0][24], 0.0);
        assert_eq!(feats[0][25], 0.0);
        assert!((feats[0][26] - (1000.0f32).ln_1p() / 12.0).abs() < 1e-6);
        assert_eq!(feats[0][27], 1.0); // parent_tok = 42 < 256
        assert!((feats[0][28] - (3.0f32).ln_1p() / 3.0).abs() < 1e-6);
        assert!((feats[0][29] - (2.0f32).ln_1p() / 2.0).abs() < 1e-6);
        assert!((feats[0][30] - (2.0 / 3.5)).abs() < 1e-6);
        assert!((feats[0][31] - (3.0f32).ln_1p() / 3.0).abs() < 1e-6);

        // Candidate flags
        assert_eq!(feats[1][22], 1.0); // token == parent_tok
        assert_eq!(feats[1][25], 1.0); // token < 256
        assert_eq!(feats[2][24], 1.0); // token >= 200_000
        assert_eq!(feats[3][23], 1.0); // token == anchor_tok

        // Clamping check on extreme logits
        let mut extreme = [0.0f32; MUSE_TREE_TOPK];
        extreme[0] = 1000.0;
        let clamped = MuseNeuralTreeSelector::compute_features(
            0,
            1,
            1,
            0,
            &cids,
            &extreme,
            &extreme,
            None,
            None,
            &[],
        );
        for row in &clamped {
            for &v in row {
                assert!((-5.0..=5.0).contains(&v), "feature {v} out of [-5, 5]");
            }
        }
    }

    #[test]
    fn mlp_forward_and_tree_selection_invariants() {
        // Zero-weight MLP: head[k] = 4.0 * f[0], head[16] = b_miss.
        let mut w = [0.0f32; MUSE_TREE_WEIGHTS];
        w[B_MISS_OFF] = -2.0; // low miss logit -> high continuation mass
        let sel = MuseNeuralTreeSelector::from_bytes(&make_selector_bytes(&w)).unwrap();

        let mut cand_ids = vec![0u32; MUSE_TREE_DEPTHS * MUSE_TREE_TOPK];
        let mut cand_logits = vec![0.0f32; MUSE_TREE_DEPTHS * MUSE_TREE_TOPK];
        for d in 0..MUSE_TREE_DEPTHS {
            for k in 0..MUSE_TREE_TOPK {
                cand_ids[d * MUSE_TREE_TOPK + k] = (d as u32 + 1) * 100 + k as u32;
                // Depth 0 has two nearly-tied candidates (0 and 1), deeper depths are confident
                cand_logits[d * MUSE_TREE_TOPK + k] = if d == 0 && k == 1 {
                    44.9
                } else {
                    45.0 - (k as f32) * 3.0
                };
            }
        }

        let tree = sel
            .select_tree(
                999,
                &cand_ids,
                &cand_logits,
                &[10, 20, 999],
                MUSE_TREE_DEPTHS,
                MUSE_TREE_MAX_NODES,
                |_d, _par, _cids, edge| {
                    edge.fill(0.0);
                    Ok(())
                },
            )
            .expect("select_tree");

        assert_eq!(tree.len(), MUSE_TREE_MAX_NODES);
        assert_eq!(tree.tokens[0], 999);
        assert_eq!(tree.parents[0], -1);
        assert_eq!(tree.depths[0], 0);

        // Verify strict tree topological invariants and no duplicate siblings
        for i in 1..tree.len() {
            let p = tree.parents[i];
            assert!(p >= 0 && (p as usize) < i, "parent {p} not < node {i}");
            assert_eq!(tree.depths[i], tree.depths[p as usize] + 1);
            assert!(tree.depths[i] as usize <= MUSE_TREE_DEPTHS);
            assert!(tree.cum_probs[i] > 0.0 && tree.cum_probs[i] <= 1.0);
            assert!(tree.step_probs[i] > 0.0 && tree.step_probs[i] <= 1.0);
            for j in 1..i {
                if tree.parents[j] == p {
                    assert_ne!(tree.tokens[j], tree.tokens[i], "duplicate sibling");
                }
            }
        }
        // Depth-0 near-tie (45.0 vs 44.9) should cause a branch under root 0!
        let root_children: Vec<u32> = (1..tree.len())
            .filter(|&i| tree.parents[i] == 0)
            .map(|i| tree.tokens[i])
            .collect();
        assert!(
            root_children.contains(&100) && root_children.contains(&101),
            "expected branching on root near-tie, got root_children={root_children:?}"
        );
    }

    #[test]
    fn pruned_draft_vocab_validation_and_augmentation() {
        let mut raw = Vec::new();
        for id in [0i32, 5, 10, 42, 99] {
            raw.extend_from_slice(&id.to_le_bytes());
        }
        let mut dv = PrunedDraftVocab::from_bytes_with_cap(&raw, 1000, 3).expect("valid vocab");
        assert_eq!(dv.base_len(), 5);
        assert_eq!(dv.active_ids(), &[0, 5, 10, 42, 99]);
        assert!(dv.contains(42));
        assert!(!dv.contains(77));
        assert!(dv.is_dirty());
        dv.clear_dirty();

        // Augment with duplicates, out-of-range, and new tokens up to dynamic cap (+3 -> max 8)
        let added = dv.augment_from_history(&[5, 77, 77, 1000, 88, 99, 123, 456]);
        assert_eq!(added, 3);
        assert_eq!(dv.active_ids(), &[0, 5, 10, 42, 99, 77, 88, 123]);
        assert!(dv.contains(77));
        assert!(dv.contains(123));
        assert!(!dv.contains(456)); // capped at +3
        assert!(dv.is_dirty());

        // Reset restores base set cleanly
        dv.reset();
        assert_eq!(dv.active_ids(), &[0, 5, 10, 42, 99]);
        assert!(!dv.contains(77));
        assert!(dv.contains(42));

        // Validation failure cases
        assert!(PrunedDraftVocab::from_bytes(&[], 1000).is_err());
        assert!(PrunedDraftVocab::from_bytes(&[1, 2, 3], 1000).is_err());
        // Negative ID
        assert!(PrunedDraftVocab::from_bytes(&(-1i32).to_le_bytes(), 1000).is_err());
        // Out of range ID
        assert!(PrunedDraftVocab::from_bytes(&(1000i32).to_le_bytes(), 1000).is_err());
        // Duplicate ID
        let mut dup = Vec::new();
        dup.extend_from_slice(&7i32.to_le_bytes());
        dup.extend_from_slice(&7i32.to_le_bytes());
        assert!(PrunedDraftVocab::from_bytes(&dup, 1000).is_err());
    }

    #[test]
    fn cached_muse_assets_smoke_test() {
        let Some(assets_dir) = resolve_default_muse_assets_dir() else {
            return;
        };
        let sel_path = assets_dir.join("selector.bin");
        if sel_path.is_file() {
            let sel = MuseNeuralTreeSelector::load(&sel_path)
                .expect("load cached MUSETR01 selector.bin");
            let mut cids = vec![0u32; MUSE_TREE_DEPTHS * MUSE_TREE_TOPK];
            let mut logits = vec![0.0f32; MUSE_TREE_DEPTHS * MUSE_TREE_TOPK];
            for d in 0..MUSE_TREE_DEPTHS {
                for k in 0..MUSE_TREE_TOPK {
                    cids[d * MUSE_TREE_TOPK + k] = (d as u32) * 32 + k as u32 + 100;
                    logits[d * MUSE_TREE_TOPK + k] = 46.0 - (k as f32) * 1.2 - (d as f32) * 0.4;
                }
            }
            let tree = sel
                .select_tree(
                    500,
                    &cids,
                    &logits,
                    &[10, 20, 500],
                    MUSE_TREE_DEPTHS,
                    MUSE_TREE_MAX_NODES,
                    |_d, _par, _c, edge| {
                        edge[0] = 1.5;
                        Ok(())
                    },
                )
                .expect("select_tree with real selector.bin");
            assert_eq!(tree.len(), MUSE_TREE_MAX_NODES);
            assert_eq!(tree.tokens[0], 500);
            assert_eq!(tree.parents[0], -1);
            for i in 1..tree.len() {
                assert!(tree.parents[i] >= 0 && (tree.parents[i] as usize) < i);
                assert_eq!(tree.depths[i], tree.depths[tree.parents[i] as usize] + 1);
            }
        }

        let vocab_path = assets_dir.join("vocab.bin");
        if vocab_path.is_file() {
            let mut dv = PrunedDraftVocab::load(&vocab_path, 202_048)
                .expect("load cached vocab.bin");
            assert_eq!(dv.base_len(), 70_659);
            assert!(dv.contains(0));
            assert!(dv.contains(200_000));
            assert!(dv.contains(200_008));
            assert!(dv.contains(201_818));
            // Find an unseen ID and verify O(1) augmentation + reset
            if let Some(unseen) = (0u32..202_048).find(|&id| !dv.contains(id)) {
                assert_eq!(dv.augment_from_history(&[unseen, unseen]), 1);
                assert_eq!(dv.active_ids().len(), 70_660);
                assert!(dv.contains(unseen));
                dv.reset();
                assert_eq!(dv.active_ids().len(), 70_659);
                assert!(!dv.contains(unseen));
            }
        }
    }
}
