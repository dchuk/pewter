//! Coalesced Split-Plane SoA `S3_G128` (`3.25 bpw`, FWHT-128 + 3-Step OLS L2-optimal 3-bit)
//! packer, zero-copy `.pewters3` disk cache, and Apple Metal 4.0 / 3.1 compute dispatch +
//! opt-in 1-bit `hi_plane` XNOR-popcount + Moving Markov EMA + Stage-2b exact `|h|` MLP cascade.
//!
//! # Format (`S3_G128`, `G = 128`, `52 B / 128 weights = 3.25 bpw`)
//! Each 128-weight block of each row `W[m, 0..K]` (`K % 128 == 0`) is rotated by the normalized
//! 128-point Walsh-Hadamard transform (`H_128`, orthogonal involution `H_128^2 = I`), quantized to
//! 3-bit affine codes `q in 0..=7` via Gaussian Lloyd-Max init + 3-step OLS refinement, and stored
//! in three coalesced Structure-of-Arrays (SoA) planes:
//! - `lo_plane`: `8 x u32` (`32 B`) per 128-group (16 weights/`u32`, 2 bits/weight, LSB-first)
//! - `hi_plane`: `4 x u32` (`16 B`) per 128-group (32 weights/`u32`, 1 MSB bit/weight, LSB-first)
//! - `sz_plane`: `1 x u32` (` 4 B`) per 128-group (`half2(scale, zero)`)

use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use memmap2::{Mmap, MmapOptions};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::gguf::{GgufFile, dequant_row_f32};
use crate::metal::{MetalContext, MtlBuffer};

// =============================================================================
// Public Constants & Environment Configuration
// =============================================================================

/// Number of weights per `S3_G128` quantization group (matches FWHT-128 block size).
pub const S3_GROUP_SIZE: usize = 128;

/// `u32` words per 128-weight group in `lo_plane` (`8 * 4 = 32 B`, 16 x 2-bit codes per `u32`).
pub const S3_LO_U32_PER_GROUP: usize = 8;

/// `u32` words per 128-weight group in `hi_plane` (`4 * 4 = 16 B`, 32 x 1-bit MSB codes per `u32`).
pub const S3_HI_U32_PER_GROUP: usize = 4;

/// `u32` words per 128-weight group in `sz_plane` (`1 * 4 = 4 B`, packed `half2(scale, zero)`).
pub const S3_SZ_U32_PER_GROUP: usize = 1;

/// Total serialized bytes per 128-weight `S3_G128` group (`32 + 16 + 4 = 52 B = 3.25 bpw`).
pub const S3_BYTES_PER_GROUP: usize = 52;

/// `.pewters3` disk cache header magic (`"PEWTRS3\0"`).
pub const S3_CACHE_MAGIC: &[u8; 8] = b"PEWTRS3\0";

/// `.pewters3` disk cache format version.
pub const S3_CACHE_VERSION: u32 = 1;

/// Embedded Metal shader source (`shaders/s3_gemv.metal`).
pub const S3_SHADER_SOURCE: &str = include_str!("../shaders/s3_gemv.metal");

const S3_HEADER_BYTES: usize = 64;
const S3_PLANE_ALIGN: usize = 64;
const S3_PAGE_ALIGN: usize = 16384; // Apple Silicon OS page size for zero-copy mmap
const S3_FLAG_HAS_CASCADE: u32 = 1 << 0;

/// Returns `true` when `GLIMMER_S3_PACK=1|true|on|yes` is set in the environment.
pub fn s3_pack_enabled_from_env() -> bool {
    std::env::var("GLIMMER_S3_PACK")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

/// Configuration for the opt-in 1-bit `hi_plane` Moving Markov EMA + Stage-2b exact `|h|`
/// MLP activation cascade (`GLIMMER_CASCADE_PCT=30..100`, default `100` = exact dense).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeConfig {
    /// Final Stage-2b active neuron percentage for `down_proj` (`30..=100`; `100` = exact dense).
    pub cascade_pct: u32,
    /// Stage-1 candidate neuron percentage passed from 1-bit `hi_plane` screen to exact `gate+up`
    /// (`cascade_pct..=100`).
    pub k1_pct: u32,
    /// Moving Markov EMA decay factor on previous neuron scores (default `0.70`).
    pub ema_decay: f32,
    /// Blend weight of EMA vs instantaneous score in Stage-1 ranking (default `0.20`).
    pub ema_blend: f32,
    /// Whether Stage-1 1-bit popcount screens both `gate_hi` and `up_hi` (default `true`).
    pub use_up_screen: bool,
    /// Whether Stage-1 and Stage-2b weight neuron scores by `||W_down[:, i]||_2` (default `true`).
    pub use_down_norm: bool,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self::from_pct(100)
    }
}

impl CascadeConfig {
    /// Build a `CascadeConfig` from `cascade_pct` (`30..=100`, `100` = exact dense).
    pub fn from_pct(pct: u32) -> Self {
        let clamped = pct.clamp(30, 100);
        let k1_pct = if clamped >= 100 {
            100
        } else {
            ((clamped * 145) / 100).max(clamped + 10).min(100)
        };
        Self {
            cascade_pct: clamped,
            k1_pct,
            ema_decay: 0.70,
            ema_blend: 0.20,
            use_up_screen: true,
            use_down_norm: true,
        }
    }

    /// Parse `CascadeConfig` from `GLIMMER_CASCADE_PCT` (default `100` = exact dense) and optional
    /// tuning overrides (`GLIMMER_CASCADE_K1_PCT`, `GLIMMER_CASCADE_EMA_DECAY`, `GLIMMER_CASCADE_EMA_BLEND`).
    pub fn from_env() -> Self {
        let pct = std::env::var("GLIMMER_CASCADE_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(100);
        let mut cfg = Self::from_pct(pct);
        if let Ok(v) = std::env::var("GLIMMER_CASCADE_K1_PCT")
            && let Ok(k1) = v.trim().parse::<u32>()
        {
            cfg.k1_pct = k1.clamp(cfg.cascade_pct, 100);
        }
        if let Ok(v) = std::env::var("GLIMMER_CASCADE_EMA_DECAY")
            && let Ok(d) = v.trim().parse::<f32>()
            && d.is_finite()
        {
            cfg.ema_decay = d.clamp(0.0, 0.99);
        }
        if let Ok(v) = std::env::var("GLIMMER_CASCADE_EMA_BLEND")
            && let Ok(b) = v.trim().parse::<f32>()
            && b.is_finite()
        {
            cfg.ema_blend = b.clamp(0.0, 1.0);
        }
        cfg
    }

    /// Returns `true` when sparse MLP activation cascade is enabled (`cascade_pct < 100`).
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.cascade_pct < 100
    }

    /// Stage-1 candidate neuron count `K1` for intermediate dimension `inter`.
    #[inline]
    pub fn k1_for(&self, inter: usize) -> usize {
        if inter == 0 {
            return 0;
        }
        ((inter * self.k1_pct as usize).div_ceil(100)).clamp(1, inter)
    }

    /// Stage-2b active neuron count `K2` for intermediate dimension `inter`.
    #[inline]
    pub fn k2_for(&self, inter: usize) -> usize {
        if inter == 0 {
            return 0;
        }
        let k1 = self.k1_for(inter);
        ((inter * self.cascade_pct as usize).div_ceil(100)).clamp(1, k1)
    }
}

/// Convenience helper matching [`CascadeConfig::from_env`].
pub fn cascade_config_from_env() -> CascadeConfig {
    CascadeConfig::from_env()
}

// =============================================================================
// Metal Parameter Structs (verbatim layout match to shaders/s3_gemv.metal)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3FwhtParams {
    b: u32,
    k: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3GemvParams {
    m: u32,
    k: u32,
    b: u32,
    add_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3QuantX1BitParams {
    k: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3Hi1ScreenParams {
    m: u32,
    k: u32,
    k1: u32,
    reset_ema: u32,
    ema_decay: f32,
    ema_blend: f32,
    has_up: u32,
    has_dnorm: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3TopKParams {
    total_n: u32,
    k_out: u32,
    mode: u32,
    has_dnorm: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3SparseGuParams {
    m: u32,
    k: u32,
    k1: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct S3SparseDownParams {
    h: u32,
    i: u32,
    k2: u32,
    add_mode: u32,
}

// =============================================================================
// 1. CPU FWHT-128 & 3-Step OLS L2-Optimal S3_G128 Quantizer / Packer
// =============================================================================

/// Normalized 128-point Fast Walsh-Hadamard Transform (`H_128`), applied in-place to every
/// contiguous 128-element block of `x`.
///
/// `H_128` is symmetric and orthogonal (`H_128 * H_128 = I_128`), so applying it twice recovers
/// `x` and rotating both `W` rows and `X` vectors preserves exact inner products `W @ X^T`.
pub fn fwht128_cpu_inplace(x: &mut [f32]) {
    assert!(
        x.len().is_multiple_of(S3_GROUP_SIZE),
        "fwht128_cpu_inplace requires len ({}) % 128 == 0",
        x.len()
    );
    const INV_SQRT_128: f32 = std::f32::consts::FRAC_1_SQRT_2 * 0.125;

    for blk in x.chunks_exact_mut(S3_GROUP_SIZE) {
        let mut h = 1usize;
        while h < S3_GROUP_SIZE {
            let step = h << 1;
            let mut i = 0usize;
            while i < S3_GROUP_SIZE {
                for j in i..i + h {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in blk.iter_mut() {
            *v *= INV_SQRT_128;
        }
    }
}

/// Pack a single row `row_f32[0..K]` (`K % 128 == 0`) into coalesced split-plane SoA `S3_G128`.
///
/// For each 128-element block:
/// 1. Applies normalized FWHT-128.
/// 2. Initializes 8-level Gaussian Lloyd-Max step `sc = min(0.586 * std, (vmax - vmin) / 7.0)`.
/// 3. Runs **3-step OLS refinement** to exact L2 minimum for `w_rot ~= scale * q + zero`, `q in 0..7`.
/// 4. Snaps `(scale, zero)` to FP16 `half2` and assigns final 3-bit codes against the exact FP16
///    parameters, packing 2-bit `lo` (`8 u32/group`), 1-bit `hi` (`4 u32/group`), and `sz` (`1 u32/group`).
///
/// Returns `(hi_scale, row_l2_norm)`:
/// - `hi_scale`: L2-optimal 1-bit `hi_plane` projection amplitude `(1/K) * sum_j w_rot[j] * (2*hi[j] - 1)`
/// - `row_l2_norm`: exact Euclidean norm `||row_f32||_2`
pub fn pack_row_s3_g128_soa(
    row_f32: &[f32],
    lo_out: &mut [u32],
    hi_out: &mut [u32],
    sz_out: &mut [u32],
) -> (f32, f32) {
    let k = row_f32.len();
    assert!(
        k > 0 && k.is_multiple_of(S3_GROUP_SIZE),
        "pack_row_s3_g128_soa requires K ({k}) > 0 and K % 128 == 0"
    );
    let n_groups = k / S3_GROUP_SIZE;
    assert_eq!(lo_out.len(), n_groups * S3_LO_U32_PER_GROUP);
    assert_eq!(hi_out.len(), n_groups * S3_HI_U32_PER_GROUP);
    assert_eq!(sz_out.len(), n_groups * S3_SZ_U32_PER_GROUP);

    let mut blk = [0.0f32; S3_GROUP_SIZE];
    let mut qs = [0u8; S3_GROUP_SIZE];
    let mut hi_dot_sum = 0.0f64;
    let mut norm_sq_sum = 0.0f64;

    for g in 0..n_groups {
        let src = &row_f32[g * S3_GROUP_SIZE..(g + 1) * S3_GROUP_SIZE];
        blk.copy_from_slice(src);
        for &w in src {
            norm_sq_sum += (w as f64) * (w as f64);
        }

        // 1. Normalized FWHT-128 rotation
        fwht128_cpu_inplace(&mut blk);

        // 2. Statistics & 8-level Gaussian Lloyd-Max initialization
        let mut sum = 0.0f64;
        let mut vmin = f32::INFINITY;
        let mut vmax = f32::NEG_INFINITY;
        for &w in &blk {
            sum += w as f64;
            if w < vmin {
                vmin = w;
            }
            if w > vmax {
                vmax = w;
            }
        }
        let mean = (sum / (S3_GROUP_SIZE as f64)) as f32;
        let range = vmax - vmin;

        let (sc_f16, zp_f16) = if !range.is_finite() || range <= 1e-12 {
            qs.fill(0);
            (f16::from_f32(0.0), f16::from_f32(if mean.is_finite() { mean } else { 0.0 }))
        } else {
            let mut var = 0.0f64;
            for &w in &blk {
                let d = (w - mean) as f64;
                var += d * d;
            }
            let std = (var / (S3_GROUP_SIZE as f64)).sqrt() as f32;
            let mut sc = (0.586 * std).min(range / 7.0);
            if sc <= 1e-12 {
                sc = range / 7.0;
            }
            let mut zp = mean - 3.5 * sc;

            // 3. 3-step Ordinary Least Squares (OLS) refinement to exact L2 minimum
            const N: f64 = S3_GROUP_SIZE as f64;
            for _step in 0..3 {
                let inv_sc = if sc > 1e-12 { 1.0 / sc } else { 0.0 };
                let mut sum_q = 0.0f64;
                let mut sum_qq = 0.0f64;
                let mut sum_w = 0.0f64;
                let mut sum_qw = 0.0f64;
                for i in 0..S3_GROUP_SIZE {
                    let w = blk[i];
                    let q = ((w - zp) * inv_sc).round().clamp(0.0, 7.0) as u8;
                    qs[i] = q;
                    let qf = q as f64;
                    let wf = w as f64;
                    sum_q += qf;
                    sum_qq += qf * qf;
                    sum_w += wf;
                    sum_qw += qf * wf;
                }
                let det = N * sum_qq - sum_q * sum_q;
                if det > 1e-12 {
                    let new_sc = (N * sum_qw - sum_q * sum_w) / det;
                    let new_zp = (sum_w - new_sc * sum_q) / N;
                    if new_sc.is_finite() && new_zp.is_finite() && new_sc > 0.0 {
                        sc = new_sc as f32;
                        zp = new_zp as f32;
                    }
                }
            }

            // 4. Snap (scale, zero) to FP16 and re-assign final 3-bit codes against exact FP16 params
            let sc_h = f16::from_f32(sc);
            let zp_h = f16::from_f32(zp);
            let sc_q = sc_h.to_f32();
            let zp_q = zp_h.to_f32();
            let inv_sc_q = if sc_q > 1e-12 { 1.0 / sc_q } else { 0.0 };
            for i in 0..S3_GROUP_SIZE {
                qs[i] = ((blk[i] - zp_q) * inv_sc_q).round().clamp(0.0, 7.0) as u8;
            }
            (sc_h, zp_h)
        };

        // Pack half2(scale, zero) -> u32
        sz_out[g] = (sc_f16.to_bits() as u32) | ((zp_f16.to_bits() as u32) << 16);

        // Pack 2-bit lo plane (8 x u32, 16 weights per u32, LSB-first)
        let lo_g = &mut lo_out[g * S3_LO_U32_PER_GROUP..(g + 1) * S3_LO_U32_PER_GROUP];
        for w_idx in 0..S3_LO_U32_PER_GROUP {
            let base = w_idx * 16;
            let mut word = 0u32;
            for j in 0..16 {
                word |= ((qs[base + j] & 3) as u32) << (j * 2);
            }
            lo_g[w_idx] = word;
        }

        // Pack 1-bit hi MSB plane (4 x u32, 32 weights per u32, LSB-first) & accumulate 1-bit scale
        let hi_g = &mut hi_out[g * S3_HI_U32_PER_GROUP..(g + 1) * S3_HI_U32_PER_GROUP];
        for w_idx in 0..S3_HI_U32_PER_GROUP {
            let base = w_idx * 32;
            let mut word = 0u32;
            for j in 0..32 {
                let bit = (qs[base + j] >> 2) & 1;
                word |= (bit as u32) << j;
                let sgn = if bit != 0 { 1.0f64 } else { -1.0f64 };
                hi_dot_sum += (blk[base + j] as f64) * sgn;
            }
            hi_g[w_idx] = word;
        }
    }

    let hi_scale = (hi_dot_sum / (k as f64)) as f32;
    let row_l2_norm = norm_sq_sum.sqrt() as f32;
    (hi_scale, row_l2_norm)
}

/// Exact CPU dequantizer for one `S3_G128` row (`lo`, `hi`, `sz` -> dequantized `f32` in original
/// unrotated space via inverse FWHT-128).
pub fn unpack_row_s3_g128_soa(lo: &[u32], hi: &[u32], sz: &[u32], out_f32: &mut [f32]) {
    let k = out_f32.len();
    assert!(
        k > 0 && k.is_multiple_of(S3_GROUP_SIZE),
        "unpack_row_s3_g128_soa requires K ({k}) > 0 and K % 128 == 0"
    );
    let n_groups = k / S3_GROUP_SIZE;
    assert_eq!(lo.len(), n_groups * S3_LO_U32_PER_GROUP);
    assert_eq!(hi.len(), n_groups * S3_HI_U32_PER_GROUP);
    assert_eq!(sz.len(), n_groups * S3_SZ_U32_PER_GROUP);

    for g in 0..n_groups {
        let packed_sz = sz[g];
        let sc = f16::from_bits((packed_sz & 0xFFFF) as u16).to_f32();
        let zp = f16::from_bits((packed_sz >> 16) as u16).to_f32();
        let dst = &mut out_f32[g * S3_GROUP_SIZE..(g + 1) * S3_GROUP_SIZE];

        for j in 0..S3_GROUP_SIZE {
            let lo_w = lo[g * S3_LO_U32_PER_GROUP + (j >> 4)];
            let hi_w = hi[g * S3_HI_U32_PER_GROUP + (j >> 5)];
            let q_lo = (lo_w >> ((j & 15) * 2)) & 3;
            let q_hi = (hi_w >> (j & 31)) & 1;
            let q = q_lo | (q_hi << 2);
            dst[j] = sc * (q as f32) + zp;
        }
    }

    // Apply H_128 again (involution) to recover unrotated weights.
    fwht128_cpu_inplace(out_f32);
}

/// Host-side packed `S3_G128` matrix plus per-row 1-bit `hi_plane` scale and L2 norm metadata.
#[derive(Debug, Clone)]
pub struct PackedS3MatrixHost {
    pub rows: usize,
    pub cols: usize,
    pub lo: Vec<u32>,
    pub hi: Vec<u32>,
    pub sz: Vec<u32>,
    /// Per-row L2-optimal 1-bit `hi_plane` projection amplitude `[rows]`.
    pub hi_scale: Vec<f32>,
    /// Per-row exact Euclidean norm `[rows]` (for transposed `down_proj`, this is `down_col_norm[0..I]`).
    pub row_l2_norm: Vec<f32>,
}

impl PackedS3MatrixHost {
    #[inline]
    pub fn n_groups(&self) -> usize {
        self.cols / S3_GROUP_SIZE
    }

    #[inline]
    pub fn lo_bytes(&self) -> usize {
        self.lo.len() * 4
    }

    #[inline]
    pub fn hi_bytes(&self) -> usize {
        self.hi.len() * 4
    }

    #[inline]
    pub fn sz_bytes(&self) -> usize {
        self.sz.len() * 4
    }

    #[inline]
    pub fn total_weight_bytes(&self) -> usize {
        self.lo_bytes() + self.hi_bytes() + self.sz_bytes()
    }
}

/// Parallel Rayon packer for a dense row-major FP32 matrix `W[rows, cols]` (`cols % 128 == 0`).
pub fn pack_matrix_s3_g128(weights_f32: &[f32], rows: usize, cols: usize) -> Result<PackedS3MatrixHost> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(S3_GROUP_SIZE) {
        bail!("pack_matrix_s3_g128 invalid shape [{rows}, {cols}] (cols must be > 0 and % 128 == 0)");
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow!("pack_matrix_s3_g128 shape overflow [{rows}, {cols}]"))?;
    if weights_f32.len() != expected {
        bail!(
            "pack_matrix_s3_g128 slice len {} != rows*cols ({expected})",
            weights_f32.len()
        );
    }

    let n_groups = cols / S3_GROUP_SIZE;
    let lo_stride = n_groups * S3_LO_U32_PER_GROUP;
    let hi_stride = n_groups * S3_HI_U32_PER_GROUP;
    let sz_stride = n_groups * S3_SZ_U32_PER_GROUP;

    let mut lo = vec![0u32; rows * lo_stride];
    let mut hi = vec![0u32; rows * hi_stride];
    let mut sz = vec![0u32; rows * sz_stride];
    let mut hi_scale = vec![0.0f32; rows];
    let mut row_l2_norm = vec![0.0f32; rows];

    lo.par_chunks_exact_mut(lo_stride)
        .zip(hi.par_chunks_exact_mut(hi_stride))
        .zip(sz.par_chunks_exact_mut(sz_stride))
        .zip(hi_scale.par_iter_mut())
        .zip(row_l2_norm.par_iter_mut())
        .enumerate()
        .for_each(|(r, ((((lo_r, hi_r), sz_r), hs_r), nrm_r))| {
            let row = &weights_f32[r * cols..(r + 1) * cols];
            let (hs, nrm) = pack_row_s3_g128_soa(row, lo_r, hi_r, sz_r);
            *hs_r = hs;
            *nrm_r = nrm;
        });

    Ok(PackedS3MatrixHost {
        rows,
        cols,
        lo,
        hi,
        sz,
        hi_scale,
        row_l2_norm,
    })
}

/// Parallel Rayon transposed packer for `down_proj` (`W_down[h_rows, i_cols]` -> transposed
/// `W_down_T[i_cols, h_rows]`, FWHT-128 rotated along `h_rows`).
///
/// Each intermediate neuron `i in 0..i_cols` stores its entire `h_rows`-length output column
/// contiguously in `S3_G128` blocks, so the sparse cascade kernel `s3_sparse_down_t1` reads ONLY
/// the `K2` active columns (`act_ids[0..K2]`) with 100% coalesced bandwidth!
/// The returned `row_l2_norm[0..i_cols]` is the exact column norm `||W_down[:, i]||_2` used for
/// Stage-1 and Stage-2b cascade scoring.
pub fn pack_down_s3_g128_transposed(
    weights_f32: &[f32],
    h_rows: usize,
    i_cols: usize,
) -> Result<PackedS3MatrixHost> {
    if h_rows == 0 || i_cols == 0 || !h_rows.is_multiple_of(S3_GROUP_SIZE) {
        bail!(
            "pack_down_s3_g128_transposed invalid shape [H={h_rows}, I={i_cols}] (H must be > 0 and % 128 == 0)"
        );
    }
    let expected = h_rows
        .checked_mul(i_cols)
        .ok_or_else(|| anyhow!("pack_down_s3_g128_transposed overflow"))?;
    if weights_f32.len() != expected {
        bail!(
            "pack_down_s3_g128_transposed slice len {} != H*I ({expected})",
            weights_f32.len()
        );
    }

    let n_groups = h_rows / S3_GROUP_SIZE;
    let lo_stride = n_groups * S3_LO_U32_PER_GROUP;
    let hi_stride = n_groups * S3_HI_U32_PER_GROUP;
    let sz_stride = n_groups * S3_SZ_U32_PER_GROUP;

    let mut lo = vec![0u32; i_cols * lo_stride];
    let mut hi = vec![0u32; i_cols * hi_stride];
    let mut sz = vec![0u32; i_cols * sz_stride];
    let mut hi_scale = vec![0.0f32; i_cols];
    let mut col_l2_norm = vec![0.0f32; i_cols];

    lo.par_chunks_exact_mut(lo_stride)
        .zip(hi.par_chunks_exact_mut(hi_stride))
        .zip(sz.par_chunks_exact_mut(sz_stride))
        .zip(hi_scale.par_iter_mut())
        .zip(col_l2_norm.par_iter_mut())
        .enumerate()
        .for_each_init(
            || vec![0.0f32; h_rows],
            |col_buf, (i, ((((lo_r, hi_r), sz_r), hs_r), nrm_r))| {
                for h in 0..h_rows {
                    col_buf[h] = weights_f32[h * i_cols + i];
                }
                let (hs, nrm) = pack_row_s3_g128_soa(col_buf, lo_r, hi_r, sz_r);
                *hs_r = hs;
                *nrm_r = nrm;
            },
        );

    Ok(PackedS3MatrixHost {
        rows: i_cols,
        cols: h_rows,
        lo,
        hi,
        sz,
        hi_scale,
        row_l2_norm: col_l2_norm,
    })
}

/// Dequantize a GGUF 2D tensor row-by-row in parallel and pack directly into `S3_G128` without
/// materializing the full FP32 weight matrix in RAM.
pub fn pack_gguf_tensor_s3_g128(gguf: &GgufFile, tensor_name: &str) -> Result<PackedS3MatrixHost> {
    let info = gguf.tensor(tensor_name)?;
    let rows = info.n_rows();
    let cols = info.n_cols();
    if rows == 0 || cols == 0 || !cols.is_multiple_of(S3_GROUP_SIZE) {
        bail!(
            "GGUF tensor '{tensor_name}' shape [{rows}, {cols}] is incompatible with S3_G128 (cols % 128 == 0 required)"
        );
    }
    if !info.dtype.supports_row_dequant() {
        bail!(
            "GGUF tensor '{tensor_name}' dtype {:?} does not support row dequantization",
            info.dtype
        );
    }

    let raw = gguf.read_tensor_bytes(tensor_name)?;
    let raw_row_bytes = info.row_bytes();
    let dtype = info.dtype;

    let n_groups = cols / S3_GROUP_SIZE;
    let lo_stride = n_groups * S3_LO_U32_PER_GROUP;
    let hi_stride = n_groups * S3_HI_U32_PER_GROUP;
    let sz_stride = n_groups * S3_SZ_U32_PER_GROUP;

    let mut lo = vec![0u32; rows * lo_stride];
    let mut hi = vec![0u32; rows * hi_stride];
    let mut sz = vec![0u32; rows * sz_stride];
    let mut hi_scale = vec![0.0f32; rows];
    let mut row_l2_norm = vec![0.0f32; rows];

    lo.par_chunks_exact_mut(lo_stride)
        .zip(hi.par_chunks_exact_mut(hi_stride))
        .zip(sz.par_chunks_exact_mut(sz_stride))
        .zip(hi_scale.par_iter_mut())
        .zip(row_l2_norm.par_iter_mut())
        .enumerate()
        .try_for_each_init(
            || vec![0.0f32; cols],
            |row_buf, (r, ((((lo_r, hi_r), sz_r), hs_r), nrm_r))| -> Result<()> {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                dequant_row_f32(dtype, src, row_buf)?;
                let (hs, nrm) = pack_row_s3_g128_soa(row_buf, lo_r, hi_r, sz_r);
                *hs_r = hs;
                *nrm_r = nrm;
                Ok(())
            },
        )?;

    Ok(PackedS3MatrixHost {
        rows,
        cols,
        lo,
        hi,
        sz,
        hi_scale,
        row_l2_norm,
    })
}

/// Dequantize a GGUF `ffn_down.weight` tensor (`[H, I]`) and pack BOTH its row-major `[H, I]`
/// dense `S3_G128` matrix AND (when `include_transposed` is `true`) its transposed `[I, H]`
/// cascade `S3_G128` matrix in a single GGUF read.
pub fn pack_gguf_down_s3_g128_pair(
    gguf: &GgufFile,
    tensor_name: &str,
    include_transposed: bool,
) -> Result<(PackedS3MatrixHost, Option<PackedS3MatrixHost>)> {
    if !include_transposed {
        return Ok((pack_gguf_tensor_s3_g128(gguf, tensor_name)?, None));
    }

    let info = gguf.tensor(tensor_name)?;
    let h_rows = info.n_rows();
    let i_cols = info.n_cols();
    if h_rows == 0
        || i_cols == 0
        || !h_rows.is_multiple_of(S3_GROUP_SIZE)
        || !i_cols.is_multiple_of(S3_GROUP_SIZE)
    {
        bail!(
            "GGUF down tensor '{tensor_name}' shape [H={h_rows}, I={i_cols}] must have both dims divisible by 128"
        );
    }

    let raw = gguf.read_tensor_bytes(tensor_name)?;
    let raw_row_bytes = info.row_bytes();
    let dtype = info.dtype;

    let mut dense_f32 = vec![0.0f32; h_rows * i_cols];
    dense_f32
        .par_chunks_exact_mut(i_cols)
        .enumerate()
        .try_for_each(|(r, dst)| -> Result<()> {
            let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
            dequant_row_f32(dtype, src, dst)
        })?;

    let dense = pack_matrix_s3_g128(&dense_f32, h_rows, i_cols)?;
    let transposed = pack_down_s3_g128_transposed(&dense_f32, h_rows, i_cols)?;
    Ok((dense, Some(transposed)))
}

/// Convenience helper: pack a GGUF `ffn_down.weight` directly into transposed `[I, H]` `S3_G128`.
pub fn pack_gguf_down_s3_g128_transposed(
    gguf: &GgufFile,
    tensor_name: &str,
) -> Result<PackedS3MatrixHost> {
    let (_, transposed) = pack_gguf_down_s3_g128_pair(gguf, tensor_name, true)?;
    Ok(transposed.expect("transposed requested"))
}

// =============================================================================
// 2. GPU Runtime Weight Structs
// =============================================================================

/// GPU-resident `S3_G128` linear weight matrix backed by a single Metal buffer (standalone or
/// zero-copy sub-range inside a per-layer `.pewters3` mmap buffer).
#[derive(Clone)]
pub struct S3Linear {
    pub buf: MtlBuffer,
    pub lo_off: usize,
    pub hi_off: usize,
    pub sz_off: usize,
    pub rows: usize,
    pub cols: usize,
}

impl S3Linear {
    /// Upload a host-packed `PackedS3MatrixHost` into a single 64-byte aligned `MtlBuffer`.
    pub fn from_host(
        device: &ProtocolObject<dyn MTLDevice>,
        host: &PackedS3MatrixHost,
    ) -> Result<Self> {
        let lo_off = 0usize;
        let hi_off = align_up(lo_off + host.lo_bytes(), S3_PLANE_ALIGN);
        let sz_off = align_up(hi_off + host.hi_bytes(), S3_PLANE_ALIGN);
        let total = align_up(sz_off + host.sz_bytes(), S3_PLANE_ALIGN);

        let buf = MtlBuffer::alloc(device, total)?;
        let dst = buf.as_mut_slice::<u8>(total);
        dst[lo_off..lo_off + host.lo_bytes()].copy_from_slice(bytemuck::cast_slice(&host.lo));
        dst[hi_off..hi_off + host.hi_bytes()].copy_from_slice(bytemuck::cast_slice(&host.hi));
        dst[sz_off..sz_off + host.sz_bytes()].copy_from_slice(bytemuck::cast_slice(&host.sz));

        Ok(Self {
            buf,
            lo_off,
            hi_off,
            sz_off,
            rows: host.rows,
            cols: host.cols,
        })
    }

    /// Logical `S3_G128` weight payload size (`rows * (cols / 128) * 52` bytes).
    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.rows * (self.cols / S3_GROUP_SIZE) * S3_BYTES_PER_GROUP
    }
}

/// GPU-resident `S3_G128` SwiGLU MLP projections plus optional cascade metadata (`down_t`,
/// 1-bit `hi_plane` row scales, and `down_proj` column L2 norms).
#[derive(Clone)]
pub struct S3MlpLayer {
    pub gate: S3Linear,
    pub up: S3Linear,
    pub down: S3Linear,
    /// Optional transposed `down_proj` `[I, H]` (FWHT-128 rotated along `H`) for `s3_sparse_down_t1`.
    pub down_t: Option<S3Linear>,
    /// Optional `[I]` `f32` L2-optimal 1-bit `hi_plane` row scale for `gate_proj`.
    pub gate_hi_scale: Option<(MtlBuffer, usize)>,
    /// Optional `[I]` `f32` L2-optimal 1-bit `hi_plane` row scale for `up_proj`.
    pub up_hi_scale: Option<(MtlBuffer, usize)>,
    /// Optional `[I]` `f32` exact column L2 norm `||W_down[:, i]||_2`.
    pub down_col_norm: Option<(MtlBuffer, usize)>,
}

impl S3MlpLayer {
    /// Returns `true` when all cascade weight planes (`down_t`, `gate_hi_scale`, `up_hi_scale`,
    /// `down_col_norm`) are present on this MLP layer.
    #[inline]
    pub fn supports_cascade(&self) -> bool {
        self.down_t.is_some()
            && self.gate_hi_scale.is_some()
            && self.up_hi_scale.is_some()
            && self.down_col_norm.is_some()
    }
}

/// Complete `S3_G128` projection set for one transformer block (`attn_{q,k,v,gate,output}` + `mlp`).
///
/// `_backing` is declared LAST so Rust drops every `MtlBuffer` before unmapping the backing
/// zero-copy `Mmap` pages.
pub struct S3LayerWeights {
    pub attn_q: S3Linear,
    pub attn_k: S3Linear,
    pub attn_v: S3Linear,
    pub attn_gate: S3Linear,
    pub attn_output: S3Linear,
    pub mlp: S3MlpLayer,
    pub resident_bytes: usize,
    _backing: Option<Mmap>,
}

/// Pre-allocated GPU scratch arena for `S3_G128` FWHT-128 activation rotation and the opt-in
/// 1-bit `hi_plane` Moving Markov EMA MLP cascade.
pub struct S3CascadeScratch {
    /// Reusable FWHT-128 rotated activation buffer (`[t_cap * max(H, I)]` bfloat).
    pub x_rot: MtlBuffer,
    pub t_cap: usize,
    pub hidden: usize,
    pub inter: usize,

    // T=1 cascade buffers
    pub x_bits: MtlBuffer,    // [H / 32] u32
    pub x_gscale: MtlBuffer,  // [H / 128] f32
    pub scores: MtlBuffer,    // [I] f32
    pub cand_ids: MtlBuffer,  // [I] u32
    pub h_cand: MtlBuffer,    // [I] f32
    pub act_ids: MtlBuffer,   // [I] u32
    pub act_vals: MtlBuffer,  // [I] f32
    pub down_part: MtlBuffer, // [8 * H] f32 Split-K partials for s3_sparse_down_t1
    /// Per-layer Moving Markov EMA neuron activity state `[num_layers][I]` `f32`.
    pub ema_layers: Vec<MtlBuffer>,
    /// Decode step counter within the current sequence (`0` triggers `reset_ema = 1`).
    pub step_counter: u64,
}

impl S3CascadeScratch {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        num_layers: usize,
        hidden: usize,
        inter: usize,
        t_cap: usize,
    ) -> Result<Self> {
        let t_cap = t_cap.max(16);
        let max_dim = hidden.max(inter);
        let mut ema_layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            ema_layers.push(MtlBuffer::alloc(device, inter * 4)?);
        }
        Ok(Self {
            x_rot: MtlBuffer::alloc(device, t_cap * max_dim * 2)?,
            t_cap,
            hidden,
            inter,
            x_bits: MtlBuffer::alloc(device, (hidden / 32).max(4) * 4)?,
            x_gscale: MtlBuffer::alloc(device, (hidden / S3_GROUP_SIZE).max(1) * 4)?,
            scores: MtlBuffer::alloc(device, inter * 4)?,
            cand_ids: MtlBuffer::alloc(device, inter * 4)?,
            h_cand: MtlBuffer::alloc(device, inter * 4)?,
            act_ids: MtlBuffer::alloc(device, inter * 4)?,
            act_vals: MtlBuffer::alloc(device, inter * 4)?,
            down_part: MtlBuffer::alloc(device, 8 * hidden * 4)?,
            ema_layers,
            step_counter: 0,
        })
    }

    /// Grow `x_rot` for prefill chunks larger than `self.t_cap`.
    pub fn ensure_t_capacity(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        needed_t: usize,
    ) -> Result<()> {
        if needed_t <= self.t_cap {
            return Ok(());
        }
        let max_dim = self.hidden.max(self.inter);
        self.x_rot = MtlBuffer::alloc(device, needed_t * max_dim * 2)?;
        self.t_cap = needed_t;
        Ok(())
    }

    /// Reset Moving Markov EMA sequence counter on a new conversation / prompt.
    #[inline]
    pub fn reset(&mut self) {
        self.step_counter = 0;
    }

    /// Advance the decode step counter after finishing a `T=1` cascade forward pass.
    #[inline]
    pub fn advance_step(&mut self) {
        self.step_counter = self.step_counter.saturating_add(1);
    }

    pub fn resident_bytes(&self) -> usize {
        self.x_rot.len()
            + self.x_bits.len()
            + self.x_gscale.len()
            + self.scores.len()
            + self.cand_ids.len()
            + self.h_cand.len()
            + self.act_ids.len()
            + self.act_vals.len()
            + self.down_part.len()
            + self.ema_layers.iter().map(|b| b.len()).sum::<usize>()
    }
}

// =============================================================================
// 3. Versioned Zero-Copy `.pewters3` Disk Cache
// =============================================================================

#[inline]
fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

#[inline]
fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

fn fnv1a_64(seed: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h = seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Compute a deterministic 128-bit fingerprint of a source GGUF file (size, mtime sec+nsec,
/// canonical/display path hash, and cascade mode flag) to key and validate `.pewters3` caches.
pub fn compute_source_fingerprint(gguf_path: &Path, include_cascade: bool) -> Result<[u8; 16]> {
    let meta = fs::metadata(gguf_path)
        .with_context(|| format!("Failed to stat source GGUF '{}'", gguf_path.display()))?;
    let canon = fs::canonicalize(gguf_path).unwrap_or_else(|_| gguf_path.to_path_buf());
    let path_str = canon.to_string_lossy();

    let mut payload = Vec::with_capacity(64 + path_str.len());
    payload.extend_from_slice(&meta.len().to_le_bytes());
    payload.extend_from_slice(&meta.mtime().to_le_bytes());
    payload.extend_from_slice(&meta.mtime_nsec().to_le_bytes());
    payload.push(u8::from(include_cascade));
    payload.extend_from_slice(path_str.as_bytes());

    let h0 = fnv1a_64(0xCBF2_9CE4_8422_2325, &payload);
    let h1 = fnv1a_64(0x8422_2325_CBF2_9CE4 ^ h0.rotate_left(17), &payload);

    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&h0.to_le_bytes());
    out[8..16].copy_from_slice(&h1.to_le_bytes());
    Ok(out)
}

/// Default `.pewters3` cache path under `~/.cache/pewter/`.
pub fn default_s3_cache_path(gguf_path: &Path, include_cascade: bool) -> Result<PathBuf> {
    let home = std::env::var_os("HOME")
        .ok_or_else(|| anyhow!("HOME environment variable not set for ~/.cache/pewter"))?;
    let fp = compute_source_fingerprint(gguf_path, include_cascade)?;
    let fp_short = u64::from_le_bytes(fp[0..8].try_into().unwrap());
    let stem = gguf_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let suffix = if include_cascade { "s3g128_cas" } else { "s3g128" };
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("pewter")
        .join(format!("{stem}_{fp_short:016x}_{suffix}.pewters3")))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct S3TensorLoc {
    lo_off: usize,
    hi_off: usize,
    sz_off: usize,
    rows: usize,
    cols: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct S3CacheLayerEntry {
    file_offset: u64,
    byte_len: usize,
    attn_q: S3TensorLoc,
    attn_k: S3TensorLoc,
    attn_v: S3TensorLoc,
    attn_gate: S3TensorLoc,
    attn_output: S3TensorLoc,
    ffn_gate: S3TensorLoc,
    ffn_up: S3TensorLoc,
    ffn_down: S3TensorLoc,
    ffn_down_t: Option<S3TensorLoc>,
    gate_hi_scale_off: Option<usize>,
    up_hi_scale_off: Option<usize>,
    down_col_norm_off: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct S3CacheManifest {
    layers: Vec<S3CacheLayerEntry>,
}

/// Host-side packed layer bundle used to serialize a `.pewters3` cache file cleanly.
pub struct PackedS3LayerHost {
    pub attn_q: PackedS3MatrixHost,
    pub attn_k: PackedS3MatrixHost,
    pub attn_v: PackedS3MatrixHost,
    pub attn_gate: PackedS3MatrixHost,
    pub attn_output: PackedS3MatrixHost,
    pub ffn_gate: PackedS3MatrixHost,
    pub ffn_up: PackedS3MatrixHost,
    pub ffn_down: PackedS3MatrixHost,
    pub ffn_down_t: Option<PackedS3MatrixHost>,
}

fn layout_layer_blob(layer: &PackedS3LayerHost) -> (Vec<u8>, S3CacheLayerEntry) {
    let mut cursor = 0usize;
    let mut alloc_mat = |m: &PackedS3MatrixHost| -> S3TensorLoc {
        let lo_off = align_up(cursor, S3_PLANE_ALIGN);
        let hi_off = align_up(lo_off + m.lo_bytes(), S3_PLANE_ALIGN);
        let sz_off = align_up(hi_off + m.hi_bytes(), S3_PLANE_ALIGN);
        cursor = align_up(sz_off + m.sz_bytes(), S3_PLANE_ALIGN);
        S3TensorLoc {
            lo_off,
            hi_off,
            sz_off,
            rows: m.rows,
            cols: m.cols,
        }
    };

    let attn_q = alloc_mat(&layer.attn_q);
    let attn_k = alloc_mat(&layer.attn_k);
    let attn_v = alloc_mat(&layer.attn_v);
    let attn_gate = alloc_mat(&layer.attn_gate);
    let attn_output = alloc_mat(&layer.attn_output);
    let ffn_gate = alloc_mat(&layer.ffn_gate);
    let ffn_up = alloc_mat(&layer.ffn_up);
    let ffn_down = alloc_mat(&layer.ffn_down);
    let ffn_down_t = layer.ffn_down_t.as_ref().map(&mut alloc_mat);

    let (gate_hi_scale_off, up_hi_scale_off, down_col_norm_off) =
        if let Some(ref dt) = layer.ffn_down_t {
            let g_off = align_up(cursor, S3_PLANE_ALIGN);
            cursor = g_off + layer.ffn_gate.hi_scale.len() * 4;
            let u_off = align_up(cursor, S3_PLANE_ALIGN);
            cursor = u_off + layer.ffn_up.hi_scale.len() * 4;
            let d_off = align_up(cursor, S3_PLANE_ALIGN);
            cursor = align_up(d_off + dt.row_l2_norm.len() * 4, S3_PLANE_ALIGN);
            (Some(g_off), Some(u_off), Some(d_off))
        } else {
            (None, None, None)
        };

    let byte_len = align_up(cursor, S3_PAGE_ALIGN);
    let mut blob = vec![0u8; byte_len];

    let write_mat = |buf: &mut [u8], loc: &S3TensorLoc, m: &PackedS3MatrixHost| {
        buf[loc.lo_off..loc.lo_off + m.lo_bytes()].copy_from_slice(bytemuck::cast_slice(&m.lo));
        buf[loc.hi_off..loc.hi_off + m.hi_bytes()].copy_from_slice(bytemuck::cast_slice(&m.hi));
        buf[loc.sz_off..loc.sz_off + m.sz_bytes()].copy_from_slice(bytemuck::cast_slice(&m.sz));
    };

    write_mat(&mut blob, &attn_q, &layer.attn_q);
    write_mat(&mut blob, &attn_k, &layer.attn_k);
    write_mat(&mut blob, &attn_v, &layer.attn_v);
    write_mat(&mut blob, &attn_gate, &layer.attn_gate);
    write_mat(&mut blob, &attn_output, &layer.attn_output);
    write_mat(&mut blob, &ffn_gate, &layer.ffn_gate);
    write_mat(&mut blob, &ffn_up, &layer.ffn_up);
    write_mat(&mut blob, &ffn_down, &layer.ffn_down);
    if let (Some(loc), Some(dt)) = (&ffn_down_t, &layer.ffn_down_t) {
        write_mat(&mut blob, loc, dt);
        let g_off = gate_hi_scale_off.unwrap();
        let u_off = up_hi_scale_off.unwrap();
        let d_off = down_col_norm_off.unwrap();
        let g_bytes: &[u8] = bytemuck::cast_slice(&layer.ffn_gate.hi_scale);
        let u_bytes: &[u8] = bytemuck::cast_slice(&layer.ffn_up.hi_scale);
        let d_bytes: &[u8] = bytemuck::cast_slice(&dt.row_l2_norm);
        blob[g_off..g_off + g_bytes.len()].copy_from_slice(g_bytes);
        blob[u_off..u_off + u_bytes.len()].copy_from_slice(u_bytes);
        blob[d_off..d_off + d_bytes.len()].copy_from_slice(d_bytes);
    }

    let entry = S3CacheLayerEntry {
        file_offset: 0,
        byte_len,
        attn_q,
        attn_k,
        attn_v,
        attn_gate,
        attn_output,
        ffn_gate,
        ffn_up,
        ffn_down,
        ffn_down_t,
        gate_hi_scale_off,
        up_hi_scale_off,
        down_col_norm_off,
    };
    (blob, entry)
}

/// Complete `S3_G128` packed model pack (all transformer layers), zero-copy mapped from `.pewters3`.
pub struct S3ModelPack {
    pub layers: Vec<S3LayerWeights>,
    pub num_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub has_cascade: bool,
    pub cache_path: Option<PathBuf>,
}

impl S3ModelPack {
    /// Save host-packed `S3_G128` layers atomically to a versioned `.pewters3` disk cache file.
    #[allow(clippy::too_many_arguments)]
    pub fn save_cache(
        cache_path: &Path,
        fingerprint: &[u8; 16],
        hidden: usize,
        inter: usize,
        q_dim: usize,
        kv_dim: usize,
        has_cascade: bool,
        layers: &[PackedS3LayerHost],
    ) -> Result<()> {
        if layers.is_empty() {
            bail!("save_cache requires at least one layer");
        }
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create S3 cache dir '{}'", parent.display())
            })?;
        }

        let mut blobs = Vec::with_capacity(layers.len());
        let mut entries = Vec::with_capacity(layers.len());
        for layer in layers {
            let (blob, entry) = layout_layer_blob(layer);
            blobs.push(blob);
            entries.push(entry);
        }

        // First serialize with placeholder offsets to bound manifest size, then finalize offsets.
        let approx_manifest = serde_json::to_vec(&S3CacheManifest {
            layers: entries.clone(),
        })?;
        let manifest_reserve = align_up_u64(
            (S3_HEADER_BYTES + approx_manifest.len() + 4096) as u64,
            S3_PAGE_ALIGN as u64,
        );

        let mut cur_off = manifest_reserve;
        for entry in &mut entries {
            entry.file_offset = cur_off;
            cur_off = align_up_u64(cur_off + entry.byte_len as u64, S3_PAGE_ALIGN as u64);
        }

        let manifest_bytes = serde_json::to_vec(&S3CacheManifest { layers: entries })?;
        if (S3_HEADER_BYTES + manifest_bytes.len()) as u64 > manifest_reserve {
            bail!("S3 cache manifest exceeded reserved page window");
        }

        let tmp_path = cache_path.with_extension(format!("pewters3.{}.tmp", std::process::id()));
        let file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp S3 cache '{}'", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);

        let flags = if has_cascade { S3_FLAG_HAS_CASCADE } else { 0u32 };
        let mut hdr = [0u8; S3_HEADER_BYTES];
        hdr[0..8].copy_from_slice(S3_CACHE_MAGIC);
        hdr[8..12].copy_from_slice(&S3_CACHE_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&flags.to_le_bytes());
        hdr[16..20].copy_from_slice(&(layers.len() as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(hidden as u32).to_le_bytes());
        hdr[24..28].copy_from_slice(&(inter as u32).to_le_bytes());
        hdr[28..32].copy_from_slice(&(q_dim as u32).to_le_bytes());
        hdr[32..36].copy_from_slice(&(kv_dim as u32).to_le_bytes());
        hdr[36..40].copy_from_slice(&0u32.to_le_bytes());
        hdr[40..56].copy_from_slice(fingerprint);
        hdr[56..64].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());

        w.write_all(&hdr)?;
        w.write_all(&manifest_bytes)?;

        let pad_len = (manifest_reserve as usize) - (S3_HEADER_BYTES + manifest_bytes.len());
        if pad_len > 0 {
            let zeros = vec![0u8; pad_len];
            w.write_all(&zeros)?;
        }

        for blob in &blobs {
            w.write_all(blob)?;
        }
        w.flush()?;
        let inner = w.into_inner()?;
        inner.sync_all()?;
        drop(inner);

        fs::rename(&tmp_path, cache_path).with_context(|| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "Failed to atomically rename '{}' -> '{}'",
                tmp_path.display(),
                cache_path.display()
            )
        })?;
        Ok(())
    }

    /// Zero-copy load a `.pewters3` disk cache via `mmap` + `newBufferWithBytesNoCopy`.
    ///
    /// Verifies magic, version, and source GGUF fingerprint. Subsequent boots load in `< 0.5 s`!
    pub fn load_cache(
        cache_path: &Path,
        expected_fingerprint: Option<&[u8; 16]>,
        device: &ProtocolObject<dyn MTLDevice>,
    ) -> Result<Self> {
        let mut file = File::open(cache_path)
            .with_context(|| format!("Failed to open S3 cache '{}'", cache_path.display()))?;
        let file_size = file.metadata()?.len();
        if file_size < S3_HEADER_BYTES as u64 {
            bail!("S3 cache '{}' truncated ({file_size} bytes)", cache_path.display());
        }

        let mut hdr = [0u8; S3_HEADER_BYTES];
        file.read_exact(&mut hdr)?;
        if &hdr[0..8] != S3_CACHE_MAGIC {
            bail!("Invalid S3 cache magic in '{}'", cache_path.display());
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != S3_CACHE_VERSION {
            bail!(
                "Unsupported S3 cache version {version} (expected {S3_CACHE_VERSION}) in '{}'",
                cache_path.display()
            );
        }
        let flags = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let has_cascade = (flags & S3_FLAG_HAS_CASCADE) != 0;
        let num_layers = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let hidden = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        let inter = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
        let q_dim = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as usize;
        let kv_dim = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
        let fp: [u8; 16] = hdr[40..56].try_into().unwrap();
        let manifest_len = u64::from_le_bytes(hdr[56..64].try_into().unwrap()) as usize;

        if let Some(exp) = expected_fingerprint
            && &fp != exp
        {
            bail!("S3 cache fingerprint mismatch for '{}'", cache_path.display());
        }
        if (S3_HEADER_BYTES as u64) + (manifest_len as u64) > file_size {
            bail!("S3 cache manifest length exceeds file size");
        }

        file.seek(SeekFrom::Start(S3_HEADER_BYTES as u64))?;
        let mut manifest_bytes = vec![0u8; manifest_len];
        file.read_exact(&mut manifest_bytes)?;
        let manifest: S3CacheManifest = serde_json::from_slice(&manifest_bytes)
            .context("Failed to parse S3 cache JSON manifest")?;
        if manifest.layers.len() != num_layers {
            bail!(
                "S3 cache layer count mismatch: header={num_layers}, manifest={}",
                manifest.layers.len()
            );
        }

        let mut layers = Vec::with_capacity(num_layers);
        for (l, entry) in manifest.layers.iter().enumerate() {
            if !entry.file_offset.is_multiple_of(S3_PAGE_ALIGN as u64) {
                bail!("S3 cache layer {l} offset {} not page-aligned", entry.file_offset);
            }
            let end = entry
                .file_offset
                .checked_add(entry.byte_len as u64)
                .ok_or_else(|| anyhow!("S3 cache layer {l} offset overflow"))?;
            if end > file_size {
                bail!("S3 cache layer {l} [{}-{}] exceeds file size {file_size}", entry.file_offset, end);
            }

            let mmap = unsafe {
                MmapOptions::new()
                    .offset(entry.file_offset)
                    .len(entry.byte_len)
                    .map(&file)
            }
            .with_context(|| format!("Failed to mmap S3 cache layer {l}"))?;

            let ptr = mmap.as_ptr() as *mut c_void;
            let buf = unsafe { MtlBuffer::from_mmap_nocopy(device, ptr, entry.byte_len) }?;

            let mk_lin = |loc: &S3TensorLoc| -> S3Linear {
                S3Linear {
                    buf: buf.clone(),
                    lo_off: loc.lo_off,
                    hi_off: loc.hi_off,
                    sz_off: loc.sz_off,
                    rows: loc.rows,
                    cols: loc.cols,
                }
            };

            let mlp = S3MlpLayer {
                gate: mk_lin(&entry.ffn_gate),
                up: mk_lin(&entry.ffn_up),
                down: mk_lin(&entry.ffn_down),
                down_t: entry.ffn_down_t.as_ref().map(&mk_lin),
                gate_hi_scale: entry.gate_hi_scale_off.map(|o| (buf.clone(), o)),
                up_hi_scale: entry.up_hi_scale_off.map(|o| (buf.clone(), o)),
                down_col_norm: entry.down_col_norm_off.map(|o| (buf.clone(), o)),
            };

            layers.push(S3LayerWeights {
                attn_q: mk_lin(&entry.attn_q),
                attn_k: mk_lin(&entry.attn_k),
                attn_v: mk_lin(&entry.attn_v),
                attn_gate: mk_lin(&entry.attn_gate),
                attn_output: mk_lin(&entry.attn_output),
                mlp,
                resident_bytes: entry.byte_len,
                _backing: Some(mmap),
            });
        }

        Ok(Self {
            layers,
            num_layers,
            hidden,
            inter,
            q_dim,
            kv_dim,
            has_cascade,
            cache_path: Some(cache_path.to_path_buf()),
        })
    }

    /// Load an existing valid `.pewters3` disk cache, or pack all transformer layers from `gguf`
    /// in parallel, persist atomically to `~/.cache/pewter/`, and zero-copy mmap back in.
    pub fn load_or_build(
        gguf: &GgufFile,
        device: &ProtocolObject<dyn MTLDevice>,
        num_layers: usize,
        include_cascade: bool,
        quiet: bool,
    ) -> Result<Self> {
        let fp = compute_source_fingerprint(gguf.path(), include_cascade)?;
        let cache_path = default_s3_cache_path(gguf.path(), include_cascade)?;

        if cache_path.is_file() {
            let t0 = Instant::now();
            match Self::load_cache(&cache_path, Some(&fp), device) {
                Ok(pack) if pack.num_layers == num_layers => {
                    if !quiet {
                        eprintln!(
                            "[s3_pack] Loaded zero-copy {} ({:.2} GB, cascade={}) in {:.2}s",
                            cache_path.display(),
                            pack.resident_bytes() as f64 / 1e9,
                            pack.has_cascade,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                    return Ok(pack);
                }
                Ok(_) | Err(_) => {
                    // Cache stale or mismatched; rebuild cleanly below.
                }
            }
        }

        let t0 = Instant::now();
        if !quiet {
            eprintln!(
                "[s3_pack] Building S3_G128 (3.25 bpw, cascade={include_cascade}) for {num_layers} layers..."
            );
        }

        let mut host_layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let attn_q = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.attn_q.weight"))?;
            let attn_k = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.attn_k.weight"))?;
            let attn_v = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.attn_v.weight"))?;
            let attn_gate = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.attn_gate.weight"))?;
            let attn_output =
                pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.attn_output.weight"))?;
            let ffn_gate = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.ffn_gate.weight"))?;
            let ffn_up = pack_gguf_tensor_s3_g128(gguf, &format!("blk.{l}.ffn_up.weight"))?;
            let (ffn_down, ffn_down_t) = pack_gguf_down_s3_g128_pair(
                gguf,
                &format!("blk.{l}.ffn_down.weight"),
                include_cascade,
            )?;

            host_layers.push(PackedS3LayerHost {
                attn_q,
                attn_k,
                attn_v,
                attn_gate,
                attn_output,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_down_t,
            });
        }

        let hidden = host_layers[0].attn_q.cols;
        let inter = host_layers[0].ffn_gate.rows;
        let q_dim = host_layers[0].attn_q.rows;
        let kv_dim = host_layers[0].attn_k.rows;

        Self::save_cache(
            &cache_path,
            &fp,
            hidden,
            inter,
            q_dim,
            kv_dim,
            include_cascade,
            &host_layers,
        )?;
        drop(host_layers);

        let pack = Self::load_cache(&cache_path, Some(&fp), device)?;
        if !quiet {
            eprintln!(
                "[s3_pack] Packed & cached {} ({:.2} GB) in {:.2}s",
                cache_path.display(),
                pack.resident_bytes() as f64 / 1e9,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(pack)
    }

    /// Register all layer zero-copy Metal buffers into `MetalContext`'s `MTLResidencySet`.
    pub fn register_resident(&self, ctx: &MetalContext) {
        let bufs: Vec<&MtlBuffer> = self.layers.iter().map(|l| &l.attn_q.buf).collect();
        ctx.register_resident(&bufs);
    }

    /// Total mapped GPU-resident bytes across all layers.
    pub fn resident_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.resident_bytes).sum()
    }
}

// =============================================================================
// 4. Metal Compute Pipelines & Clean High-Level Dispatch API
// =============================================================================

/// Compiled compute pipelines for all `shaders/s3_gemv.metal` kernels.
pub struct S3Pipelines {
    pub fwht128_vec: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemv_t1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemv_t24: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub swiglu_pair_t1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemm_prefill: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub quant_x_1bit: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub hi1_popcnt_screen: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cascade_select_topk: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub sparse_gu_exact: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub sparse_down_t1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub sparse_down_reduce: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl S3Pipelines {
    /// Resolve all `s3_*` compute pipelines from an already-compiled `MetalContext`.
    pub fn from_context(ctx: &MetalContext) -> Result<Self> {
        let get = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
            ctx.pipelines
                .get(name)
                .cloned()
                .ok_or_else(|| anyhow!("S3 Metal compute pipeline '{name}' not compiled"))
        };
        Ok(Self {
            fwht128_vec: get("s3_fwht128_vec")?,
            gemv_t1: get("s3_g128_gemv_t1")?,
            gemv_t24: get("s3_g128_gemv_t24")?,
            swiglu_pair_t1: get("s3_g128_swiglu_pair_t1")?,
            gemm_prefill: get("s3_g128_gemm_prefill")?,
            quant_x_1bit: get("s3_quant_x_1bit")?,
            hi1_popcnt_screen: get("s3_hi1_popcnt_screen")?,
            cascade_select_topk: get("s3_cascade_select_topk")?,
            sparse_gu_exact: get("s3_sparse_gu_exact")?,
            sparse_down_t1: get("s3_sparse_down_t1")?,
            sparse_down_reduce: get("s3_sparse_down_reduce")?,
        })
    }

    /// Compile `shaders/s3_gemv.metal` into `ctx` and return ready-to-dispatch [`S3Pipelines`].
    pub fn compile(ctx: &mut MetalContext, cache_dir: Option<&Path>) -> Result<Self> {
        ctx.compile_library(&[("s3_gemv", S3_SHADER_SOURCE)], cache_dir)?;
        Self::from_context(ctx)
    }

    /// Encode normalized FWHT-128 over `X[b, k]` (`k % 128 == 0`). Safe in-place (`x_in == x_out`)
    /// or out-of-place.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_fwht128(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_in: &ProtocolObject<dyn MTLBuffer>,
        x_in_off: usize,
        x_out: &ProtocolObject<dyn MTLBuffer>,
        x_out_off: usize,
        b: usize,
        k: usize,
    ) {
        let p = S3FwhtParams {
            b: b as u32,
            k: k as u32,
            pad0: 0,
            pad1: 0,
        };
        let n_blocks = k / S3_GROUP_SIZE;
        MetalContext::dispatch_2d(
            enc,
            &self.fwht128_vec,
            &[(x_in, x_in_off), (x_out, x_out_off)],
            &[(2, bytemuck::bytes_of(&p))],
            (n_blocks.div_ceil(4), b, 1),
            (128, 1, 1),
        );
    }

    /// Encode a dense `S3_G128` linear projection `Y[b, w.rows] = X_rot[b, w.cols] @ W_rot^T`,
    /// automatically selecting `s3_g128_gemv_t1` (`B == 1`), `s3_g128_gemv_t24` (`2 <= B <= 8`),
    /// or `s3_g128_gemm_prefill` (`B >= 9`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linear(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_rot: &ProtocolObject<dyn MTLBuffer>,
        x_rot_off: usize,
        w: &S3Linear,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        b: usize,
        add_mode: bool,
    ) {
        let p = S3GemvParams {
            m: w.rows as u32,
            k: w.cols as u32,
            b: b as u32,
            add_mode: u32::from(add_mode),
        };
        let bufs = [
            (x_rot, x_rot_off),
            (w.buf.raw(), w.lo_off),
            (w.buf.raw(), w.hi_off),
            (w.buf.raw(), w.sz_off),
            (y, y_off),
        ];
        if b == 1 {
            MetalContext::dispatch_1d(
                enc,
                &self.gemv_t1,
                &bufs,
                &[(5, bytemuck::bytes_of(&p))],
                (w.rows.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if b <= 8 {
            MetalContext::dispatch_1d(
                enc,
                &self.gemv_t24,
                &bufs,
                &[(5, bytemuck::bytes_of(&p))],
                (w.rows.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else {
            MetalContext::dispatch_2d(
                enc,
                &self.gemm_prefill,
                &bufs,
                &[(5, bytemuck::bytes_of(&p))],
                (w.rows.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
    }

    /// Encode fused `T=1` `SiLU(gate(x_rot)) * up(x_rot)` reading rotated `x_rot` once.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_swiglu_pair_t1(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_rot: &ProtocolObject<dyn MTLBuffer>,
        x_rot_off: usize,
        gate: &S3Linear,
        up: &S3Linear,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        add_mode: bool,
    ) {
        let p = S3GemvParams {
            m: gate.rows as u32,
            k: gate.cols as u32,
            b: 1,
            add_mode: u32::from(add_mode),
        };
        MetalContext::dispatch_1d(
            enc,
            &self.swiglu_pair_t1,
            &[
                (x_rot, x_rot_off),
                (gate.buf.raw(), gate.lo_off),
                (gate.buf.raw(), gate.hi_off),
                (gate.buf.raw(), gate.sz_off),
                (up.buf.raw(), up.lo_off),
                (up.buf.raw(), up.hi_off),
                (up.buf.raw(), up.sz_off),
                (y, y_off),
            ],
            &[(8, bytemuck::bytes_of(&p))],
            (gate.rows.div_ceil(8), 1, 1),
            (64, 1, 1),
        );
    }

    /// Encode the complete 4-stage opt-in `T=1` MLP cascade on an already FWHT-128 rotated
    /// activation vector `x_rot[H]`, writing output hidden vector `y[H]`:
    /// 1. `s3_quant_x_1bit`: pack signs + 128-group scales of `x_rot`
    /// 2. `s3_hi1_popcnt_screen` + `s3_cascade_select_topk(mode=0)`: 1-bit `hi_plane` XNOR-popcount
    ///    + Moving Markov EMA -> exact `K1` candidate neuron IDs
    /// 3. `s3_sparse_gu_exact` + `s3_cascade_select_topk(mode=1)`: exact `S3_G128` `SiLU(gate)*up`
    ///    on `K1` candidates + Stage-2b exact `|h|` pruning `K1 -> K2`
    /// 4. `s3_sparse_down_t1`: exact `S3_G128` transposed `down_proj` over `K2` active columns +
    ///    fused inverse FWHT-128 epilogue into `y[H]`
    #[allow(clippy::too_many_arguments)]
    pub fn encode_mlp_cascade_t1(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_rot: &ProtocolObject<dyn MTLBuffer>,
        x_rot_off: usize,
        mlp: &S3MlpLayer,
        layer_idx: usize,
        y: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        add_mode: bool,
        cfg: &CascadeConfig,
        scratch: &S3CascadeScratch,
    ) -> Result<()> {
        let down_t = mlp
            .down_t
            .as_ref()
            .ok_or_else(|| anyhow!("S3MlpLayer missing transposed down_t for cascade"))?;
        let (g_hs_buf, g_hs_off) = mlp
            .gate_hi_scale
            .as_ref()
            .ok_or_else(|| anyhow!("S3MlpLayer missing gate_hi_scale for cascade"))?;
        let (u_hs_buf, u_hs_off) = mlp
            .up_hi_scale
            .as_ref()
            .ok_or_else(|| anyhow!("S3MlpLayer missing up_hi_scale for cascade"))?;
        let (dn_buf, dn_off) = mlp
            .down_col_norm
            .as_ref()
            .ok_or_else(|| anyhow!("S3MlpLayer missing down_col_norm for cascade"))?;

        let h = mlp.gate.cols;
        let inter = mlp.gate.rows;
        let k1 = cfg.k1_for(inter);
        let k2 = cfg.k2_for(inter);
        let ema_buf = &scratch.ema_layers[layer_idx];

        // Stage 0: pack x_rot -> 1-bit signs + 128-group scales
        let qx_p = S3QuantX1BitParams {
            k: h as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            &self.quant_x_1bit,
            &[
                (x_rot, x_rot_off),
                (scratch.x_bits.raw(), 0),
                (scratch.x_gscale.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&qx_p))],
            ((h / S3_GROUP_SIZE).div_ceil(4), 1, 1),
            (128, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Stage 1a: 1-bit hi_plane XNOR-popcount screen + Moving Markov EMA update
        let scr_p = S3Hi1ScreenParams {
            m: inter as u32,
            k: h as u32,
            k1: k1 as u32,
            reset_ema: u32::from(scratch.step_counter == 0),
            ema_decay: cfg.ema_decay,
            ema_blend: cfg.ema_blend,
            has_up: u32::from(cfg.use_up_screen),
            has_dnorm: u32::from(cfg.use_down_norm),
        };
        MetalContext::dispatch_1d(
            enc,
            &self.hi1_popcnt_screen,
            &[
                (scratch.x_bits.raw(), 0),
                (scratch.x_gscale.raw(), 0),
                (mlp.gate.buf.raw(), mlp.gate.hi_off),
                (g_hs_buf.raw(), *g_hs_off),
                (mlp.up.buf.raw(), mlp.up.hi_off),
                (u_hs_buf.raw(), *u_hs_off),
                (dn_buf.raw(), *dn_off),
                (ema_buf.raw(), 0),
                (scratch.scores.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&scr_p))],
            (inter.div_ceil(16), 1, 1),
            (64, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Stage 1b: Single-TG exact-count Top-K1 selection (I -> K1)
        let tk1_p = S3TopKParams {
            total_n: inter as u32,
            k_out: k1 as u32,
            mode: 0,
            has_dnorm: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            &self.cascade_select_topk,
            &[
                (scratch.scores.raw(), 0),
                (scratch.cand_ids.raw(), 0), // unused in mode 0
                (dn_buf.raw(), *dn_off),
                (scratch.cand_ids.raw(), 0),
                (scratch.act_vals.raw(), 0), // unused in mode 0
            ],
            &[(5, bytemuck::bytes_of(&tk1_p))],
            (1, 1, 1),
            (512, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Stage 2a: Exact S3_G128 gate + up + SiLU(gate)*up on K1 candidates
        let gu_p = S3SparseGuParams {
            m: inter as u32,
            k: h as u32,
            k1: k1 as u32,
            pad0: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            &self.sparse_gu_exact,
            &[
                (x_rot, x_rot_off),
                (scratch.cand_ids.raw(), 0),
                (mlp.gate.buf.raw(), mlp.gate.lo_off),
                (mlp.gate.buf.raw(), mlp.gate.hi_off),
                (mlp.gate.buf.raw(), mlp.gate.sz_off),
                (mlp.up.buf.raw(), mlp.up.lo_off),
                (mlp.up.buf.raw(), mlp.up.hi_off),
                (mlp.up.buf.raw(), mlp.up.sz_off),
                (scratch.h_cand.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&gu_p))],
            (k1.div_ceil(8), 1, 1),
            (64, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Stage 2b: Exact |h| Top-K2 pruning (K1 -> K2)
        let tk2_p = S3TopKParams {
            total_n: k1 as u32,
            k_out: k2 as u32,
            mode: 1,
            has_dnorm: u32::from(cfg.use_down_norm),
        };
        MetalContext::dispatch_1d(
            enc,
            &self.cascade_select_topk,
            &[
                (scratch.h_cand.raw(), 0),
                (scratch.cand_ids.raw(), 0),
                (dn_buf.raw(), *dn_off),
                (scratch.act_ids.raw(), 0),
                (scratch.act_vals.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&tk2_p))],
            (1, 1, 1),
            (512, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Stage 3: Split-K 128B-coalesced S3_G128 sparse down_proj + fused inverse FWHT-128 reduce
        let splits: usize = if k2 >= 2048 { 8 } else if k2 >= 512 { 4 } else { 1 };
        let dn_p = S3SparseDownParams {
            h: h as u32,
            i: inter as u32,
            k2: k2 as u32,
            add_mode: 0,
        };
        let n_h_tgs = (h / S3_GROUP_SIZE).div_ceil(4);
        MetalContext::dispatch_2d(
            enc,
            &self.sparse_down_t1,
            &[
                (scratch.act_ids.raw(), 0),
                (scratch.act_vals.raw(), 0),
                (down_t.buf.raw(), down_t.lo_off),
                (down_t.buf.raw(), down_t.hi_off),
                (down_t.buf.raw(), down_t.sz_off),
                (scratch.down_part.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&dn_p))],
            (n_h_tgs, splits, 1),
            (128, 1, 1),
        );
        MetalContext::barrier_all(enc);
        let red_p = S3SparseDownParams {
            h: h as u32,
            i: inter as u32,
            k2: splits as u32,
            add_mode: u32::from(add_mode),
        };
        MetalContext::dispatch_1d(
            enc,
            &self.sparse_down_reduce,
            &[(scratch.down_part.raw(), 0), (y, y_off)],
            &[(2, bytemuck::bytes_of(&red_p))],
            (n_h_tgs, 1, 1),
            (128, 1, 1),
        );
        Ok(())
    }
}

// =============================================================================
// 5. Comprehensive Unit Tests, GPU Parity Suite & Glimmer Shape Microbench
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

    struct ScratchDirGuard(PathBuf);
    impl Drop for ScratchDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f32_unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
        }
        fn next_gaussian(&mut self) -> f32 {
            let u1 = self.next_f32_unit().max(1e-7);
            let u2 = self.next_f32_unit();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    fn silu_f32(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn snr_db(orig: &[f32], recon: &[f32]) -> f64 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&x, &y) in orig.iter().zip(recon.iter()) {
            sig += (x as f64) * (x as f64);
            let d = (x - y) as f64;
            err += d * d;
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn fwht128_orthogonality_and_involution() {
        let mut rng = Lcg::new(0x1234_5678_9ABC_DEF0);
        let n = 512;
        let w: Vec<f32> = (0..n).map(|_| rng.next_gaussian()).collect();
        let x: Vec<f32> = (0..n).map(|_| rng.next_gaussian()).collect();

        let orig_dot: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64) * (b as f64)).sum();

        let mut w_rot = w.clone();
        let mut x_rot = x.clone();
        fwht128_cpu_inplace(&mut w_rot);
        fwht128_cpu_inplace(&mut x_rot);

        let rot_dot: f64 = w_rot
            .iter()
            .zip(&x_rot)
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        assert!(
            (orig_dot - rot_dot).abs() < 1e-4,
            "FWHT-128 inner product mismatch: orig={orig_dot}, rot={rot_dot}"
        );

        fwht128_cpu_inplace(&mut w_rot);
        let max_err = w
            .iter()
            .zip(&w_rot)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "FWHT-128 involution max_err={max_err}");
    }

    #[test]
    fn s3_ols_quantization_snr_and_exact_bitplane_roundtrip() {
        let mut rng = Lcg::new(0xCAFE_BABE_1337_0001);
        let rows = 64;
        let cols = 512;

        // 1. Gaussian weights with heavy outlier channels (tests FWHT-128 outlier spreading + 3-step OLS)
        let mut w_gauss = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut v = rng.next_gaussian() * 0.04;
                if c % 64 == 7 {
                    v *= 6.0; // heavy outlier channel
                }
                w_gauss[r * cols + c] = v;
            }
        }
        let packed = pack_matrix_s3_g128(&w_gauss, rows, cols).unwrap();
        assert_eq!(packed.total_weight_bytes(), rows * (cols / 128) * 52);

        let mut recon = vec![0.0f32; rows * cols];
        let n_groups = cols / 128;
        for r in 0..rows {
            unpack_row_s3_g128_soa(
                &packed.lo[r * n_groups * 8..(r + 1) * n_groups * 8],
                &packed.hi[r * n_groups * 4..(r + 1) * n_groups * 4],
                &packed.sz[r * n_groups..(r + 1) * n_groups],
                &mut recon[r * cols..(r + 1) * cols],
            );
        }
        let gauss_snr = snr_db(&w_gauss, &recon);
        // Theoretical uniform 3-bit Gaussian optimum is 14.27 dB (and FWHT spreads outliers cleanly)
        assert!(
            gauss_snr > 14.0,
            "Expected Gaussian+outlier FWHT-128 + 3-step OLS SNR > 14.0 dB, got {gauss_snr:.2} dB"
        );

        // Compare against naive min-max 3-bit without FWHT-128 / OLS
        let mut naive = vec![0.0f32; rows * cols];
        for (src, dst) in w_gauss.chunks_exact(128).zip(naive.chunks_exact_mut(128)) {
            let vmin = src.iter().copied().fold(f32::INFINITY, f32::min);
            let vmax = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = (vmax - vmin) / 7.0;
            for i in 0..128 {
                let q = ((src[i] - vmin) / sc).round().clamp(0.0, 7.0);
                dst[i] = vmin + q * sc;
            }
        }
        let naive_snr = snr_db(&w_gauss, &naive);
        assert!(
            gauss_snr > naive_snr + 3.0,
            "S3 FWHT+OLS ({gauss_snr:.2} dB) must vastly beat naive min-max ({naive_snr:.2} dB)"
        );

        // 2. Uniform weights: 3-bit uniform grid achieves > 17.0 dB SNR
        let w_unif: Vec<f32> = (0..128 * 32)
            .map(|_| rng.next_f32_unit() * 2.0 - 1.0)
            .collect();
        // Test pure 3-step OLS on a uniform block directly (pre-rotated so FWHT yields uniform)
        let mut w_unif_pre = w_unif.clone();
        fwht128_cpu_inplace(&mut w_unif_pre);
        let packed_u = pack_matrix_s3_g128(&w_unif_pre, 32, 128).unwrap();
        let mut recon_u = vec![0.0f32; 32 * 128];
        for r in 0..32 {
            unpack_row_s3_g128_soa(
                &packed_u.lo[r * 8..(r + 1) * 8],
                &packed_u.hi[r * 4..(r + 1) * 4],
                &packed_u.sz[r..r + 1],
                &mut recon_u[r * 128..(r + 1) * 128],
            );
        }
        let unif_snr = snr_db(&w_unif_pre, &recon_u);
        assert!(
            unif_snr > 17.5,
            "Expected 3-step OLS SNR > 17.5 dB on uniform rotated weights, got {unif_snr:.2} dB"
        );

        // 3. Exact 8-level codebook roundtrip: exact binary FP16 8-level grid recovers cleanly
        let mut exact_rot = vec![0.0f32; 128];
        for i in 0..128 {
            exact_rot[i] = -0.875 + 0.25 * ((i % 8) as f32);
        }
        let mut exact_in = exact_rot.clone();
        fwht128_cpu_inplace(&mut exact_in);
        let mut lo = vec![0u32; 8];
        let mut hi = vec![0u32; 4];
        let mut sz = vec![0u32; 1];
        pack_row_s3_g128_soa(&exact_in, &mut lo, &mut hi, &mut sz);
        let mut exact_out = vec![0.0f32; 128];
        unpack_row_s3_g128_soa(&lo, &hi, &sz, &mut exact_out);
        let max_rt_err = exact_in
            .iter()
            .zip(&exact_out)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_rt_err < 2e-3,
            "Exact 8-level bitplane roundtrip error too high: {max_rt_err}"
        );
    }

    #[test]
    fn pewters3_disk_cache_save_and_zero_copy_load() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("s3_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let _guard = ScratchDirGuard(dir.clone());

        let mut rng = Lcg::new(0x5333_CACE_0001);
        let h = 256usize;
        let inter = 512usize;
        let q_dim = 256usize;
        let kv_dim = 128usize;

        let make_mat = |rng: &mut Lcg, r: usize, c: usize| -> PackedS3MatrixHost {
            let w: Vec<f32> = (0..r * c).map(|_| rng.next_gaussian() * 0.05).collect();
            pack_matrix_s3_g128(&w, r, c).unwrap()
        };

        let mut host_layers = Vec::new();
        for _ in 0..2 {
            let down_f32: Vec<f32> = (0..h * inter).map(|_| rng.next_gaussian() * 0.05).collect();
            let ffn_down = pack_matrix_s3_g128(&down_f32, h, inter).unwrap();
            let ffn_down_t = pack_down_s3_g128_transposed(&down_f32, h, inter).unwrap();
            host_layers.push(PackedS3LayerHost {
                attn_q: make_mat(&mut rng, q_dim, h),
                attn_k: make_mat(&mut rng, kv_dim, h),
                attn_v: make_mat(&mut rng, kv_dim, h),
                attn_gate: make_mat(&mut rng, q_dim, h),
                attn_output: make_mat(&mut rng, h, q_dim),
                ffn_gate: make_mat(&mut rng, inter, h),
                ffn_up: make_mat(&mut rng, inter, h),
                ffn_down,
                ffn_down_t: Some(ffn_down_t),
            });
        }

        let cache_path = dir.join("tiny_model.pewters3");
        let fp = [0x42u8; 16];
        S3ModelPack::save_cache(&cache_path, &fp, h, inter, q_dim, kv_dim, true, &host_layers)
            .unwrap();

        // Fingerprint mismatch must be rejected
        let bad_fp = [0x99u8; 16];
        assert!(S3ModelPack::load_cache(&cache_path, Some(&bad_fp), &ctx.device).is_err());

        // Valid zero-copy load
        let loaded = S3ModelPack::load_cache(&cache_path, Some(&fp), &ctx.device).unwrap();
        assert_eq!(loaded.num_layers, 2);
        assert_eq!(loaded.hidden, h);
        assert_eq!(loaded.inter, inter);
        assert!(loaded.has_cascade);
        assert!(loaded.layers[0].mlp.supports_cascade());

        // Byte-exact comparison of layer 1 gate lo_plane + down_col_norm
        let l1_gate = &loaded.layers[1].mlp.gate;
        let raw_buf = l1_gate.buf.as_slice::<u8>(loaded.layers[1].resident_bytes);
        let mapped_lo = &raw_buf[l1_gate.lo_off..l1_gate.lo_off + host_layers[1].ffn_gate.lo_bytes()];
        assert_eq!(mapped_lo, bytemuck::cast_slice::<u32, u8>(&host_layers[1].ffn_gate.lo));

        let (dn_buf, dn_off) = loaded.layers[1].mlp.down_col_norm.as_ref().unwrap();
        let mapped_dn = &dn_buf.as_slice::<u8>(loaded.layers[1].resident_bytes)
            [*dn_off..*dn_off + inter * 4];
        assert_eq!(
            mapped_dn,
            bytemuck::cast_slice::<f32, u8>(&host_layers[1].ffn_down_t.as_ref().unwrap().row_l2_norm)
        );
    }

    #[test]
    fn metal_s3_gpu_kernels_exact_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let pipes = S3Pipelines::compile(&mut ctx, None).expect("compile s3_gemv.metal");
        let mut rng = Lcg::new(0xBEEF_1234_ABCD_5678);

        let h = 512usize;
        let inter = 1024usize;

        // 1. Test s3_fwht128_vec parity (out-of-place and in-place)
        let b_fwht = 4usize;
        let x_f32: Vec<f32> = (0..b_fwht * h).map(|_| rng.next_gaussian()).collect();
        let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut x_cpu_rot: Vec<f32> = x_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        fwht128_cpu_inplace(&mut x_cpu_rot);

        let x_in_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16).unwrap();
        let x_out_buf = MtlBuffer::alloc(&ctx.device, b_fwht * h * 2).unwrap();
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        pipes.encode_fwht128(&enc, x_in_buf.raw(), 0, x_out_buf.raw(), 0, b_fwht, h);
        enc.endEncoding();
        cb.commit();
        ctx.wait_cb(&cb);

        let gpu_rot: Vec<f32> = x_out_buf
            .as_slice::<u16>(b_fwht * h)
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        assert!(
            cosine_sim(&x_cpu_rot, &gpu_rot) > 0.99995,
            "s3_fwht128_vec parity failed: cos={}",
            cosine_sim(&x_cpu_rot, &gpu_rot)
        );

        // In-place roundtrip H(H(x)) == x on GPU
        let cb2 = ctx.new_command_buffer();
        let enc2 = MetalContext::new_serial_encoder(&cb2);
        pipes.encode_fwht128(&enc2, x_out_buf.raw(), 0, x_out_buf.raw(), 0, b_fwht, h);
        enc2.endEncoding();
        cb2.commit();
        ctx.wait_cb(&cb2);
        let gpu_rt: Vec<f32> = x_out_buf
            .as_slice::<u16>(b_fwht * h)
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        let x_bf16_f32: Vec<f32> = x_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        assert!(
            cosine_sim(&x_bf16_f32, &gpu_rt) > 0.9999,
            "s3_fwht128_vec in-place involution failed"
        );

        // 2. Test s3_g128_gemv_t1 (add_mode 0 & 1), s3_g128_gemv_t24 (B=2,4,6), s3_g128_gemm_prefill (B=36)
        let w_gate_f32: Vec<f32> = (0..inter * h).map(|_| rng.next_gaussian() * 0.04).collect();
        let w_up_f32: Vec<f32> = (0..inter * h).map(|_| rng.next_gaussian() * 0.04).collect();
        let w_down_f32: Vec<f32> = (0..h * inter).map(|_| rng.next_gaussian() * 0.04).collect();

        let host_gate = pack_matrix_s3_g128(&w_gate_f32, inter, h).unwrap();
        let host_up = pack_matrix_s3_g128(&w_up_f32, inter, h).unwrap();
        let host_down = pack_matrix_s3_g128(&w_down_f32, h, inter).unwrap();
        let host_down_t = pack_down_s3_g128_transposed(&w_down_f32, h, inter).unwrap();

        // Exact dequantized CPU reference weights (isolating kernel precision from 3-bit quantization)
        let dequant_host = |m: &PackedS3MatrixHost| -> Vec<f32> {
            let mut out = vec![0.0f32; m.rows * m.cols];
            let ng = m.cols / 128;
            for r in 0..m.rows {
                unpack_row_s3_g128_soa(
                    &m.lo[r * ng * 8..(r + 1) * ng * 8],
                    &m.hi[r * ng * 4..(r + 1) * ng * 4],
                    &m.sz[r * ng..(r + 1) * ng],
                    &mut out[r * m.cols..(r + 1) * m.cols],
                );
            }
            out
        };
        let dq_gate = dequant_host(&host_gate);
        let dq_up = dequant_host(&host_up);
        let dq_down = dequant_host(&host_down);

        let gpu_gate = S3Linear::from_host(&ctx.device, &host_gate).unwrap();
        let gpu_up = S3Linear::from_host(&ctx.device, &host_up).unwrap();
        let gpu_down = S3Linear::from_host(&ctx.device, &host_down).unwrap();
        let gpu_down_t = S3Linear::from_host(&ctx.device, &host_down_t).unwrap();

        for &batch in &[1usize, 2, 4, 6, 36] {
            let xb_f32: Vec<f32> = (0..batch * h).map(|_| rng.next_gaussian()).collect();
            let xb_bf16: Vec<u16> = xb_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let xb_q: Vec<f32> = xb_bf16.iter().map(|&u| bf16_to_f32(u)).collect();

            let mut ref_y = vec![0.0f32; batch * inter];
            for t in 0..batch {
                for r in 0..inter {
                    let mut s = 0.0f32;
                    for c in 0..h {
                        s += dq_gate[r * h + c] * xb_q[t * h + c];
                    }
                    ref_y[t * inter + r] = s;
                }
            }

            let x_buf = MtlBuffer::from_slice(&ctx.device, &xb_bf16).unwrap();
            let x_rot = MtlBuffer::alloc(&ctx.device, batch * h * 2).unwrap();
            let y_buf = MtlBuffer::alloc(&ctx.device, batch * inter * 2).unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            pipes.encode_fwht128(&enc, x_buf.raw(), 0, x_rot.raw(), 0, batch, h);
            MetalContext::barrier_all(&enc);
            pipes.encode_linear(&enc, x_rot.raw(), 0, &gpu_gate, y_buf.raw(), 0, batch, false);
            enc.endEncoding();
            cb.commit();
            ctx.wait_cb(&cb);

            let gpu_y: Vec<f32> = y_buf
                .as_slice::<u16>(batch * inter)
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();
            let cs = cosine_sim(&ref_y, &gpu_y);
            assert!(
                cs > 0.9999,
                "S3 GEMV/GEMM parity failed at B={batch}: cos_sim={cs}"
            );

            // Check add_mode == true doubles the output
            let cb_add = ctx.new_command_buffer();
            let enc_add = MetalContext::new_serial_encoder(&cb_add);
            pipes.encode_linear(&enc_add, x_rot.raw(), 0, &gpu_gate, y_buf.raw(), 0, batch, true);
            enc_add.endEncoding();
            cb_add.commit();
            ctx.wait_cb(&cb_add);

            let gpu_y2: Vec<f32> = y_buf
                .as_slice::<u16>(batch * inter)
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();
            let ref_y2: Vec<f32> = ref_y.iter().map(|&v| v * 2.0).collect();
            assert!(
                cosine_sim(&ref_y2, &gpu_y2) > 0.9998,
                "S3 add_mode failed at B={batch}"
            );
        }

        // 3. Test s3_g128_swiglu_pair_t1 AND full 4-stage Cascade (100% exact & 40% sparse)
        let x1_f32: Vec<f32> = (0..h).map(|_| rng.next_gaussian()).collect();
        let x1_bf16: Vec<u16> = x1_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let x1_q: Vec<f32> = x1_bf16.iter().map(|&u| bf16_to_f32(u)).collect();

        let mut ref_mid = vec![0.0f32; inter];
        for r in 0..inter {
            let mut sg = 0.0f32;
            let mut su = 0.0f32;
            for c in 0..h {
                sg += dq_gate[r * h + c] * x1_q[c];
                su += dq_up[r * h + c] * x1_q[c];
            }
            ref_mid[r] = silu_f32(sg) * su;
        }
        let mut ref_mlp_out = vec![0.0f32; h];
        for r in 0..h {
            let mut s = 0.0f32;
            for c in 0..inter {
                s += dq_down[r * inter + c] * ref_mid[c];
            }
            ref_mlp_out[r] = s;
        }

        let x1_buf = MtlBuffer::from_slice(&ctx.device, &x1_bf16).unwrap();
        let mut scratch = S3CascadeScratch::new(&ctx.device, 1, h, inter, 16).unwrap();
        let mid_buf = MtlBuffer::alloc(&ctx.device, inter * 2).unwrap();
        let out_buf = MtlBuffer::alloc(&ctx.device, h * 2).unwrap();

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        pipes.encode_fwht128(&enc, x1_buf.raw(), 0, scratch.x_rot.raw(), 0, 1, h);
        MetalContext::barrier_all(&enc);
        pipes.encode_swiglu_pair_t1(
            &enc,
            scratch.x_rot.raw(),
            0,
            &gpu_gate,
            &gpu_up,
            mid_buf.raw(),
            0,
            false,
        );
        enc.endEncoding();
        cb.commit();
        ctx.wait_cb(&cb);

        let gpu_mid: Vec<f32> = mid_buf
            .as_slice::<u16>(inter)
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        assert!(
            cosine_sim(&ref_mid, &gpu_mid) > 0.9998,
            "s3_g128_swiglu_pair_t1 parity failed: cos={}",
            cosine_sim(&ref_mid, &gpu_mid)
        );

        // Full 4-stage Cascade at 100% (K1 = I, K2 = I) must match dense MLP output!
        let g_hs = MtlBuffer::from_slice(&ctx.device, &host_gate.hi_scale).unwrap();
        let u_hs = MtlBuffer::from_slice(&ctx.device, &host_up.hi_scale).unwrap();
        let d_nrm = MtlBuffer::from_slice(&ctx.device, &host_down_t.row_l2_norm).unwrap();
        let mlp_layer = S3MlpLayer {
            gate: gpu_gate,
            up: gpu_up,
            down: gpu_down,
            down_t: Some(gpu_down_t),
            gate_hi_scale: Some((g_hs, 0)),
            up_hi_scale: Some((u_hs, 0)),
            down_col_norm: Some((d_nrm, 0)),
        };

        let cfg_full = CascadeConfig::from_pct(100);
        let cb_c100 = ctx.new_command_buffer();
        let enc_c100 = MetalContext::new_serial_encoder(&cb_c100);
        pipes
            .encode_mlp_cascade_t1(
                &enc_c100,
                scratch.x_rot.raw(),
                0,
                &mlp_layer,
                0,
                out_buf.raw(),
                0,
                false,
                &cfg_full,
                &scratch,
            )
            .unwrap();
        enc_c100.endEncoding();
        cb_c100.commit();
        ctx.wait_cb(&cb_c100);
        scratch.advance_step();

        let gpu_c100: Vec<f32> = out_buf
            .as_slice::<u16>(h)
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        // Compare against exact 3-bit down_t vs exact 3-bit down (different FWHT axis -> cos_sim > 0.96)
        let cs_c100 = cosine_sim(&ref_mlp_out, &gpu_c100);
        assert!(
            cs_c100 > 0.96,
            "Cascade 100% vs dense MLP parity too low: cos_sim={cs_c100}"
        );

        // Cascade at 40% (Stage-1 1-bit popcnt + Moving Markov EMA + Stage-2b exact |h| pruning)
        let cfg_40 = CascadeConfig::from_pct(40);
        let cb_c40 = ctx.new_command_buffer();
        let enc_c40 = MetalContext::new_serial_encoder(&cb_c40);
        pipes
            .encode_mlp_cascade_t1(
                &enc_c40,
                scratch.x_rot.raw(),
                0,
                &mlp_layer,
                0,
                out_buf.raw(),
                0,
                false,
                &cfg_40,
                &scratch,
            )
            .unwrap();
        enc_c40.endEncoding();
        cb_c40.commit();
        ctx.wait_cb(&cb_c40);

        let gpu_c40: Vec<f32> = out_buf
            .as_slice::<u16>(h)
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        // Top-40% SwiGLU neurons capture the vast majority of MLP output energy!
        let cs_c40 = cosine_sim(&gpu_c100, &gpu_c40);
        assert!(
            cs_c40 > 0.78,
            "Cascade 40% energy recovery too low: cos_sim={cs_c40}"
        );
        // Verify EMA buffer was populated with positive neuron scores
        let ema_sum: f32 = scratch.ema_layers[0].as_slice::<f32>(inter).iter().sum();
        assert!(ema_sum > 0.0, "Moving Markov EMA buffer remained zero");
    }

    #[test]
    fn metal_s3_glimmer_shapes_microbench() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        let pipes = S3Pipelines::compile(&mut ctx, None).expect("compile s3_gemv.metal");

        // Exact Muse Glimmer 1.5-30B MLP shapes: H = 6656, I = 19968
        let h = 6656usize;
        let inter = 19968usize;
        let ng_h = h / S3_GROUP_SIZE;
        let ng_i = inter / S3_GROUP_SIZE;

        // Fast synthetic valid S3_G128 buffers at full Glimmer shapes (avoids slow RNG packing)
        let make_synth_s3 = |rows: usize, cols: usize| -> S3Linear {
            let ng = cols / S3_GROUP_SIZE;
            let lo_bytes = rows * ng * S3_LO_U32_PER_GROUP * 4;
            let hi_bytes = rows * ng * S3_HI_U32_PER_GROUP * 4;
            let sz_bytes = rows * ng * 4;
            let lo_off = 0usize;
            let hi_off = align_up(lo_off + lo_bytes, S3_PLANE_ALIGN);
            let sz_off = align_up(hi_off + hi_bytes, S3_PLANE_ALIGN);
            let total = align_up(sz_off + sz_bytes, S3_PLANE_ALIGN);
            let buf = MtlBuffer::alloc(&ctx.device, total).unwrap();
            // Fill scales with valid normal FP16 (scale=0.01, zero=-0.035)
            let sz_u32 = (f16::from_f32(0.01).to_bits() as u32)
                | ((f16::from_f32(-0.035).to_bits() as u32) << 16);
            let dst = buf.as_mut_slice::<u8>(total);
            let sz_slice: &mut [u32] =
                bytemuck::cast_slice_mut(&mut dst[sz_off..sz_off + sz_bytes]);
            sz_slice.fill(sz_u32);
            let hi_slice: &mut [u32] =
                bytemuck::cast_slice_mut(&mut dst[hi_off..hi_off + hi_bytes]);
            for (i, w) in hi_slice.iter_mut().enumerate() {
                *w = (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
            }
            S3Linear {
                buf,
                lo_off,
                hi_off,
                sz_off,
                rows,
                cols,
            }
        };

        let gate = make_synth_s3(inter, h);
        let up = make_synth_s3(inter, h);
        let down = make_synth_s3(h, inter);
        let down_t = make_synth_s3(inter, h);
        let g_hs = MtlBuffer::from_slice(&ctx.device, &vec![0.02f32; inter]).unwrap();
        let u_hs = MtlBuffer::from_slice(&ctx.device, &vec![0.02f32; inter]).unwrap();
        let d_nrm = MtlBuffer::from_slice(&ctx.device, &vec![1.0f32; inter]).unwrap();
        let mlp = S3MlpLayer {
            gate: gate.clone(),
            up: up.clone(),
            down: down.clone(),
            down_t: Some(down_t),
            gate_hi_scale: Some((g_hs, 0)),
            up_hi_scale: Some((u_hs, 0)),
            down_col_norm: Some((d_nrm, 0)),
        };

        let mut scratch = S3CascadeScratch::new(&ctx.device, 1, h, inter, 64).unwrap();
        // Seed x_rot with non-zero BF16 activations
        let x_bf = scratch.x_rot.as_mut_slice::<u16>(64 * h);
        for (i, v) in x_bf.iter_mut().enumerate() {
            *v = f32_to_bf16_rne(((i % 19) as f32 - 9.0) * 0.1);
        }
        let y_inter = MtlBuffer::alloc(&ctx.device, 64 * inter * 2).unwrap();
        let y_h = MtlBuffer::alloc(&ctx.device, 64 * h * 2).unwrap();

        let weight_mb = (inter * ng_h * 52) as f64 / 1e6;
        let iters = 15usize;

        // Helper: amortize host CB commit overhead by encoding `iters` dispatches in ONE CB
        let bench_cb = |name: &str, bytes_per_iter: f64, f: &mut dyn FnMut(&ProtocolObject<dyn MTLComputeCommandEncoder>)| -> f64 {
            // Warmup (ramp GPU clocks & fault pages)
            let cb_w = ctx.new_command_buffer();
            let enc_w = MetalContext::new_serial_encoder(&cb_w);
            for _ in 0..4 {
                f(&enc_w);
                MetalContext::barrier_all(&enc_w);
            }
            enc_w.endEncoding();
            cb_w.commit();
            ctx.wait_cb(&cb_w);

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            for _ in 0..iters {
                f(&enc);
                MetalContext::barrier_all(&enc);
            }
            enc.endEncoding();
            let t0 = Instant::now();
            cb.commit();
            ctx.wait_cb(&cb);
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs = (bytes_per_iter / 1e9) / (ms / 1e3);
            eprintln!("  [s3_bench] {name:<22}: {ms:6.3} ms ({gbs:5.1} GB/s)");
            ms
        };

        let t1_ms = bench_cb("gemv_t1 [19968x6656]", weight_mb * 1e6, &mut |enc| {
            pipes.encode_linear(enc, scratch.x_rot.raw(), 0, &gate, y_inter.raw(), 0, 1, false);
        });
        let t4_ms = bench_cb("gemv_t24 B=4", weight_mb * 1e6, &mut |enc| {
            pipes.encode_linear(enc, scratch.x_rot.raw(), 0, &gate, y_inter.raw(), 0, 4, false);
        });
        let pp64_ms = bench_cb("gemm_prefill B=64", weight_mb * 1e6, &mut |enc| {
            pipes.encode_linear(enc, scratch.x_rot.raw(), 0, &gate, y_inter.raw(), 0, 64, false);
        });
        let pp64_tflops = (2.0 * 64.0 * inter as f64 * h as f64) / (pp64_ms * 1e9);

        let dense_mlp_ms = bench_cb("dense MLP (g+u+dn)", 3.0 * weight_mb * 1e6, &mut |enc| {
            pipes.encode_swiglu_pair_t1(
                enc,
                scratch.x_rot.raw(),
                0,
                &mlp.gate,
                &mlp.up,
                y_inter.raw(),
                0,
                false,
            );
            MetalContext::barrier_all(enc);
            pipes.encode_fwht128(enc, y_inter.raw(), 0, y_inter.raw(), 0, 1, inter);
            MetalContext::barrier_all(enc);
            pipes.encode_linear(enc, y_inter.raw(), 0, &mlp.down, y_h.raw(), 0, 1, false);
        });

        let cfg35 = CascadeConfig::from_pct(35);
        let k1_35 = cfg35.k1_for(inter);
        let k2_35 = cfg35.k2_for(inter);
        let cas35_bytes = (inter * (h / 8) * 2) as f64
            + (k1_35 * ng_h * 52 * 2) as f64
            + (k2_35 * ng_h * 52) as f64;
        let cas35_ms = bench_cb("cascade35 MLP (full)", cas35_bytes, &mut |enc| {
            pipes
                .encode_mlp_cascade_t1(
                    enc,
                    scratch.x_rot.raw(),
                    0,
                    &mlp,
                    0,
                    y_h.raw(),
                    0,
                    false,
                    &cfg35,
                    &scratch,
                )
                .unwrap();
        });
        // Per-stage cascade breakdown
        let _ = bench_cb("  cas: hi1_screen", (inter * (h / 8) * 2) as f64, &mut |enc| {
            let scr_p = S3Hi1ScreenParams {
                m: inter as u32,
                k: h as u32,
                k1: k1_35 as u32,
                reset_ema: 0,
                ema_decay: 0.70,
                ema_blend: 0.20,
                has_up: 1,
                has_dnorm: 1,
            };
            let (g_hs_b, g_hs_o) = mlp.gate_hi_scale.as_ref().unwrap();
            let (u_hs_b, u_hs_o) = mlp.up_hi_scale.as_ref().unwrap();
            let (dn_b, dn_o) = mlp.down_col_norm.as_ref().unwrap();
            MetalContext::dispatch_1d(
                enc,
                &pipes.hi1_popcnt_screen,
                &[
                    (scratch.x_bits.raw(), 0),
                    (scratch.x_gscale.raw(), 0),
                    (mlp.gate.buf.raw(), mlp.gate.hi_off),
                    (g_hs_b.raw(), *g_hs_o),
                    (mlp.up.buf.raw(), mlp.up.hi_off),
                    (u_hs_b.raw(), *u_hs_o),
                    (dn_b.raw(), *dn_o),
                    (scratch.ema_layers[0].raw(), 0),
                    (scratch.scores.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&scr_p))],
                (inter.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        });
        let _ = bench_cb("  cas: sparse_gu", (k1_35 * ng_h * 52 * 2) as f64, &mut |enc| {
            let gu_p = S3SparseGuParams { m: inter as u32, k: h as u32, k1: k1_35 as u32, pad0: 0 };
            MetalContext::dispatch_1d(
                enc,
                &pipes.sparse_gu_exact,
                &[
                    (scratch.x_rot.raw(), 0),
                    (scratch.cand_ids.raw(), 0),
                    (mlp.gate.buf.raw(), mlp.gate.lo_off),
                    (mlp.gate.buf.raw(), mlp.gate.hi_off),
                    (mlp.gate.buf.raw(), mlp.gate.sz_off),
                    (mlp.up.buf.raw(), mlp.up.lo_off),
                    (mlp.up.buf.raw(), mlp.up.hi_off),
                    (mlp.up.buf.raw(), mlp.up.sz_off),
                    (scratch.h_cand.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&gu_p))],
                (k1_35.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
        });
        let _ = bench_cb("  cas: sparse_down", (k2_35 * ng_h * 52) as f64, &mut |enc| {
            let dn_p = S3SparseDownParams { h: h as u32, i: inter as u32, k2: k2_35 as u32, add_mode: 0 };
            let dt = mlp.down_t.as_ref().unwrap();
            let n_h_tgs = (h / S3_GROUP_SIZE).div_ceil(4);
            MetalContext::dispatch_2d(
                enc,
                &pipes.sparse_down_t1,
                &[
                    (scratch.act_ids.raw(), 0),
                    (scratch.act_vals.raw(), 0),
                    (dt.buf.raw(), dt.lo_off),
                    (dt.buf.raw(), dt.hi_off),
                    (dt.buf.raw(), dt.sz_off),
                    (scratch.down_part.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&dn_p))],
                (n_h_tgs, 8, 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(enc);
            let red_p = S3SparseDownParams { h: h as u32, i: inter as u32, k2: 8, add_mode: 0 };
            MetalContext::dispatch_1d(
                enc,
                &pipes.sparse_down_reduce,
                &[(scratch.down_part.raw(), 0), (y_h.raw(), 0)],
                &[(2, bytemuck::bytes_of(&red_p))],
                (n_h_tgs, 1, 1),
                (128, 1, 1),
            );
        });
        scratch.advance_step();

        let _ = ng_i;
        eprintln!(
            "[s3_bench {}] summary: t1={t1_ms:.3}ms, t4={t4_ms:.3}ms, pp64={pp64_ms:.3}ms ({pp64_tflops:.2} TFLOPS), \
             dense_mlp={dense_mlp_ms:.3}ms, cascade35={cas35_ms:.3}ms ({:.2}x)",
            ctx.device_name(),
            dense_mlp_ms / cas35_ms
        );
        assert!(t1_ms > 0.0 && dense_mlp_ms > 0.0 && cas35_ms > 0.0);
    }
}
