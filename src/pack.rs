use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde::Deserialize;

use crate::format::{
    EXPERT_DN_HI_OFF, EXPERT_DN_LO_OFF, EXPERT_DN_SC_OFF, EXPERT_GU_HI_OFF, EXPERT_GU_LO_OFF,
    EXPERT_GU_SC_OFF, EXPERT_STRIDE_BYTES, LAYER_EXPERTS_BYTES, PAGE_ALIGN, PUPBIN_MAGIC,
    PUPBIN_VERSION, PUPBIN_VERSION_V2, PupBinManifest, TensorLoc,
};

/// Deterministic SplitMix64 seed for Hadamard-Q4 Rademacher sign vector (`signs_128`).
pub const HADAMARD_SIGNS_SEED: u64 = 0x5055_5053_0000_0128;

/// Configuration options for `.pupbin` v1/v2 packing.
#[derive(Debug, Clone)]
pub struct PackOptions {
    /// Bit-width for dense target projections (GDN, QSA, HC, PLE, MoE shared expert): `8`, `6`, or `4`.
    pub dense_bits: u8,
    /// Bit-width for `lm_head`: `8` or `6`.
    pub lm_head_bits: u8,
    /// Bit-width for `embed`: `8` or `6`.
    pub embed_bits: u8,
    /// Bit-width for DFlash2 projections (`fc`, `qkv`, `o`, `gate_up`, `down`): `8` or `4`.
    pub dflash_bits: u8,
    /// When true (`dense_bits == 4`), pre-rotate dense Q4 weights by `H_128 * diag(signs_128)`.
    pub hadamard_q4: bool,
    /// Place `embed.*` in a separate 4 KB-aligned section outside `shared_buf` (`.pupbin` v2).
    pub separate_embed: bool,
    /// Optional cap on the number of transformer layers packed.
    pub max_layers: Option<usize>,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            dense_bits: 8,
            lm_head_bits: 8,
            embed_bits: 8,
            dflash_bits: 4,
            hadamard_q4: false,
            separate_embed: true,
            max_layers: None,
        }
    }
}

const TENSOR_ALIGN: u64 = 256;
const HEADER_RESERVE: u64 = 512 * 1024; // 512 KiB (exact multiple of 4096)

const DEFAULT_PUP_LEVELS: [f32; 4] = [
    -0.478_715_18,
    -0.108_357_97,
    0.310_255_97,
    0.838_942_8,
];

#[derive(Debug, Deserialize)]
struct PackMeta {
    #[serde(default)]
    levels: Option<Vec<f64>>,
    signs: HashMap<String, Vec<f32>>,
    shapes: HashMap<String, Vec<usize>>,
    files: Vec<String>,
    #[serde(default)]
    lookup_shape: Option<Vec<usize>>,
}

#[derive(Debug, Deserialize)]
struct ModelConfig {
    #[serde(default = "default_num_layers")]
    num_hidden_layers: usize,
    #[serde(default = "default_hidden_size")]
    hidden_size: usize,
    #[serde(default = "default_vocab_size")]
    vocab_size: usize,
    #[serde(default = "default_moe_inter")]
    moe_intermediate_size: usize,
    #[serde(default = "default_num_experts")]
    num_experts: usize,
}

fn default_num_layers() -> usize {
    40
}
fn default_hidden_size() -> usize {
    2048
}
fn default_vocab_size() -> usize {
    248_320
}
fn default_moe_inter() -> usize {
    512
}
fn default_num_experts() -> usize {
    256
}

#[derive(Debug, Deserialize)]
struct DFlashConfigJson {
    #[serde(default = "default_dflash_layers")]
    num_hidden_layers: usize,
}

fn default_dflash_layers() -> usize {
    5
}

/// Convert IEEE-754 `f32` to `bfloat16` bit pattern (`u16`) using round-to-nearest-even (RNE).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let lsb = (u >> 16) & 1;
    (u.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
}

/// Convert `bfloat16` bit pattern (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn align_up(val: u64, align: u64) -> u64 {
    val.div_ceil(align) * align
}

/// Build `[328, 4]` f16 step LUT matching `unpack.py` and `pup_kernels.py:build_pup_step_lut_f16`.
pub fn build_pup_step_lut_f16(levels: &[f32; 4]) -> Vec<u8> {
    let mut lut = vec![0u16; 328 * 4];
    for t_idx in 0..81usize {
        let mut v = t_idx;
        let mut trits = [0.0f64; 4];
        let mut nnz = 0usize;
        for j in 0..4 {
            let u = v % 3;
            v /= 3;
            trits[j] = (u as f64) - 1.0;
            if u != 1 {
                nnz += 1;
            }
        }
        let used = (nnz.max(1) as f64).sqrt();
        for (c, &lvl) in levels.iter().enumerate() {
            let step = (1.0 + (lvl as f64) / used).clamp(0.125, 2.0);
            let code9 = (t_idx << 2) | c;
            for j in 0..4 {
                let w = (trits[j] * step) as f32;
                lut[code9 * 4 + j] = f16::from_f32(w).to_bits();
            }
        }
    }
    let mut out = Vec::with_capacity(lut.len() * 2);
    for b in lut {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

/// Precomputed base-3 decode table: `BASE3_U8[byte][digit]` -> `{0, 1, 2}`.
fn build_base3_u8_table() -> [[u8; 5]; 256] {
    let mut tbl = [[0u8; 5]; 256];
    for (b, row) in tbl.iter_mut().enumerate() {
        let mut v = b;
        for slot in row.iter_mut() {
            *slot = (v % 3) as u8;
            v /= 3;
        }
    }
    tbl
}

struct MmapSafeTensors {
    mmap: Mmap,
    _file: File,
}

impl MmapSafeTensors {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open safetensors '{}'", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap safetensors '{}'", path.display()))?;
        Ok(Self { mmap, _file: file })
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.mmap).context("Failed to deserialize safetensors header")
    }
}

/// Read a safetensors tensor as `Vec<f32>`.
fn view_to_f32(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    match view.dtype() {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect()),
        other => bail!("Unsupported float dtype {other:?} in safetensors"),
    }
}

/// Convert a safetensors tensor to little-endian `f32` bytes.
fn view_to_f32_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    if view.dtype() == Dtype::F32 {
        return Ok(view.data().to_vec());
    }
    let vals = view_to_f32(view)?;
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Convert a safetensors tensor to `1.0 + f32` little-endian bytes (for zero-centered RMSNorm).
fn view_to_norm_p1_f32_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    let vals = view_to_f32(view)?;
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&(1.0f32 + v).to_le_bytes());
    }
    Ok(out)
}

/// Convert a safetensors tensor to little-endian `bf16` bytes.
fn view_to_bf16_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    if view.dtype() == Dtype::BF16 {
        return Ok(view.data().to_vec());
    }
    let vals = view_to_f32(view)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    Ok(out)
}

/// Convert a safetensors scale tensor to clamped (`>= 1e-8`) little-endian `f16` bytes.
fn view_to_clamped_f16_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    let data = view.data();
    match view.dtype() {
        Dtype::F16 => {
            let mut out = Vec::with_capacity(data.len());
            for c in data.chunks_exact(2) {
                let v = f16::from_le_bytes(c.try_into().unwrap()).to_f32().max(1e-8);
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(data.len());
            for c in data.chunks_exact(2) {
                let v = bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())).max(1e-8);
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity(data.len() / 2);
            for c in data.chunks_exact(4) {
                let v = f32::from_le_bytes(c.try_into().unwrap()).max(1e-8);
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("Unsupported scale dtype {other:?}"),
    }
}

/// Convert a safetensors integer tensor (`I64` or `I32`) to little-endian `i64` bytes.
fn view_to_i64_bytes(view: &TensorView<'_>) -> Result<Vec<u8>> {
    let data = view.data();
    match view.dtype() {
        Dtype::I64 => Ok(data.to_vec()),
        Dtype::I32 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for c in data.chunks_exact(4) {
                let v = i32::from_le_bytes(c.try_into().unwrap()) as i64;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        other => bail!("Unsupported int dtype {other:?}"),
    }
}

/// Read an integer tensor (`I64` / `I32` / `U32`) as `Vec<usize>`.
fn view_to_usize_vec(view: &TensorView<'_>) -> Result<Vec<usize>> {
    let data = view.data();
    match view.dtype() {
        Dtype::I64 => Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect()),
        Dtype::I32 => Ok(data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect()),
        Dtype::U32 => Ok(data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize)
            .collect()),
        other => bail!("Unsupported shape tensor dtype {other:?}"),
    }
}

/// Dequantize Q8 group-128 (`(q - 127) * max(s, 1e-8)`) to little-endian `bf16` bytes.
fn dequant_q8_to_bf16_bytes(q_u8: &[u8], s_view: &TensorView<'_>, rows: usize, cols: usize) -> Result<Vec<u8>> {
    if !cols.is_multiple_of(128) {
        bail!("Expected Q8 cols multiple of 128, got {cols}");
    }
    let n_groups = cols / 128;
    if q_u8.len() != rows * cols {
        bail!("Q8 q byte len {} != {} * {}", q_u8.len(), rows, cols);
    }
    let scales = view_to_f32(s_view)?;
    if scales.len() != rows * n_groups {
        bail!("Q8 scale count {} != {} * {}", scales.len(), rows, n_groups);
    }
    let mut out = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for g in 0..n_groups {
            let sc = scales[r * n_groups + g].max(1e-8);
            let base = r * cols + g * 128;
            for &qb in &q_u8[base..base + 128] {
                let val = ((qb as f32) - 127.0) * sc;
                out.extend_from_slice(&f32_to_bf16_rne(val).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Quantize a 2D float weight `[rows, cols]` (cols % 128 == 0) to Pack-of-Pups Q8 group-128:
/// `q = clamp(round(w / s) + 127, 0, 254)`, `s = max(max_abs / 127, 1e-8)` stored as `f16`.
fn quantize_f32_to_q8_g128(weights_f32: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("quantize_f32_to_q8_g128 requires cols % 128 == 0, got {cols}");
    }
    if weights_f32.len() != rows * cols {
        bail!(
            "Weight length {} != {} * {}",
            weights_f32.len(),
            rows,
            cols
        );
    }
    let n_groups = cols / 128;
    let mut q_out = vec![0u8; rows * cols];
    let mut s_out = vec![0u8; rows * n_groups * 2];

    q_out
        .par_chunks_exact_mut(cols)
        .zip(s_out.par_chunks_exact_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (q_row, s_row))| {
            let w_row = &weights_f32[r * cols..(r + 1) * cols];
            for g in 0..n_groups {
                let wg = &w_row[g * 128..(g + 1) * 128];
                let mut max_abs = 0.0f32;
                for &v in wg {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let s_raw = (max_abs / 127.0).max(1e-8);
                let s_h = f16::from_f32(s_raw);
                let s_eff = s_h.to_f32().max(1e-8);
                let inv_s = 1.0 / s_eff;
                let sb = s_h.to_le_bytes();
                s_row[g * 2] = sb[0];
                s_row[g * 2 + 1] = sb[1];

                let qg = &mut q_row[g * 128..(g + 1) * 128];
                for k in 0..128 {
                    let q = (wg[k] * inv_s).round() + 127.0;
                    qg[k] = q.clamp(0.0, 254.0) as u8;
                }
            }
        });

    Ok((q_out, s_out))
}

/// Generate deterministic Rademacher sign vector `signs_128` in `{-1.0, +1.0}` via SplitMix64.
pub fn generate_signs_128() -> [f32; 128] {
    let mut state = HADAMARD_SIGNS_SEED;
    let mut signs = [1.0f32; 128];
    for s in signs.iter_mut() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *s = if (z & 1) == 0 { 1.0 } else { -1.0 };
    }
    signs
}

/// Convert `signs_128` (`{-1.0, +1.0}`) to little-endian `f16` bytes (`256` B).
pub fn signs_128_to_f16_bytes(signs: &[f32; 128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    for &s in signs {
        out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    out
}

/// In-place orthonormal Sylvester Walsh-Hadamard transform of length 128 (`H_128 * 1/sqrt(128)`).
#[inline]
pub fn fwht_128_orthonormal(v: &mut [f32; 128]) {
    let mut len = 1usize;
    while len < 128 {
        let step = len * 2;
        for base in (0..128).step_by(step) {
            for j in 0..len {
                let a = v[base + j];
                let b = v[base + j + len];
                v[base + j] = a + b;
                v[base + j + len] = a - b;
            }
        }
        len = step;
    }
    let inv_sqrt_128 = (1.0f64 / 128.0f64.sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= inv_sqrt_128;
    }
}

/// Rotate a 128-element block in-place by `H_128 * diag(signs_128)`:
/// multiply elementwise by `signs_128`, then apply orthonormal FWHT-128.
#[inline]
pub fn rotate_block_128(v: &mut [f32; 128], signs: &[f32; 128]) {
    for i in 0..128 {
        v[i] *= signs[i];
    }
    fwht_128_orthonormal(v);
}

/// Quantize a single 128-element group to symmetric Q4_0 (`q in 1..=15`, dequant `(q - 8) * s`).
/// Writes 64 packed bytes into `q_dst` and 2 little-endian `f16` bytes into `s_dst`.
#[inline]
fn quantize_group128_q4(wg: &[f32; 128], q_dst: &mut [u8], s_dst: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in wg {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let s_raw = (amax / 7.0).max(1e-8);
    let s_h = f16::from_f32(s_raw);
    let s_eff = s_h.to_f32().max(1e-8);
    let inv_s = 1.0 / s_eff;
    let sb = s_h.to_le_bytes();
    s_dst[0] = sb[0];
    s_dst[1] = sb[1];

    for j in 0..64usize {
        let q0 = ((wg[2 * j] * inv_s).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
        let q1 = ((wg[2 * j + 1] * inv_s).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
        q_dst[j] = (q0 & 0xF) | ((q1 & 0xF) << 4);
    }
}

/// Quantize a single 128-element group to symmetric Q6_0 (`q in 1..=63`, dequant `(q - 32) * s`).
/// Writes 64 bytes into `ql_dst`, 32 bytes into `qh_dst`, and 2 little-endian `f16` bytes into `s_dst`.
#[inline]
fn quantize_group128_q6(wg: &[f32; 128], ql_dst: &mut [u8], qh_dst: &mut [u8], s_dst: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in wg {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let s_raw = (amax / 31.0).max(1e-8);
    let s_h = f16::from_f32(s_raw);
    let s_eff = s_h.to_f32().max(1e-8);
    let inv_s = 1.0 / s_eff;
    let sb = s_h.to_le_bytes();
    s_dst[0] = sb[0];
    s_dst[1] = sb[1];

    let mut q = [0u8; 128];
    for k in 0..128usize {
        q[k] = ((wg[k] * inv_s).round().clamp(-31.0, 31.0) as i32 + 32) as u8;
    }
    for j in 0..64usize {
        ql_dst[j] = (q[2 * j] & 0xF) | ((q[2 * j + 1] & 0xF) << 4);
    }
    for j in 0..32usize {
        qh_dst[j] = ((q[4 * j] >> 4) & 3)
            | (((q[4 * j + 1] >> 4) & 3) << 2)
            | (((q[4 * j + 2] >> 4) & 3) << 4)
            | (((q[4 * j + 3] >> 4) & 3) << 6);
    }
}

/// Quantize a 2D float weight `[rows, cols]` (`cols % 128 == 0`) to Q4_0 group-128,
/// optionally pre-rotating each 128-element block by `H_128 * diag(signs_128)`.
///
/// Returns `(q_u8: [rows, cols/2], s_f16: [rows, cols/128])`.
pub fn quantize_f32_to_q4_g128(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    hadamard_signs: Option<&[f32; 128]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("quantize_f32_to_q4_g128 requires cols % 128 == 0, got {cols}");
    }
    if weights_f32.len() != rows * cols {
        bail!(
            "Weight length {} != {} * {}",
            weights_f32.len(),
            rows,
            cols
        );
    }
    let n_groups = cols / 128;
    let q_row_bytes = cols / 2;
    let mut q_out = vec![0u8; rows * q_row_bytes];
    let mut s_out = vec![0u8; rows * n_groups * 2];

    q_out
        .par_chunks_exact_mut(q_row_bytes)
        .zip(s_out.par_chunks_exact_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (q_row, s_row))| {
            let w_row = &weights_f32[r * cols..(r + 1) * cols];
            let mut blk = [0.0f32; 128];
            for g in 0..n_groups {
                blk.copy_from_slice(&w_row[g * 128..(g + 1) * 128]);
                if let Some(signs) = hadamard_signs {
                    rotate_block_128(&mut blk, signs);
                }
                quantize_group128_q4(
                    &blk,
                    &mut q_row[g * 64..(g + 1) * 64],
                    &mut s_row[g * 2..(g + 1) * 2],
                );
            }
        });

    Ok((q_out, s_out))
}

/// Quantize a 2D float weight `[rows, cols]` (`cols % 128 == 0`) to Q6_0 group-128.
///
/// Returns `(ql_u8: [rows, cols/2], qh_u8: [rows, cols/4], s_f16: [rows, cols/128])`.
pub fn quantize_f32_to_q6_g128(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("quantize_f32_to_q6_g128 requires cols % 128 == 0, got {cols}");
    }
    if weights_f32.len() != rows * cols {
        bail!(
            "Weight length {} != {} * {}",
            weights_f32.len(),
            rows,
            cols
        );
    }
    let n_groups = cols / 128;
    let ql_row_bytes = cols / 2;
    let qh_row_bytes = cols / 4;
    let mut ql_out = vec![0u8; rows * ql_row_bytes];
    let mut qh_out = vec![0u8; rows * qh_row_bytes];
    let mut s_out = vec![0u8; rows * n_groups * 2];

    ql_out
        .par_chunks_exact_mut(ql_row_bytes)
        .zip(qh_out.par_chunks_exact_mut(qh_row_bytes))
        .zip(s_out.par_chunks_exact_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, ((ql_row, qh_row), s_row))| {
            let w_row = &weights_f32[r * cols..(r + 1) * cols];
            let mut blk = [0.0f32; 128];
            for g in 0..n_groups {
                blk.copy_from_slice(&w_row[g * 128..(g + 1) * 128]);
                quantize_group128_q6(
                    &blk,
                    &mut ql_row[g * 64..(g + 1) * 64],
                    &mut qh_row[g * 32..(g + 1) * 32],
                    &mut s_row[g * 2..(g + 1) * 2],
                );
            }
        });

    Ok((ql_out, qh_out, s_out))
}

/// Stream-requantize Q8 group-128 `(q8, s_f16)` directly to Q4_0 group-128 without allocating a full `f32` matrix.
fn requant_q8_to_q4_g128(
    q8: &[u8],
    s_f16: &[u8],
    rows: usize,
    cols: usize,
    hadamard_signs: Option<&[f32; 128]>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("requant_q8_to_q4_g128 requires cols % 128 == 0, got {cols}");
    }
    let n_groups = cols / 128;
    if q8.len() != rows * cols {
        bail!("Q8 q len {} != {} * {}", q8.len(), rows, cols);
    }
    if s_f16.len() != rows * n_groups * 2 {
        bail!("Q8 s len {} != {} * {} * 2", s_f16.len(), rows, n_groups);
    }
    let q_row_bytes = cols / 2;
    let mut q_out = vec![0u8; rows * q_row_bytes];
    let mut s_out = vec![0u8; rows * n_groups * 2];

    q_out
        .par_chunks_exact_mut(q_row_bytes)
        .zip(s_out.par_chunks_exact_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (q_row, s_row))| {
            let q8_row = &q8[r * cols..(r + 1) * cols];
            let s8_row = &s_f16[r * n_groups * 2..(r + 1) * n_groups * 2];
            let mut blk = [0.0f32; 128];
            for g in 0..n_groups {
                let sc = f16::from_le_bytes([s8_row[2 * g], s8_row[2 * g + 1]])
                    .to_f32()
                    .max(1e-8);
                let src = &q8_row[g * 128..(g + 1) * 128];
                for k in 0..128 {
                    blk[k] = ((src[k] as f32) - 127.0) * sc;
                }
                if let Some(signs) = hadamard_signs {
                    rotate_block_128(&mut blk, signs);
                }
                quantize_group128_q4(
                    &blk,
                    &mut q_row[g * 64..(g + 1) * 64],
                    &mut s_row[g * 2..(g + 1) * 2],
                );
            }
        });

    Ok((q_out, s_out))
}

/// Stream-requantize Q8 group-128 `(q8, s_f16)` directly to Q6_0 group-128 without allocating a full `f32` matrix.
fn requant_q8_to_q6_g128(
    q8: &[u8],
    s_f16: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("requant_q8_to_q6_g128 requires cols % 128 == 0, got {cols}");
    }
    let n_groups = cols / 128;
    if q8.len() != rows * cols {
        bail!("Q8 q len {} != {} * {}", q8.len(), rows, cols);
    }
    if s_f16.len() != rows * n_groups * 2 {
        bail!("Q8 s len {} != {} * {} * 2", s_f16.len(), rows, n_groups);
    }
    let ql_row_bytes = cols / 2;
    let qh_row_bytes = cols / 4;
    let mut ql_out = vec![0u8; rows * ql_row_bytes];
    let mut qh_out = vec![0u8; rows * qh_row_bytes];
    let mut s_out = vec![0u8; rows * n_groups * 2];

    ql_out
        .par_chunks_exact_mut(ql_row_bytes)
        .zip(qh_out.par_chunks_exact_mut(qh_row_bytes))
        .zip(s_out.par_chunks_exact_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, ((ql_row, qh_row), s_row))| {
            let q8_row = &q8[r * cols..(r + 1) * cols];
            let s8_row = &s_f16[r * n_groups * 2..(r + 1) * n_groups * 2];
            let mut blk = [0.0f32; 128];
            for g in 0..n_groups {
                let sc = f16::from_le_bytes([s8_row[2 * g], s8_row[2 * g + 1]])
                    .to_f32()
                    .max(1e-8);
                let src = &q8_row[g * 128..(g + 1) * 128];
                for k in 0..128 {
                    blk[k] = ((src[k] as f32) - 127.0) * sc;
                }
                quantize_group128_q6(
                    &blk,
                    &mut ql_row[g * 64..(g + 1) * 64],
                    &mut qh_row[g * 32..(g + 1) * 32],
                    &mut s_row[g * 2..(g + 1) * 2],
                );
            }
        });

    Ok((ql_out, qh_out, s_out))
}

/// Permute HC `input_mix_weight_up` rows from `[4, 2048, row_bytes]` -> `[2048, 4, row_bytes]`.
fn permute_hc_up_rows(data: &[u8], row_bytes: usize) -> Result<Vec<u8>> {
    if data.len() != 8192 * row_bytes {
        bail!(
            "Expected HC up byte length {}, got {}",
            8192 * row_bytes,
            data.len()
        );
    }
    let mut out = vec![0u8; data.len()];
    for col in 0..2048usize {
        for stream in 0..4usize {
            let src_row = stream * 2048 + col;
            let dst_row = col * 4 + stream;
            out[dst_row * row_bytes..(dst_row + 1) * row_bytes]
                .copy_from_slice(&data[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }
    }
    Ok(out)
}

/// Permute HC `input_mix_weight_up` from `[4, 2048, 256]` -> `[2048, 4, 256]` (and scales `[4, 2048, 2]` -> `[2048, 4, 2]`).
fn permute_hc_up(q_u8: &[u8], s_f16: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    Ok((permute_hc_up_rows(q_u8, 256)?, permute_hc_up_rows(s_f16, 4)?))
}

/// Helper for streaming 256-byte-aligned tensors into a section of a `BufWriter<File>`.
struct SectionWriter<'a> {
    writer: &'a mut BufWriter<File>,
    tensors: &'a mut BTreeMap<String, TensorLoc>,
    section_pos: u64,
}

impl<'a> SectionWriter<'a> {
    fn new(
        writer: &'a mut BufWriter<File>,
        tensors: &'a mut BTreeMap<String, TensorLoc>,
    ) -> Self {
        Self {
            writer,
            tensors,
            section_pos: 0,
        }
    }

    fn pad_to(&mut self, align: u64) -> Result<()> {
        let aligned = align_up(self.section_pos, align);
        let pad = (aligned - self.section_pos) as usize;
        if pad > 0 {
            const ZEROS: [u8; 4096] = [0u8; 4096];
            let mut rem = pad;
            while rem > 0 {
                let n = rem.min(ZEROS.len());
                self.writer.write_all(&ZEROS[..n])?;
                rem -= n;
            }
            self.section_pos = aligned;
        }
        Ok(())
    }

    fn write_tensor(
        &mut self,
        name: impl Into<String>,
        bytes: &[u8],
        shape: Vec<usize>,
        dtype: &str,
    ) -> Result<()> {
        self.pad_to(TENSOR_ALIGN)?;
        let offset = self.section_pos;
        self.writer.write_all(bytes)?;
        self.section_pos += bytes.len() as u64;
        self.tensors.insert(
            name.into(),
            TensorLoc {
                offset,
                bytes: bytes.len() as u64,
                shape,
                dtype: dtype.to_string(),
            },
        );
        Ok(())
    }

    fn finish_section(mut self) -> Result<u64> {
        self.pad_to(PAGE_ALIGN)?;
        Ok(self.section_pos)
    }
}

/// Repack one single expert `local_e` from raw shard `(trits, ratio, scale)` into its contiguous
/// `lo_u4` / `hi_u4` / `sc_f16` slices (bit-for-bit match to `pup_kernels.py:_KERNEL_REPACK_PUP_SHARD`).
#[allow(clippy::too_many_arguments)]
fn repack_single_expert_proj(
    trits_u8: &[u8],
    ratio_u8: &[u8],
    scale_f16_bytes: &[u8],
    local_e: usize,
    out_dim: usize,
    in_dim: usize,
    base3_tbl: &[[u8; 5]; 256],
    lo_dst: &mut [u8],
    hi_dst: &mut [u8],
    sc_dst: &mut [u8],
) {
    let m32 = out_dim / 32;
    let nb512 = in_dim / 512;
    let n_scales = nb512 * 2;
    debug_assert_eq!(lo_dst.len(), m32 * nb512 * 8 * 32 * 4 * 4);
    debug_assert_eq!(hi_dst.len(), m32 * nb512 * 32 * 4 * 4);
    debug_assert_eq!(sc_dst.len(), m32 * nb512 * 32 * 2 * 2);

    for r in 0..out_dim {
        let local_row = local_e * out_dim + r;
        let tile = r >> 5;
        let lane = r & 31;

        for kb in 0..nb512 {
            let flat_base = local_row * in_dim + kb * 512;
            let blk_idx = tile * nb512 + kb;
            let mut hi_words = [0u32; 4];

            for g in 0..8usize {
                let mut lo_w = [0u32; 4];
                let mut hi_bits = 0u32;

                for m in 0..16usize {
                    let mg = g * 16 + m;
                    let f0 = flat_base + mg * 4;

                    let mut b0 = f0 / 5;
                    let mut d0 = f0 - b0 * 5;
                    let mut byte_cur = trits_u8[b0] as usize;
                    let u0 = base3_tbl[byte_cur][d0] as u32;

                    d0 += 1;
                    if d0 == 5 {
                        d0 = 0;
                        b0 += 1;
                        byte_cur = trits_u8[b0] as usize;
                    }
                    let u1 = base3_tbl[byte_cur][d0] as u32;

                    d0 += 1;
                    if d0 == 5 {
                        d0 = 0;
                        b0 += 1;
                        byte_cur = trits_u8[b0] as usize;
                    }
                    let u2 = base3_tbl[byte_cur][d0] as u32;

                    d0 += 1;
                    if d0 == 5 {
                        d0 = 0;
                        b0 += 1;
                        byte_cur = trits_u8[b0] as usize;
                    }
                    let u3 = base3_tbl[byte_cur][d0] as u32;

                    let trit_idx = u0 + 3 * u1 + 9 * u2 + 27 * u3;

                    let flat_mg = f0 >> 2;
                    let rbyte = ratio_u8[flat_mg >> 2] as u32;
                    let rcode = (rbyte >> ((flat_mg & 3) * 2)) & 3;

                    let code9 = (trit_idx << 2) | rcode;
                    lo_w[m >> 2] |= (code9 & 0xFF) << ((m & 3) * 8);
                    if (code9 & 0x100) != 0 {
                        hi_bits |= 1u32 << m;
                    }
                }

                let lo_u32_off = ((blk_idx * 8 + g) * 32 + lane) * 4;
                for (w, &val) in lo_w.iter().enumerate() {
                    let byte_off = (lo_u32_off + w) * 4;
                    lo_dst[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
                }
                hi_words[g >> 1] |= hi_bits << ((g & 1) * 16);
            }

            let hi_u32_off = (blk_idx * 32 + lane) * 4;
            for (w, &val) in hi_words.iter().enumerate() {
                let byte_off = (hi_u32_off + w) * 4;
                hi_dst[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
            }

            let sc_in = local_row * n_scales + kb * 2;
            let sc_out = (blk_idx * 32 + lane) * 2;
            for h in 0..2usize {
                let in_b = (sc_in + h) * 2;
                let raw_val = f16::from_le_bytes([scale_f16_bytes[in_b], scale_f16_bytes[in_b + 1]])
                    .to_f32()
                    .max(1e-8);
                let out_b = (sc_out + h) * 2;
                sc_dst[out_b..out_b + 2].copy_from_slice(&f16::from_f32(raw_val).to_le_bytes());
            }
        }
    }
}

/// Write a Q8 source weight `(q_u8, s_f16)` as Q8, Q6_0, or (Hadamard-)Q4_0 into a `SectionWriter`.
#[allow(clippy::too_many_arguments)]
fn write_quantized_from_q8(
    sw: &mut SectionWriter<'_>,
    dst_prefix: &str,
    q_u8: &[u8],
    s_f16: &[u8],
    rows: usize,
    cols: usize,
    bits: u8,
    hadamard_signs: Option<&[f32; 128]>,
) -> Result<()> {
    match bits {
        8 => {
            sw.write_tensor(format!("{dst_prefix}.q"), q_u8, vec![rows, cols], "u8")?;
            sw.write_tensor(format!("{dst_prefix}.s"), s_f16, vec![rows, cols / 128], "f16")?;
        }
        6 => {
            let (ql, qh, s) = requant_q8_to_q6_g128(q_u8, s_f16, rows, cols)?;
            sw.write_tensor(format!("{dst_prefix}.ql"), &ql, vec![rows, cols / 2], "u8")?;
            sw.write_tensor(format!("{dst_prefix}.qh"), &qh, vec![rows, cols / 4], "u8")?;
            sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![rows, cols / 128], "f16")?;
        }
        4 => {
            let (q, s) = requant_q8_to_q4_g128(q_u8, s_f16, rows, cols, hadamard_signs)?;
            sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![rows, cols / 2], "q4_0")?;
            sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![rows, cols / 128], "f16")?;
        }
        other => bail!("Unsupported quantization bit-width {other} for '{dst_prefix}'"),
    }
    Ok(())
}

/// Pack a `LoyalAI/Pack-of-Pups` HuggingFace directory (plus optional `DFlash2` drafter)
/// into a single zero-copy mmap-ready `.pupbin` file using default v2 options.
pub fn pack_pupbin(
    hf_dir: &Path,
    out_path: &Path,
    dflash_dir: Option<&Path>,
    max_layers: Option<usize>,
) -> Result<()> {
    pack_pupbin_with_options(
        hf_dir,
        out_path,
        dflash_dir,
        PackOptions {
            max_layers,
            ..PackOptions::default()
        },
    )
}

/// Pack a `LoyalAI/Pack-of-Pups` HuggingFace directory (plus optional `DFlash2` drafter)
/// into a `.pupbin` v1 or v2 file with explicit precision and section-layout options.
pub fn pack_pupbin_with_options(
    hf_dir: &Path,
    out_path: &Path,
    dflash_dir: Option<&Path>,
    opts: PackOptions,
) -> Result<()> {
    if !matches!(opts.dense_bits, 4 | 6 | 8) {
        bail!("Unsupported dense_bits={} (expected 4, 6, or 8)", opts.dense_bits);
    }
    if !matches!(opts.lm_head_bits, 6 | 8) {
        bail!("Unsupported lm_head_bits={} (expected 6 or 8)", opts.lm_head_bits);
    }
    if !matches!(opts.embed_bits, 6 | 8) {
        bail!("Unsupported embed_bits={} (expected 6 or 8)", opts.embed_bits);
    }
    if !matches!(opts.dflash_bits, 4 | 8) {
        bail!("Unsupported dflash_bits={} (expected 4 or 8)", opts.dflash_bits);
    }
    let use_hadamard_q4 = opts.dense_bits == 4 && opts.hadamard_q4;
    let signs_128 = generate_signs_128();
    let hadamard_opt = if use_hadamard_q4 {
        Some(&signs_128)
    } else {
        None
    };

    let pack_json_path = hf_dir.join("pack.json");
    let pack_meta: PackMeta = serde_json::from_str(
        &fs::read_to_string(&pack_json_path)
            .with_context(|| format!("Failed to read '{}'", pack_json_path.display()))?,
    )
    .context("Failed to parse pack.json")?;

    let cfg: ModelConfig = {
        let cfg_path = hf_dir.join("config.json");
        if cfg_path.is_file() {
            serde_json::from_str(&fs::read_to_string(&cfg_path)?)
                .context("Failed to parse config.json")?
        } else {
            ModelConfig {
                num_hidden_layers: default_num_layers(),
                hidden_size: default_hidden_size(),
                vocab_size: default_vocab_size(),
                moe_intermediate_size: default_moe_inter(),
                num_experts: default_num_experts(),
            }
        }
    };

    let num_layers = opts
        .max_layers
        .map(|m| m.min(cfg.num_hidden_layers))
        .unwrap_or(cfg.num_hidden_layers);
    let hidden_size = cfg.hidden_size;
    let vocab_size = cfg.vocab_size;
    let valid_vocab = 248_077usize.min(vocab_size);
    let moe_inter = cfg.moe_intermediate_size;
    let num_experts = cfg.num_experts;
    if num_experts != 256 || hidden_size != 2048 || moe_inter != 512 {
        bail!(
            "Unsupported Pack-of-Pups dimensions: experts={num_experts}, hidden={hidden_size}, moe_inter={moe_inter}"
        );
    }

    let levels: [f32; 4] = match &pack_meta.levels {
        Some(v) if v.len() == 4 => [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32],
        _ => DEFAULT_PUP_LEVELS,
    };

    let signs_2048 = pack_meta
        .signs
        .get("2048")
        .ok_or_else(|| anyhow!("pack.json missing signs.2048"))?;
    let signs_512 = pack_meta
        .signs
        .get("512")
        .ok_or_else(|| anyhow!("pack.json missing signs.512"))?;
    if signs_2048.len() != 2048 || signs_512.len() != 512 {
        bail!("Invalid sign vector lengths in pack.json");
    }

    let (engram_rows_per_shard, engram_width) = match &pack_meta.lookup_shape {
        Some(s) if s.len() == 2 => (s[0], s[1]),
        _ => (1_250_028, 128),
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let out_file = File::create(out_path)
        .with_context(|| format!("Failed to create output '{}'", out_path.display()))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, out_file);
    // Reserve 512 KiB for header + manifest JSON (rewritten at the end).
    writer.seek(SeekFrom::Start(HEADER_RESERVE))?;

    let mut tensors: BTreeMap<String, TensorLoc> = BTreeMap::new();
    let shared_section_offset = HEADER_RESERVE;

    let emb_mm = MmapSafeTensors::open(&hf_dir.join("embeddings.safetensors"))?;
    let emb = emb_mm.tensors()?;

    // -------------------------------------------------------------------------
    // 1. Write `shared` section
    // -------------------------------------------------------------------------
    let shared_section_len = {
        let mut sw = SectionWriter::new(&mut writer, &mut tensors);

        // Constant LUT & WHT sign vectors
        let lut_bytes = build_pup_step_lut_f16(&levels);
        sw.write_tensor("lut_f16", &lut_bytes, vec![328, 4], "f16")?;
        sw.write_tensor(
            "signs_2048",
            bytemuck::cast_slice(signs_2048),
            vec![2048],
            "f32",
        )?;
        sw.write_tensor(
            "signs_512",
            bytemuck::cast_slice(signs_512),
            vec![512],
            "f32",
        )?;
        if use_hadamard_q4 {
            let signs_128_bytes = signs_128_to_f16_bytes(&signs_128);
            sw.write_tensor("signs_128", &signs_128_bytes, vec![128], "f16")?;
        }

        // Embeddings (inline inside `shared` only when `!opts.separate_embed`) & LM Head
        {
            if !opts.separate_embed {
                let eq = emb.tensor("model.language_model.embed_tokens.weight.q")?;
                let es = emb.tensor("model.language_model.embed_tokens.weight.s")?;
                let es_f16 = view_to_clamped_f16_bytes(&es)?;
                write_quantized_from_q8(
                    &mut sw,
                    "embed",
                    eq.data(),
                    &es_f16,
                    vocab_size,
                    hidden_size,
                    opts.embed_bits,
                    None,
                )?;
            }

            let lq = emb.tensor("lm_head.weight.q")?;
            let ls = emb.tensor("lm_head.weight.s")?;
            let ls_f16 = view_to_clamped_f16_bytes(&ls)?;
            write_quantized_from_q8(
                &mut sw,
                "lm_head",
                lq.data(),
                &ls_f16,
                vocab_size,
                hidden_size,
                opts.lm_head_bits,
                None,
            )?;
        }

        // Small BF16/I64 + Shared Q8/Q6/Q4 tensors
        let small_mm = MmapSafeTensors::open(&hf_dir.join("small.safetensors"))?;
        let small = small_mm.tensors()?;
        let shared_mm = MmapSafeTensors::open(&hf_dir.join("shared.safetensors"))?;
        let shared = shared_mm.tensors()?;

        let dense_bits = opts.dense_bits;

        let write_dense = |sw: &mut SectionWriter<'_>, dst_prefix: &str, src_key: &str| -> Result<()> {
            let shape = pack_meta
                .shapes
                .get(src_key)
                .ok_or_else(|| anyhow!("pack.json missing shape for '{src_key}'"))?;
            let (m, n) = (shape[0], shape[1]);
            let qv = shared
                .tensor(&format!("{src_key}.q"))
                .with_context(|| format!("Missing '{src_key}.q'"))?;
            let sv = shared
                .tensor(&format!("{src_key}.s"))
                .with_context(|| format!("Missing '{src_key}.s'"))?;
            let s_f16 = view_to_clamped_f16_bytes(&sv)?;
            write_quantized_from_q8(
                sw,
                dst_prefix,
                qv.data(),
                &s_f16,
                m,
                n,
                dense_bits,
                hadamard_opt,
            )
        };

        let write_dense_fused =
            |sw: &mut SectionWriter<'_>, dst_prefix: &str, src_keys: &[String]| -> Result<()> {
                let mut total_m = 0usize;
                let mut cols = 0usize;
                let mut q_cat = Vec::new();
                let mut s_cat = Vec::new();
                for (idx, k) in src_keys.iter().enumerate() {
                    let shape = pack_meta
                        .shapes
                        .get(k)
                        .ok_or_else(|| anyhow!("pack.json missing shape for '{k}'"))?;
                    let (m, n) = (shape[0], shape[1]);
                    if idx == 0 {
                        cols = n;
                    } else if n != cols {
                        bail!("Mismatched cols {n} vs {cols} fusing '{k}'");
                    }
                    total_m += m;
                    let qv = shared
                        .tensor(&format!("{k}.q"))
                        .with_context(|| format!("Missing '{k}.q'"))?;
                    let sv = shared
                        .tensor(&format!("{k}.s"))
                        .with_context(|| format!("Missing '{k}.s'"))?;
                    q_cat.extend_from_slice(qv.data());
                    s_cat.extend_from_slice(&view_to_clamped_f16_bytes(&sv)?);
                }
                write_quantized_from_q8(
                    sw,
                    dst_prefix,
                    &q_cat,
                    &s_cat,
                    total_m,
                    cols,
                    dense_bits,
                    hadamard_opt,
                )
            };

        let write_hc_up =
            |sw: &mut SectionWriter<'_>, dst_prefix: &str, src_key: &str| -> Result<()> {
                let qv = shared
                    .tensor(&format!("{src_key}.q"))
                    .with_context(|| format!("Missing '{src_key}.q'"))?;
                let sv = shared
                    .tensor(&format!("{src_key}.s"))
                    .with_context(|| format!("Missing '{src_key}.s'"))?;
                let s_clamped = view_to_clamped_f16_bytes(&sv)?;
                match dense_bits {
                    8 => {
                        let (qp, sp) = permute_hc_up(qv.data(), &s_clamped)?;
                        sw.write_tensor(format!("{dst_prefix}.q"), &qp, vec![2048, 4, 256], "u8")?;
                        sw.write_tensor(format!("{dst_prefix}.s"), &sp, vec![2048, 4, 2], "f16")?;
                    }
                    6 => {
                        let (ql, qh, s) = requant_q8_to_q6_g128(qv.data(), &s_clamped, 8192, 256)?;
                        let qlp = permute_hc_up_rows(&ql, 128)?;
                        let qhp = permute_hc_up_rows(&qh, 64)?;
                        let sp = permute_hc_up_rows(&s, 4)?;
                        sw.write_tensor(
                            format!("{dst_prefix}.ql"),
                            &qlp,
                            vec![2048, 4, 128],
                            "u8",
                        )?;
                        sw.write_tensor(
                            format!("{dst_prefix}.qh"),
                            &qhp,
                            vec![2048, 4, 64],
                            "u8",
                        )?;
                        sw.write_tensor(format!("{dst_prefix}.s"), &sp, vec![2048, 4, 2], "f16")?;
                    }
                    4 => {
                        let (q, s) =
                            requant_q8_to_q4_g128(qv.data(), &s_clamped, 8192, 256, hadamard_opt)?;
                        let qp = permute_hc_up_rows(&q, 128)?;
                        let sp = permute_hc_up_rows(&s, 4)?;
                        sw.write_tensor(
                            format!("{dst_prefix}.q"),
                            &qp,
                            vec![2048, 4, 128],
                            "q4_0",
                        )?;
                        sw.write_tensor(format!("{dst_prefix}.s"), &sp, vec![2048, 4, 2], "f16")?;
                    }
                    other => bail!("Unsupported dense_bits={other} for HC up"),
                }
                Ok(())
            };

        // Top-level HyperConnection mixer
        {
            let norm_v =
                small.tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")?;
            sw.write_tensor(
                "hc_mixer.norm_p1",
                &view_to_norm_p1_f32_bytes(&norm_v)?,
                vec![8192],
                "f32",
            )?;
            write_dense(
                &mut sw,
                "hc_mixer.down",
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            )?;
            write_hc_up(
                &mut sw,
                "hc_mixer.up",
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            )?;
        }

        // Per-layer shared / attention / GDN / PLE / MoE-shared weights
        for i in 0..num_layers {
            let pfx = format!("model.language_model.layers.{i}");

            // HyperConnections (attn_hc & mlp_hc)
            for (hc_src, hc_dst) in [
                ("attn_hyper_connection", "attn_hc"),
                ("mlp_hyper_connection", "mlp_hc"),
            ] {
                let norm_v = small.tensor(&format!("{pfx}.{hc_src}.hc_norm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.{hc_dst}.norm_p1"),
                    &view_to_norm_p1_f32_bytes(&norm_v)?,
                    vec![8192],
                    "f32",
                )?;
                let inj_v =
                    small.tensor(&format!("{pfx}.{hc_src}.block_inject_weight.weight"))?;
                sw.write_tensor(
                    format!("l{i}.{hc_dst}.inj"),
                    &view_to_bf16_bytes(&inj_v)?,
                    inj_v.shape().to_vec(),
                    "bf16",
                )?;
                write_dense(
                    &mut sw,
                    &format!("l{i}.{hc_dst}.down"),
                    &format!("{pfx}.{hc_src}.input_mix_weight_down.weight"),
                )?;
                write_hc_up(
                    &mut sw,
                    &format!("l{i}.{hc_dst}.up"),
                    &format!("{pfx}.{hc_src}.input_mix_weight_up.weight"),
                )?;
            }

            // Layer 1 (index 1, i.e. 2nd layer): PLE / Engram
            if i == 1 {
                write_dense_fused(
                    &mut sw,
                    "l1.ple.kv",
                    &[
                        format!("{pfx}.ple.key_proj.weight"),
                        format!("{pfx}.ple.value_proj.weight"),
                    ],
                )?;
                for (src_n, dst_n) in [
                    ("norm_key", "norm_key_p1"),
                    ("norm_query", "norm_query_p1"),
                    ("norm_conv", "norm_conv_p1"),
                ] {
                    let nv = small.tensor(&format!("{pfx}.ple.{src_n}.weight"))?;
                    sw.write_tensor(
                        format!("l1.ple.{dst_n}"),
                        &view_to_norm_p1_f32_bytes(&nv)?,
                        vec![8192],
                        "f32",
                    )?;
                }
                let cw = small.tensor(&format!("{pfx}.ple.conv1d.weight"))?;
                sw.write_tensor("l1.ple.conv_w", &view_to_bf16_bytes(&cw)?, vec![8192, 4], "bf16")?;

                let mult = small.tensor(&format!("{pfx}.ple.ple_embedding.layer_multipliers"))?;
                sw.write_tensor("l1.ple.multipliers", &view_to_i64_bytes(&mult)?, vec![3], "i64")?;
                let vs = small.tensor(&format!(
                    "{pfx}.ple.ple_embedding.ngram_heads_vocab_sizes"
                ))?;
                sw.write_tensor("l1.ple.vocab_sizes", &view_to_i64_bytes(&vs)?, vec![16], "i64")?;
                let offs = small.tensor(&format!("{pfx}.ple.ple_embedding.ngram_heads_offsets"))?;
                sw.write_tensor("l1.ple.offsets", &view_to_i64_bytes(&offs)?, vec![16], "i64")?;
            }

            // GDN vs QSA
            if !(i + 1).is_multiple_of(4) {
                write_dense_fused(
                    &mut sw,
                    &format!("l{i}.gdn.qkvz"),
                    &[
                        format!("{pfx}.linear_attn.in_proj_qkv.weight"),
                        format!("{pfx}.linear_attn.in_proj_z.weight"),
                    ],
                )?;
                write_dense(
                    &mut sw,
                    &format!("l{i}.gdn.out"),
                    &format!("{pfx}.linear_attn.out_proj.weight"),
                )?;
                let a_v = small.tensor(&format!("{pfx}.linear_attn.in_proj_a.weight"))?;
                let b_v = small.tensor(&format!("{pfx}.linear_attn.in_proj_b.weight"))?;
                let mut ab = view_to_bf16_bytes(&a_v)?;
                ab.extend_from_slice(&view_to_bf16_bytes(&b_v)?);
                sw.write_tensor(format!("l{i}.gdn.ab"), &ab, vec![64, 2048], "bf16")?;

                let cw = small.tensor(&format!("{pfx}.linear_attn.conv1d.weight"))?;
                sw.write_tensor(
                    format!("l{i}.gdn.conv_w"),
                    &view_to_bf16_bytes(&cw)?,
                    vec![8192, 4],
                    "bf16",
                )?;

                let a_log = small.tensor(&format!("{pfx}.linear_attn.A_log"))?;
                sw.write_tensor(
                    format!("l{i}.gdn.a_log"),
                    &view_to_f32_bytes(&a_log)?,
                    vec![32],
                    "f32",
                )?;
                let dt_bias = small.tensor(&format!("{pfx}.linear_attn.dt_bias"))?;
                sw.write_tensor(
                    format!("l{i}.gdn.dt_bias"),
                    &view_to_f32_bytes(&dt_bias)?,
                    vec![32],
                    "f32",
                )?;
                // GDN norm is standard (NO +1.0) in BF16!
                let norm_w = small.tensor(&format!("{pfx}.linear_attn.norm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.gdn.norm_w"),
                    &view_to_bf16_bytes(&norm_w)?,
                    vec![128],
                    "bf16",
                )?;
            } else {
                write_dense_fused(
                    &mut sw,
                    &format!("l{i}.qsa.qkv"),
                    &[
                        format!("{pfx}.self_attn.q_proj.weight"),
                        format!("{pfx}.self_attn.k_proj.weight"),
                        format!("{pfx}.self_attn.v_proj.weight"),
                    ],
                )?;
                write_dense(
                    &mut sw,
                    &format!("l{i}.qsa.o"),
                    &format!("{pfx}.self_attn.o_proj.weight"),
                )?;
                let qn = small.tensor(&format!("{pfx}.self_attn.q_norm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.qsa.q_norm_p1"),
                    &view_to_norm_p1_f32_bytes(&qn)?,
                    vec![256],
                    "f32",
                )?;
                let kn = small.tensor(&format!("{pfx}.self_attn.k_norm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.qsa.k_norm_p1"),
                    &view_to_norm_p1_f32_bytes(&kn)?,
                    vec![256],
                    "f32",
                )?;

                let idx_key = format!("{pfx}.self_attn.indexer.index_qk_proj.weight");
                let idx_shape = pack_meta
                    .shapes
                    .get(&idx_key)
                    .ok_or_else(|| anyhow!("Missing shape for '{idx_key}'"))?;
                let iq = shared.tensor(&format!("{idx_key}.q"))?;
                let is = shared.tensor(&format!("{idx_key}.s"))?;
                let idx_bf16 = dequant_q8_to_bf16_bytes(iq.data(), &is, idx_shape[0], idx_shape[1])?;
                sw.write_tensor(
                    format!("l{i}.qsa.idx_qk"),
                    &idx_bf16,
                    idx_shape.clone(),
                    "bf16",
                )?;

                let iqn = small.tensor(&format!("{pfx}.self_attn.indexer.q_layernorm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.qsa.idx_q_norm_p1"),
                    &view_to_norm_p1_f32_bytes(&iqn)?,
                    vec![128],
                    "f32",
                )?;
                let ikn = small.tensor(&format!("{pfx}.self_attn.indexer.k_layernorm.weight"))?;
                sw.write_tensor(
                    format!("l{i}.qsa.idx_k_norm_p1"),
                    &view_to_norm_p1_f32_bytes(&ikn)?,
                    vec![128],
                    "f32",
                )?;
            }

            // MoE router + shared expert
            let router = small.tensor(&format!("{pfx}.mlp.gate.weight"))?;
            sw.write_tensor(
                format!("l{i}.moe.router"),
                &view_to_bf16_bytes(&router)?,
                vec![256, 2048],
                "bf16",
            )?;
            let sgate = small.tensor(&format!("{pfx}.mlp.shared_expert_gate.weight"))?;
            sw.write_tensor(
                format!("l{i}.moe.shared_gate"),
                &view_to_bf16_bytes(&sgate)?,
                vec![1, 2048],
                "bf16",
            )?;
            write_dense_fused(
                &mut sw,
                &format!("l{i}.moe.shared_gu"),
                &[
                    format!("{pfx}.mlp.shared_expert.gate_proj.weight"),
                    format!("{pfx}.mlp.shared_expert.up_proj.weight"),
                ],
            )?;
            write_dense(
                &mut sw,
                &format!("l{i}.moe.shared_dn"),
                &format!("{pfx}.mlp.shared_expert.down_proj.weight"),
            )?;
        }

        sw.finish_section()?
    };

    // -------------------------------------------------------------------------
    // 1b. Optional separate 4 KB-aligned `embed` section (`.pupbin` v2)
    // -------------------------------------------------------------------------
    let (embed_offset, embed_size) = if opts.separate_embed {
        let emb_off = shared_section_offset + shared_section_len;
        let mut esw = SectionWriter::new(&mut writer, &mut tensors);
        let eq = emb.tensor("model.language_model.embed_tokens.weight.q")?;
        let es = emb.tensor("model.language_model.embed_tokens.weight.s")?;
        let es_f16 = view_to_clamped_f16_bytes(&es)?;
        write_quantized_from_q8(
            &mut esw,
            "embed",
            eq.data(),
            &es_f16,
            vocab_size,
            hidden_size,
            opts.embed_bits,
            None,
        )?;
        let emb_len = esw.finish_section()?;
        (emb_off, emb_len)
    } else {
        (0u64, 0u64)
    };
    drop(emb);
    drop(emb_mm);

    // -------------------------------------------------------------------------
    // 2. Stream-repack routed experts (1 layer at a time, parallel across 256 experts)
    // -------------------------------------------------------------------------
    let experts_section_offset = if embed_size > 0 {
        embed_offset + embed_size
    } else {
        shared_section_offset + shared_section_len
    };
    let mut exp_files: Vec<String> = pack_meta
        .files
        .iter()
        .filter(|f| f.starts_with("experts-"))
        .cloned()
        .collect();
    let mut step_files: Vec<String> = pack_meta
        .files
        .iter()
        .filter(|f| f.starts_with("expert-steps-"))
        .cloned()
        .collect();
    exp_files.sort();
    step_files.sort();
    if exp_files.is_empty() || exp_files.len() != step_files.len() {
        bail!(
            "Invalid expert shard file list: {} experts vs {} steps",
            exp_files.len(),
            step_files.len()
        );
    }

    let exp_mmaps: Vec<MmapSafeTensors> = exp_files
        .iter()
        .map(|f| MmapSafeTensors::open(&hf_dir.join(f)))
        .collect::<Result<Vec<_>>>()?;
    let step_mmaps: Vec<MmapSafeTensors> = step_files
        .iter()
        .map(|f| MmapSafeTensors::open(&hf_dir.join(f)))
        .collect::<Result<Vec<_>>>()?;

    let exp_sts: Vec<SafeTensors<'_>> = exp_mmaps
        .iter()
        .map(|m| m.tensors())
        .collect::<Result<Vec<_>>>()?;
    let step_sts: Vec<SafeTensors<'_>> = step_mmaps
        .iter()
        .map(|m| m.tensors())
        .collect::<Result<Vec<_>>>()?;

    let base3_tbl = build_base3_u8_table();
    let mut layer_buf = vec![0u8; LAYER_EXPERTS_BYTES];

    for layer_idx in 0..num_layers {
        let pfx_l = format!("model.language_model.layers.{layer_idx}.mlp.experts");

        // Gather references to all 4 shards for this layer.
        struct ShardSlice<'a> {
            exp_offset: usize,
            num_exp: usize,
            gu_trits: &'a [u8],
            gu_ratio: &'a [u8],
            gu_scale: &'a [u8],
            dn_trits: &'a [u8],
            dn_ratio: &'a [u8],
            dn_scale: &'a [u8],
        }

        let mut shards: Vec<ShardSlice<'_>> = Vec::with_capacity(exp_sts.len());
        let mut running_exp = 0usize;
        for (es, ss) in exp_sts.iter().zip(step_sts.iter()) {
            let gu_shape = view_to_usize_vec(&es.tensor(&format!("{pfx_l}.gate_up_proj.shape"))?)?;
            let dn_shape = view_to_usize_vec(&es.tensor(&format!("{pfx_l}.down_proj.shape"))?)?;
            let e_gu = gu_shape[0] / (2 * moe_inter);
            let e_dn = dn_shape[0] / hidden_size;
            if e_gu != e_dn {
                bail!("Layer {layer_idx} expert count mismatch: gu={e_gu}, dn={e_dn}");
            }
            let gu_scale_v = es.tensor(&format!("{pfx_l}.gate_up_proj.scale"))?;
            let dn_scale_v = es.tensor(&format!("{pfx_l}.down_proj.scale"))?;
            if gu_scale_v.dtype() != Dtype::F16 || dn_scale_v.dtype() != Dtype::F16 {
                bail!("Expected F16 expert scales in layer {layer_idx}");
            }
            shards.push(ShardSlice {
                exp_offset: running_exp,
                num_exp: e_gu,
                gu_trits: es.tensor(&format!("{pfx_l}.gate_up_proj.trits"))?.data(),
                gu_ratio: ss.tensor(&format!("{pfx_l}.gate_up_proj.ratio"))?.data(),
                gu_scale: gu_scale_v.data(),
                dn_trits: es.tensor(&format!("{pfx_l}.down_proj.trits"))?.data(),
                dn_ratio: ss.tensor(&format!("{pfx_l}.down_proj.ratio"))?.data(),
                dn_scale: dn_scale_v.data(),
            });
            running_exp += e_gu;
        }
        if running_exp != num_experts {
            bail!("Layer {layer_idx} total experts {running_exp} != {num_experts}");
        }

        // Parallel repack across all 256 experts into contiguous `ExpertPacked` slabs.
        layer_buf
            .par_chunks_exact_mut(EXPERT_STRIDE_BYTES)
            .enumerate()
            .for_each(|(global_e, dst)| {
                let sh = shards
                    .iter()
                    .find(|s| global_e >= s.exp_offset && global_e < s.exp_offset + s.num_exp)
                    .expect("expert shard lookup");
                let local_e = global_e - sh.exp_offset;

                let (gu_lo_slice, rest) = dst.split_at_mut(EXPERT_GU_HI_OFF - EXPERT_GU_LO_OFF);
                let (gu_hi_slice, rest) = rest.split_at_mut(EXPERT_GU_SC_OFF - EXPERT_GU_HI_OFF);
                let (gu_sc_slice, rest) = rest.split_at_mut(EXPERT_DN_LO_OFF - EXPERT_GU_SC_OFF);
                let (dn_lo_slice, rest) = rest.split_at_mut(EXPERT_DN_HI_OFF - EXPERT_DN_LO_OFF);
                let (dn_hi_slice, dn_sc_slice) =
                    rest.split_at_mut(EXPERT_DN_SC_OFF - EXPERT_DN_HI_OFF);

                repack_single_expert_proj(
                    sh.gu_trits,
                    sh.gu_ratio,
                    sh.gu_scale,
                    local_e,
                    2 * moe_inter,
                    hidden_size,
                    &base3_tbl,
                    gu_lo_slice,
                    gu_hi_slice,
                    gu_sc_slice,
                );
                repack_single_expert_proj(
                    sh.dn_trits,
                    sh.dn_ratio,
                    sh.dn_scale,
                    local_e,
                    hidden_size,
                    moe_inter,
                    &base3_tbl,
                    dn_lo_slice,
                    dn_hi_slice,
                    dn_sc_slice,
                );
            });

        writer.write_all(&layer_buf)?;
    }
    drop(layer_buf);
    let experts_section_len = (num_layers as u64) * (LAYER_EXPERTS_BYTES as u64);

    // -------------------------------------------------------------------------
    // 3. Optional DFlash2 section (`dflash.*` keys)
    // -------------------------------------------------------------------------
    let (dflash_section_offset, dflash_section_len) = if let Some(df_dir) = dflash_dir {
        let df_off = experts_section_offset + experts_section_len;
        let df_len = pack_dflash_section(df_dir, &mut writer, &mut tensors, opts.dflash_bits)?;
        (df_off, df_len)
    } else {
        (0u64, 0u64)
    };

    // -------------------------------------------------------------------------
    // 4. Write header + manifest at byte 0
    // -------------------------------------------------------------------------
    let engram_dir_str = fs::canonicalize(hf_dir)
        .unwrap_or_else(|_| hf_dir.to_path_buf())
        .to_string_lossy()
        .into_owned();

    let is_v2 = opts.dense_bits != 8
        || opts.lm_head_bits != 8
        || opts.embed_bits != 8
        || opts.dflash_bits != 8
        || use_hadamard_q4
        || opts.separate_embed;

    let manifest = PupBinManifest {
        version: if is_v2 {
            PUPBIN_VERSION_V2
        } else {
            PUPBIN_VERSION
        },
        num_layers,
        hidden_size,
        vocab_size,
        valid_vocab,
        levels,
        shared_section_offset,
        shared_section_len,
        experts_section_offset,
        experts_section_len,
        dflash_section_offset,
        dflash_section_len,
        tensors,
        engram_rows_per_shard,
        engram_width,
        engram_dir: engram_dir_str,
        dense_bits: opts.dense_bits,
        lm_head_bits: opts.lm_head_bits,
        embed_bits: opts.embed_bits,
        dflash_bits: opts.dflash_bits,
        hadamard_q4: use_hadamard_q4,
        embed_offset,
        embed_size,
    };

    let manifest_json = serde_json::to_vec(&manifest).context("Failed to serialize manifest")?;
    let total_header = 16u64 + (manifest_json.len() as u64);
    if total_header > HEADER_RESERVE {
        bail!(
            "Manifest JSON ({total_header} bytes) exceeds reserved header space ({HEADER_RESERVE} bytes)"
        );
    }

    writer.flush()?;
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(PUPBIN_MAGIC)?;
    writer.write_all(&(manifest_json.len() as u64).to_le_bytes())?;
    writer.write_all(&manifest_json)?;
    writer.flush()?;

    Ok(())
}

/// Pack `RadixArk/Qwen4-35B-A3B-Dflash2` safetensors into the `dflash` section.
/// Projections (`fc`, `qkv` [including `ctx_kv` rows 2048..2560], `o`, `gate_up`, `down`) are
/// quantized to Q4_0 (`dflash_bits == 4`, standard group-128 without Hadamard) or Q8 (`dflash_bits == 8`).
/// Candidate selector codebooks (`pred`, `succ`) stay Q8 for the Q8 bilinear lattice shader;
/// conv/selector projections and norms stay BF16 / FP32.
fn pack_dflash_section(
    dflash_dir: &Path,
    writer: &mut BufWriter<File>,
    tensors: &mut BTreeMap<String, TensorLoc>,
    dflash_bits: u8,
) -> Result<u64> {
    if !matches!(dflash_bits, 4 | 8) {
        bail!("Unsupported DFlash2 bit-width {dflash_bits} (expected 4 or 8)");
    }

    let df_cfg: DFlashConfigJson = {
        let p = dflash_dir.join("config.json");
        if p.is_file() {
            serde_json::from_str(&fs::read_to_string(&p)?)
                .context("Failed to parse DFlash2 config.json")?
        } else {
            DFlashConfigJson {
                num_hidden_layers: default_dflash_layers(),
            }
        }
    };

    // Discover `model.safetensors` or sharded `model-*.safetensors`.
    let mut st_paths: Vec<PathBuf> = Vec::new();
    let single = dflash_dir.join("model.safetensors");
    if single.is_file() {
        st_paths.push(single);
    } else {
        for entry in fs::read_dir(dflash_dir)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                st_paths.push(p);
            }
        }
        st_paths.sort();
    }
    if st_paths.is_empty() {
        bail!(
            "No .safetensors files found in DFlash2 directory '{}'",
            dflash_dir.display()
        );
    }

    let mmaps: Vec<MmapSafeTensors> = st_paths
        .iter()
        .map(|p| MmapSafeTensors::open(p))
        .collect::<Result<Vec<_>>>()?;
    let sts: Vec<SafeTensors<'_>> = mmaps
        .iter()
        .map(|m| m.tensors())
        .collect::<Result<Vec<_>>>()?;

    let find_tensor = |name: &str| -> Result<TensorView<'_>> {
        for st in &sts {
            if let Ok(v) = st.tensor(name) {
                return Ok(v);
            }
        }
        bail!("DFlash2 tensor '{name}' not found")
    };
    let try_tensor = |name: &str| -> Option<TensorView<'_>> {
        for st in &sts {
            if let Ok(v) = st.tensor(name) {
                return Some(v);
            }
        }
        None
    };

    let mut sw = SectionWriter::new(writer, tensors);

    let write_df_q8 = |sw: &mut SectionWriter<'_>, dst_prefix: &str, v: &TensorView<'_>| -> Result<()> {
        let shape = v.shape();
        if shape.len() != 2 {
            bail!("Expected 2D weight for '{dst_prefix}', got {shape:?}");
        }
        let (m, n) = (shape[0], shape[1]);
        let wf = view_to_f32(v)?;
        let (q, s) = quantize_f32_to_q8_g128(&wf, m, n)?;
        sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![m, n], "u8")?;
        sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![m, n / 128], "f16")?;
        Ok(())
    };

    let write_df_proj =
        |sw: &mut SectionWriter<'_>, dst_prefix: &str, v: &TensorView<'_>| -> Result<()> {
            let shape = v.shape();
            if shape.len() != 2 {
                bail!("Expected 2D weight for '{dst_prefix}', got {shape:?}");
            }
            let (m, n) = (shape[0], shape[1]);
            let wf = view_to_f32(v)?;
            if dflash_bits == 4 {
                let (q, s) = quantize_f32_to_q4_g128(&wf, m, n, None)?;
                sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![m, n / 2], "q4_0")?;
                sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![m, n / 128], "f16")?;
            } else {
                let (q, s) = quantize_f32_to_q8_g128(&wf, m, n)?;
                sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![m, n], "u8")?;
                sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![m, n / 128], "f16")?;
            }
            Ok(())
        };

    let write_df_proj_fused =
        |sw: &mut SectionWriter<'_>, dst_prefix: &str, views: &[TensorView<'_>]| -> Result<()> {
            let mut total_m = 0usize;
            let cols = views[0].shape()[1];
            let mut w_cat = Vec::new();
            for v in views {
                let sh = v.shape();
                if sh.len() != 2 || sh[1] != cols {
                    bail!("Incompatible DFlash2 fused shape {sh:?} for '{dst_prefix}'");
                }
                total_m += sh[0];
                w_cat.extend_from_slice(&view_to_f32(v)?);
            }
            if dflash_bits == 4 {
                let (q, s) = quantize_f32_to_q4_g128(&w_cat, total_m, cols, None)?;
                sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![total_m, cols / 2], "q4_0")?;
                sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![total_m, cols / 128], "f16")?;
            } else {
                let (q, s) = quantize_f32_to_q8_g128(&w_cat, total_m, cols)?;
                sw.write_tensor(format!("{dst_prefix}.q"), &q, vec![total_m, cols], "u8")?;
                sw.write_tensor(format!("{dst_prefix}.s"), &s, vec![total_m, cols / 128], "f16")?;
            }
            Ok(())
        };

    // Top-level DFlash2 tensors
    write_df_proj(&mut sw, "dflash.fc", &find_tensor("fc.weight")?)?;
    let hn = find_tensor("hidden_norm.weight")?;
    sw.write_tensor(
        "dflash.hidden_norm",
        &view_to_f32_bytes(&hn)?,
        hn.shape().to_vec(),
        "f32",
    )?;
    let nm = find_tensor("norm.weight")?;
    sw.write_tensor(
        "dflash.norm",
        &view_to_f32_bytes(&nm)?,
        nm.shape().to_vec(),
        "f32",
    )?;

    // CandidateSelector (hidden_projection kept BF16; codebooks ALWAYS Q8 group-128 for bilinear lattice shader)
    let hp = find_tensor("candidate_selector.hidden_projection.weight")?;
    sw.write_tensor(
        "dflash.selector.hidden_proj",
        &view_to_bf16_bytes(&hp)?,
        hp.shape().to_vec(),
        "bf16",
    )?;
    write_df_q8(
        &mut sw,
        "dflash.selector.pred",
        &find_tensor("candidate_selector.predecessor_codebook")?,
    )?;
    write_df_q8(
        &mut sw,
        "dflash.selector.succ",
        &find_tensor("candidate_selector.successor_codebook")?,
    )?;

    // 5 DFlash2 decoder layers
    for idx in 0..df_cfg.num_hidden_layers {
        let lp = format!("layers.{idx}");
        let dp = format!("dflash.l{idx}");

        for (src_n, dst_n) in [
            ("input_layernorm.weight", "input_norm"),
            ("post_attention_layernorm.weight", "post_attn_norm"),
            ("self_attn.q_norm.weight", "q_norm"),
            ("self_attn.k_norm.weight", "k_norm"),
        ] {
            let v = find_tensor(&format!("{lp}.{src_n}"))?;
            sw.write_tensor(
                format!("{dp}.{dst_n}"),
                &view_to_f32_bytes(&v)?,
                v.shape().to_vec(),
                "f32",
            )?;
        }

        // Wrapped grouped causal dynamic convolutions (BF16 kernel_projection + FP32 base_kernel)
        for (src_c, dst_c) in [("attention_conv", "attn_conv"), ("mlp_conv", "mlp_conv")] {
            if let Some(bk) = try_tensor(&format!("{lp}.{src_c}.base_kernel")) {
                sw.write_tensor(
                    format!("{dp}.{dst_c}.base_kernel"),
                    &view_to_f32_bytes(&bk)?,
                    bk.shape().to_vec(),
                    "f32",
                )?;
            }
            if let Some(kp) = try_tensor(&format!("{lp}.{src_c}.kernel_projection.weight")) {
                sw.write_tensor(
                    format!("{dp}.{dst_c}.kernel_proj"),
                    &view_to_bf16_bytes(&kp)?,
                    kp.shape().to_vec(),
                    "bf16",
                )?;
            }
        }

        // Fused QKV (rows 2048..2560 = ctx_kv), O, fused Gate+Up, Down (Q4_0 or Q8 group-128)
        let qv = find_tensor(&format!("{lp}.self_attn.q_proj.weight"))?;
        let kv = find_tensor(&format!("{lp}.self_attn.k_proj.weight"))?;
        let vv = find_tensor(&format!("{lp}.self_attn.v_proj.weight"))?;
        write_df_proj_fused(&mut sw, &format!("{dp}.qkv"), &[qv, kv, vv])?;

        let ov = find_tensor(&format!("{lp}.self_attn.o_proj.weight"))?;
        write_df_proj(&mut sw, &format!("{dp}.o"), &ov)?;

        let gv = find_tensor(&format!("{lp}.mlp.gate_proj.weight"))?;
        let uv = find_tensor(&format!("{lp}.mlp.up_proj.weight"))?;
        write_df_proj_fused(&mut sw, &format!("{dp}.gate_up"), &[gv, uv])?;

        let dv = find_tensor(&format!("{lp}.mlp.down_proj.weight"))?;
        write_df_proj(&mut sw, &format!("{dp}.down"), &dv)?;
    }

    sw.finish_section()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dequant_q4_g128(q: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let n_groups = cols / 128;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let s_off = (r * n_groups + g) * 2;
                let sc = f16::from_le_bytes([s[s_off], s[s_off + 1]]).to_f32();
                let q_base = r * (cols / 2) + g * 64;
                for j in 0..64 {
                    let b = q[q_base + j];
                    let q0 = (b & 0xF) as i32 - 8;
                    let q1 = ((b >> 4) & 0xF) as i32 - 8;
                    out[r * cols + g * 128 + 2 * j] = (q0 as f32) * sc;
                    out[r * cols + g * 128 + 2 * j + 1] = (q1 as f32) * sc;
                }
            }
        }
        out
    }

    fn dequant_q6_g128(ql: &[u8], qh: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let n_groups = cols / 128;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let s_off = (r * n_groups + g) * 2;
                let sc = f16::from_le_bytes([s[s_off], s[s_off + 1]]).to_f32();
                let ql_base = r * (cols / 2) + g * 64;
                let qh_base = r * (cols / 4) + g * 32;
                for k in 0..128 {
                    let lo4 = (ql[ql_base + (k >> 1)] >> ((k & 1) * 4)) & 0xF;
                    let hi2 = (qh[qh_base + (k >> 2)] >> ((k & 3) * 2)) & 0x3;
                    let q6 = (((hi2 << 4) | lo4) as i32) - 32;
                    out[r * cols + g * 128 + k] = (q6 as f32) * sc;
                }
            }
        }
        out
    }

    #[test]
    fn base3_table_matches_div_mod() {
        let tbl = build_base3_u8_table();
        let pow3 = [1usize, 3, 9, 27, 81];
        for b in 0..256usize {
            for d in 0..5usize {
                assert_eq!(tbl[b][d] as usize, (b / pow3[d]) % 3);
            }
        }
    }

    #[test]
    fn lut_matches_unpack_math() {
        let bytes = build_pup_step_lut_f16(&DEFAULT_PUP_LEVELS);
        assert_eq!(bytes.len(), 328 * 4 * 2);
        // Trit index 40 = (1, 1, 1, 1) -> all zeros -> weight vector is (0, 0, 0, 0).
        for c in 0..4 {
            let code9 = (40 << 2) | c;
            for j in 0..4 {
                let off = (code9 * 4 + j) * 2;
                let v = f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
                assert_eq!(v, 0.0);
            }
        }
        // Trit index 80 = (2, 2, 2, 2) -> all +1, nnz = 4, used = 2.0
        for c in 0..4 {
            let expected = (1.0 + (DEFAULT_PUP_LEVELS[c] as f64) / 2.0).clamp(0.125, 2.0) as f32;
            let code9 = (80 << 2) | c;
            for j in 0..4 {
                let off = (code9 * 4 + j) * 2;
                let v = f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
                assert!((v - f16::from_f32(expected).to_f32()).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn hadamard_128_signs_orthogonality() {
        let signs = generate_signs_128();
        let signs_bytes = signs_128_to_f16_bytes(&signs);
        assert_eq!(signs_bytes.len(), 256);
        let mut n_pos = 0usize;
        for (i, &s) in signs.iter().enumerate() {
            assert!(s == 1.0 || s == -1.0);
            if s > 0.0 {
                n_pos += 1;
            }
            let rt = f16::from_le_bytes([signs_bytes[2 * i], signs_bytes[2 * i + 1]]).to_f32();
            assert_eq!(rt, s);
        }
        assert!(n_pos > 32 && n_pos < 96, "Expected balanced Rademacher signs, got {n_pos}/128 +1");

        // Verify dot(rot(x), rot(w)) == dot(x, w) to < 1e-5 across diverse vectors.
        for seed in 0..8usize {
            let mut x = [0.0f32; 128];
            let mut w = [0.0f32; 128];
            for i in 0..128 {
                let t = (seed * 131 + i) as f32;
                x[i] = (t * 0.173).sin() * 1.3 + (t * 0.037).cos() * 0.5;
                w[i] = (t * 0.291).cos() * 0.9 - (t * 0.089).sin() * 0.4;
            }
            let dot_orig: f32 = x.iter().zip(w.iter()).map(|(a, b)| a * b).sum();
            let mut rx = x;
            let mut rw = w;
            rotate_block_128(&mut rx, &signs);
            rotate_block_128(&mut rw, &signs);
            let dot_rot: f32 = rx.iter().zip(rw.iter()).map(|(a, b)| a * b).sum();
            let err = (dot_orig - dot_rot).abs();
            assert!(
                err < 1e-5,
                "H_128 * signs_128 orthogonality failed (seed={seed}): orig={dot_orig}, rot={dot_rot}, err={err}"
            );
        }
    }

    #[test]
    fn q4_0_roundtrip_and_hadamard_beats_plain_on_outliers() {
        let signs = generate_signs_128();
        let rows = 4;
        let cols = 256;
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights[r * cols + c] = (((r * 257 + c * 13) as f32) * 0.19).sin() * 0.35;
            }
        }
        let (q, s) = quantize_f32_to_q4_g128(&weights, rows, cols, None).unwrap();
        assert_eq!(q.len(), rows * (cols / 2));
        assert_eq!(s.len(), rows * (cols / 128) * 2);
        // Check symmetric nibble bounds: every nibble must be in 1..=15.
        for &b in &q {
            let lo = b & 0xF;
            let hi = (b >> 4) & 0xF;
            assert!((1..=15).contains(&lo), "Q4 lo nibble out of range: {lo}");
            assert!((1..=15).contains(&hi), "Q4 hi nibble out of range: {hi}");
        }
        let deq = dequant_q4_g128(&q, &s, rows, cols);
        for r in 0..rows {
            for g in 0..(cols / 128) {
                let s_off = (r * (cols / 128) + g) * 2;
                let sc = f16::from_le_bytes([s[s_off], s[s_off + 1]]).to_f32();
                for k in 0..128 {
                    let idx = r * cols + g * 128 + k;
                    let err = (weights[idx] - deq[idx]).abs();
                    assert!(
                        err <= sc * 0.5 + 1e-5,
                        "Q4 roundtrip error {err} > 0.5*scale ({sc}) at ({r},{g},{k})"
                    );
                }
            }
        }

        // Outlier-heavy vector test: 1 massive channel outlier + 127 normal channels.
        let mut w_out = [0.0f32; 128];
        let mut x_vec = [0.0f32; 128];
        for i in 0..128 {
            w_out[i] = ((i as f32) * 0.37).sin() * 0.25;
            x_vec[i] = ((i as f32) * 0.23 + 0.5).cos() * 0.8;
        }
        w_out[7] = 14.0; // Severe outlier!

        let true_dot: f32 = x_vec.iter().zip(w_out.iter()).map(|(a, b)| a * b).sum();

        // Plain Q4_0 error
        let (qp, sp) = quantize_f32_to_q4_g128(&w_out, 1, 128, None).unwrap();
        let w_plain = dequant_q4_g128(&qp, &sp, 1, 128);
        let plain_mse: f32 = w_out
            .iter()
            .zip(w_plain.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / 128.0;
        let plain_dot: f32 = x_vec.iter().zip(w_plain.iter()).map(|(a, b)| a * b).sum();
        let plain_dot_err = (true_dot - plain_dot).abs();

        // Hadamard-Q4_0 error
        let (qh, sh) = quantize_f32_to_q4_g128(&w_out, 1, 128, Some(&signs)).unwrap();
        let w_had_rot = dequant_q4_g128(&qh, &sh, 1, 128);
        let mut x_rot = x_vec;
        rotate_block_128(&mut x_rot, &signs);
        let had_dot: f32 = x_rot.iter().zip(w_had_rot.iter()).map(|(a, b)| a * b).sum();
        let had_dot_err = (true_dot - had_dot).abs();

        // Inverse-rotate dequantized Hadamard weights to compare elementwise MSE.
        let mut w_had_back: [f32; 128] = w_had_rot.try_into().unwrap();
        fwht_128_orthonormal(&mut w_had_back);
        for i in 0..128 {
            w_had_back[i] *= signs[i];
        }
        let had_mse: f32 = w_out
            .iter()
            .zip(w_had_back.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / 128.0;

        assert!(
            had_mse < plain_mse * 0.25,
            "Expected Hadamard-Q4 MSE ({had_mse}) << plain Q4 MSE ({plain_mse})"
        );
        assert!(
            had_dot_err < plain_dot_err,
            "Expected Hadamard-Q4 dot err ({had_dot_err}) < plain Q4 dot err ({plain_dot_err})"
        );
    }

    #[test]
    fn q6_0_pack_unpack_roundtrip_accuracy() {
        let rows = 6;
        let cols = 384;
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let amp = if (r + c) % 17 == 0 { 3.5 } else { 0.45 };
                weights[r * cols + c] = (((r * 193 + c * 29) as f32) * 0.13).sin() * amp;
            }
        }
        let (ql, qh, s) = quantize_f32_to_q6_g128(&weights, rows, cols).unwrap();
        assert_eq!(ql.len(), rows * (cols / 2));
        assert_eq!(qh.len(), rows * (cols / 4));
        assert_eq!(s.len(), rows * (cols / 128) * 2);

        let deq = dequant_q6_g128(&ql, &qh, &s, rows, cols);
        let n_groups = cols / 128;
        for r in 0..rows {
            for g in 0..n_groups {
                let s_off = (r * n_groups + g) * 2;
                let sc = f16::from_le_bytes([s[s_off], s[s_off + 1]]).to_f32();
                for k in 0..128 {
                    let idx = r * cols + g * 128 + k;
                    let err = (weights[idx] - deq[idx]).abs();
                    assert!(
                        err <= sc * 0.5 + 1e-5,
                        "Q6_0 roundtrip error {err} > 0.5*scale ({sc}) at ({r},{g},{k})"
                    );
                }
            }
        }

        // Also verify streaming Q8 -> Q6 requant matches f32 -> Q6 bit-for-bit.
        let (q8, s8) = quantize_f32_to_q8_g128(&weights, rows, cols).unwrap();
        let (ql_stream, qh_stream, s_stream) = requant_q8_to_q6_g128(&q8, &s8, rows, cols).unwrap();
        let mut deq_q8 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let sc = f16::from_le_bytes([
                    s8[(r * n_groups + g) * 2],
                    s8[(r * n_groups + g) * 2 + 1],
                ])
                .to_f32()
                .max(1e-8);
                for k in 0..128 {
                    let idx = r * cols + g * 128 + k;
                    deq_q8[idx] = ((q8[idx] as f32) - 127.0) * sc;
                }
            }
        }
        let (ql_ref, qh_ref, s_ref) = quantize_f32_to_q6_g128(&deq_q8, rows, cols).unwrap();
        assert_eq!(ql_stream, ql_ref);
        assert_eq!(qh_stream, qh_ref);
        assert_eq!(s_stream, s_ref);
    }
}
