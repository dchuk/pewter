//! DSpine2 Zero-Draft-KV Speculative Drafter (`tencent/Qwen4-35B-A3B-DSpine2-b8`, Apache-2.0)
//!
//! Pure Rust + Metal implementation for Pack-of-Pups (`B = 7` draft tokens, 0 draft KV cache):
//! - Load-time static gate folding + parallel `rayon` Q4_0 group-128 quantization (~320 MB total;
//!   opt-in `PUPS_DSPINE2_Q8=1` for Q8 comparison), reusing Pewter's `q4_gemv_smallb` / `q4_gemv_t1`
//! - Pre-extracted `lm_core [8192, 2048]` (Q4/Q8) + `emb_core [8192, 2048]` (BF16) + `tok_to_core_idx`
//!   so Pass-2 causal tail walk resolves >95% of draft tokens on GPU with 0 SSD reads
//! - Direct Hadamard-64 TQ4 prefix attention over target `state.qsa[5..=9]` + in-block causal SDPA + sink
//! - Non-mutating GDN readers over target `state.gdn[26]` (L2 readonly, L3 WY7) & `state.gdn[29]` (L4 WY7)
//! - QSP Token Spine Bridge (L3 & L4 pre-MLP): top-16 softmax + 8-head causal ALiBi spine
//! - Pass-1 shortlist top-1024 radix select + Pass-2 7-step causal dual tail walk in ONE command buffer

use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use memmap2::Mmap;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice,
};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};

use crate::dflash::{DFlashShortlist, SHORTLIST_MAX_TILES};
use crate::embed_stream::EmbedTable;
use crate::metal::{MetalContext, MtlBuffer};
use crate::model::PupEngine;
use crate::pack::{bf16_to_f32, f32_to_bf16_rne, quantize_f32_to_q4_g128};
use crate::sampling::{Rng64, SamplingParams};
use crate::state::{DSpine2TargetHooks, ModelState};

pub const DSPINE2_LAYERS: usize = 5;
pub const DSPINE2_NUM_PROPOSALS: usize = 7;
pub const DSPINE2_HIDDEN: usize = 2048;
pub const DSPINE2_INTER: usize = 6144;
pub const DSPINE2_QSP_CORE_K: usize = 8192;
pub const DSPINE2_PASS1_TOPK: usize = 1024;
pub const DSPINE2_K_SEL: usize = 2048;
pub const DSPINE2_W_LOC: usize = 512;
pub const DSPINE2_MAX_SPARSE_BLKS: usize = (DSPINE2_K_SEL - DSPINE2_W_LOC) / 4; // 384
pub const DSPINE2_RMS_EPS: f32 = 1e-6;
pub const DSPINE2_QSA_NEG_LOG2_STEP: f32 = -0.726_671_574_f32; // -log2(1e7) / 32.0
pub const DSPINE2_QSA_SCALE: f32 = 0.0625_f32; // 1 / sqrt(256)
pub const DSPINE2_GDN_SCALE: f32 = 0.088_388_35_f32; // 1 / sqrt(128)
pub const DSPINE2_EXPECTED_TENSORS: usize = 181;

const HF_REPO_DIR: &str = "models--tencent--Qwen4-35B-A3B-DSpine2-b8";
const ALIGN: usize = 256;

/// Embedded `shaders/dspine2.metal` source for Metal library compilation & unit tests.
pub const DSPINE2_SHADER_SOURCE: &str = include_str!("../shaders/dspine2.metal");

// =============================================================================
// Metal Parameter Structs (exact match to shaders/dspine2.metal & shared shaders)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Bf16MatmulParams {
    m: u32,
    n: u32,
    b: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsNormParams {
    t: u32,
    group_dim: u32,
    num_groups: u32,
    share_w: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VecAddParams {
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DFlashConvParams {
    l: u32,
    h: u32,
    g: u32,
    gs: u32,
    taps: u32,
    side: u32,
    has_residual: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2SiluParams {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2SwigluParams {
    rows: u32,
    inter: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2EntryParams {
    h: u32,
    valid: u32,
    eps: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2BroadcastNormParams {
    b: u32,
    h: u32,
    add_ctx: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QsaPrepParams {
    b: u32,
    anc_pos: i32,
    eps: f32,
    neg_log2_step: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2FilterSparseParams {
    k_sel_in: u32,
    max_out: u32,
    tail_start: i32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QsaAttnParams {
    b: u32,
    k_cap: u32,
    prefix_len: i32,
    tail_start: i32,
    splits: u32,
    has_sparse: u32,
    has_pre: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2GdnCatParams {
    h: u32,
    b: u32,
    bnd_valid_mask: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2GdnConvParams {
    b: u32,
    bnd_valid_mask: u32,
    mode_wy: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2GdnReadParams {
    b: u32,
    s_valid: u32,
    eps: f32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QspTop16Params {
    s: u32,
    k: u32,
    beta: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QspMixParams {
    b: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QspAlibiParams {
    b: u32,
    nh: u32,
    hd: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2QspWriteParams {
    b: u32,
    h: u32,
    write_scale: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2Topk1024Params {
    b: u32,
    v_short: u32,
    row_stride: u32,
    k_out: u32,
    map_tiles: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2TailPrepParams {
    h: u32,
    vocab_size: u32,
    step_s: u32,
    has_metal_embed: u32,
    use_fallback: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2GatherDotParams {
    k: u32,
    n: u32,
    vocab_size: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Ds2ArgmaxParams {
    k: u32,
    step_s: u32,
    pad0: u32,
    pad1: u32,
}

// =============================================================================
// Environment & HF Hub Cache Auto-Discovery
// =============================================================================

/// Parse `PUPS_DSPINE2`:
/// - unset or `"0"|"false"|"off"|"no"` -> `None`
/// - `"1"|"true"|"on"|"yes"|"auto"` -> `Some(None)` (auto-discover in HF Hub cache)
/// - any other non-empty string -> `Some(Some(PathBuf))` (explicit dir or safetensors path)
pub fn dspine2_env_config() -> Option<Option<PathBuf>> {
    let raw = std::env::var("PUPS_DSPINE2").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => None,
        "1" | "true" | "on" | "yes" | "auto" => Some(None),
        _ => Some(Some(PathBuf::from(trimmed))),
    }
}

/// Returns `true` when `PUPS_DSPINE2_Q8=1` requests Q8 group-128 quantization instead of default Q4.
pub fn dspine2_use_q8() -> bool {
    std::env::var("PUPS_DSPINE2_Q8")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
}

/// Returns `true` when `PUPS_DSPINE2_FULL_LM=1` requests full 248K `lm_head` for Pass-1 shortlist.
pub fn dspine2_use_full_lm() -> bool {
    std::env::var("PUPS_DSPINE2_FULL_LM")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
}

/// Resolve the standard HuggingFace Hub cache root (`HF_HUB_CACHE` -> `$HF_HOME/hub` -> `~/.cache/huggingface/hub`).
pub fn hf_hub_cache_dir() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        let p = PathBuf::from(v.trim());
        if !p.as_os_str().is_empty() {
            return Some(p);
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        let p = PathBuf::from(v.trim());
        if !p.as_os_str().is_empty() {
            return Some(p.join("hub"));
        }
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache").join("huggingface").join("hub"))
}

/// Auto-discover `models--tencent--Qwen4-35B-A3B-DSpine2-b8/snapshots/*/model.safetensors`
/// in the shared HF Hub cache, or validate an explicit file/directory path.
pub fn resolve_dspine2_safetensors(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        if p.is_dir() {
            let direct = p.join("model.safetensors");
            if direct.is_file() {
                return Ok(direct);
            }
            // Also support pointing at the repo cache root `models--tencent--...`
            if let Some(found) = find_snapshot_safetensors(p) {
                return Ok(found);
            }
        }
        bail!(
            "DSpine2 checkpoint not found at '{}'. Expected a model.safetensors file or directory containing it.",
            p.display()
        );
    }

    let hub = hf_hub_cache_dir().ok_or_else(|| {
        anyhow!("Could not determine HuggingFace Hub cache directory (set HF_HUB_CACHE, HF_HOME, or pass --dspine2 <PATH>)")
    })?;
    let repo_root = hub.join(HF_REPO_DIR);
    if let Some(found) = find_snapshot_safetensors(&repo_root) {
        return Ok(found);
    }
    bail!(
        "DSpine2 checkpoint 'tencent/Qwen4-35B-A3B-DSpine2-b8' not found in HF Hub cache '{}'. \
         Download it with: hf download tencent/Qwen4-35B-A3B-DSpine2-b8",
        repo_root.display()
    )
}

fn find_snapshot_safetensors(repo_root: &Path) -> Option<PathBuf> {
    // 1. Prefer refs/main if present
    if let Ok(rev) = std::fs::read_to_string(repo_root.join("refs").join("main")) {
        let rev = rev.trim();
        if !rev.is_empty() {
            let cand = repo_root.join("snapshots").join(rev).join("model.safetensors");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    // 2. Scan snapshots/*/model.safetensors
    let snaps = repo_root.join("snapshots");
    let entries = std::fs::read_dir(&snaps).ok()?;
    let mut found: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("model.safetensors"))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.pop()
}

// =============================================================================
// Quantization & Packing Helpers
// =============================================================================

fn quantize_f32_to_q8_g128(weights_f32: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !cols.is_multiple_of(128) {
        bail!("quantize_f32_to_q8_g128 requires cols % 128 == 0, got {cols}");
    }
    if weights_f32.len() != rows * cols {
        bail!("Weight len {} != {} * {}", weights_f32.len(), rows, cols);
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
                let inv_s = 1.0 / s_h.to_f32().max(1e-8);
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
        other => bail!("Unsupported safetensors float dtype {other:?}"),
    }
}

fn view_to_u32_vec(view: &TensorView<'_>) -> Result<Vec<u32>> {
    let data = view.data();
    match view.dtype() {
        Dtype::I64 => Ok(data
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect()),
        Dtype::I32 => Ok(data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as u32)
            .collect()),
        other => bail!("Unsupported safetensors int dtype {other:?}"),
    }
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn u16_slice_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct QMatOff {
    q: usize,
    s: usize,
}

struct ArenaBuilder {
    bytes: Vec<u8>,
}

impl ArenaBuilder {
    fn new(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
        }
    }

    fn push_aligned(&mut self, data: &[u8]) -> usize {
        let aligned = self.bytes.len().div_ceil(ALIGN) * ALIGN;
        if aligned > self.bytes.len() {
            self.bytes.resize(aligned, 0);
        }
        let off = self.bytes.len();
        self.bytes.extend_from_slice(data);
        off
    }

    fn push_f32(&mut self, vals: &[f32]) -> usize {
        self.push_aligned(&f32_slice_to_bytes(vals))
    }

    fn push_bf16_from_f32(&mut self, vals: &[f32]) -> usize {
        self.push_aligned(&f32_slice_to_bf16_bytes(vals))
    }

    fn push_qmat(&mut self, q: &[u8], s: &[u8]) -> QMatOff {
        let q_off = self.push_aligned(q);
        let s_off = self.push_aligned(s);
        QMatOff { q: q_off, s: s_off }
    }
}

// =============================================================================
// Weight Offsets & Drafter Struct
// =============================================================================

#[derive(Clone, Copy)]
struct DSpine2ConvOff {
    base_side0: usize, // [2, 2048] f32
    base_side1: usize, // [2, 2048] f32
    proj: QMatOff,     // [512, 2048]
}

#[derive(Clone, Copy)]
enum DSpine2GdnReaderOff {
    None,
    ReadOnly {
        target_gdn_idx: usize, // 26 (layer 34)
        wq: QMatOff,           // [2048, 2048]
        wz: QMatOff,           // [4096, 2048]
        conv_q: usize,         // [2048, 4] f32
        norm_w: usize,         // [128] f32
        out_proj: QMatOff,     // [2048, 4096] (pre-folded with clsm_gate.base_scale)
    },
    InBlockWy {
        target_gdn_idx: usize, // 26 (layer 34) or 29 (layer 38)
        target_bnd_slot: usize, // 0 (layer 34) or 1 (layer 38)
        wqkv: QMatOff,         // [8192, 2048] (fused q_proj [2048] + kv_proj [6144])
        wz: QMatOff,           // [4096, 2048]
        wab_bf16: usize,       // [64, 2048] bf16 (fused in_proj_a [32] + in_proj_b [32])
        conv_qkv: usize,       // [8192, 4] f32
        dt_bias: usize,        // [32] f32
        a_log: usize,          // [32] f32
        norm_w: usize,         // [128] f32
        out_proj: QMatOff,     // [2048, 4096] (pre-folded with clsm_gate.base_scale)
    },
}

#[derive(Clone, Copy)]
struct DSpine2LayerOff {
    in_norm: usize,
    post_norm: usize,
    ctx_inject: QMatOff, // [2048, 2048] (pre-folded with ctx_inject_gate)
    attn_conv: DSpine2ConvOff,
    mlp_conv: DSpine2ConvOff,
    wq: QMatOff,          // [8192, 2048]
    wkv: QMatOff,         // [1024, 2048] (fused k_proj + v_proj)
    wo: QMatOff,          // [2048, 4096]
    q_norm_1p: usize,     // [256] f32
    k_norm_1p: usize,     // [256] f32
    q_scale_1p: usize,    // [16, 256] f32
    sink_logits: usize,   // [16] f32
    oad_down: QMatOff,    // [256, 2048]
    oad_up: QMatOff,      // [2048, 256]
    w_gu: QMatOff,        // [12288, 2048] (fused gate + up)
    w_down: QMatOff,      // [2048, 6144]
    gdn: DSpine2GdnReaderOff,
}

#[derive(Clone, Copy)]
struct DSpine2BridgeHopOff {
    read_norm: usize,  // [2048] f32
    w_read_gd: QMatOff, // [768, 2048] (fused read_gate + read_down)
    read_up: QMatOff,  // [2048, 384] (pre-folded with read_res_scales[hop])
    beta: f32,
    emb_norm: usize,   // [2048] f32
    state_norm: usize, // [2048] f32
    write_proj: QMatOff, // [2048, 512]
    write_scale: f32,
}

/// Sampled DSpine2 draft output carrying the `[7, 1024]` candidate IDs & probabilities
/// for lossless Leviathan-Chen speculative rejection sampling.
pub struct DSpine2SampledDraft {
    pub tokens: [u32; DSPINE2_NUM_PROPOSALS],
    /// `[7 * 1024]` candidate vocabulary IDs.
    pub cand_ids: Vec<u32>,
    /// `[7 * 1024]` normalized candidate probabilities `q(cand_ids[s, k])`.
    pub cand_probs: Vec<f32>,
}

/// Pre-allocated GPU scratch arena for `DSpine2Drafter` (~6 MB total, 0 per-step allocations).
pub struct DSpine2Scratch {
    raw_e: MtlBuffer,           // [2048] bf16
    aux_cat: MtlBuffer,         // [10240] bf16
    taps6: MtlBuffer,           // [12288] bf16
    res_ctx: MtlBuffer,         // [5, 2048] bf16
    aux_lat: MtlBuffer,         // [512] bf16
    aux_up_out: MtlBuffer,      // [2048] bf16
    base_ctx: MtlBuffer,        // [2048] bf16
    anc_rms: MtlBuffer,         // [1] f32
    mtp_cat: MtlBuffer,         // [4096] bf16
    si_cat: MtlBuffer,          // [4096] bf16
    ctx5: MtlBuffer,            // [5, 2048] bf16
    mtp_delta: MtlBuffer,       // [2048] bf16
    si_lat: MtlBuffer,          // [3072] bf16
    tail_delta: MtlBuffer,      // [6, 2048] bf16
    ctx_delta: MtlBuffer,       // [5, 2048] bf16

    h: MtlBuffer,               // [7, 2048] bf16
    hn: MtlBuffer,              // [7, 2048] bf16
    conv_proj: MtlBuffer,       // [7, 512] bf16
    hn_conv: MtlBuffer,         // [7, 2048] bf16
    q_gate: MtlBuffer,          // [7, 8192] bf16
    kv_blk_raw: MtlBuffer,      // [7, 1024] bf16
    q_rot: MtlBuffer,           // [16, 7, 256] bf16
    gate: MtlBuffer,            // [7, 4096] bf16
    k_blk: MtlBuffer,           // [2, 7, 256] bf16
    v_blk: MtlBuffer,           // [2, 7, 256] bf16
    part_o: MtlBuffer,          // [16, 7, 4, 256] f32
    part_m: MtlBuffer,          // [16, 7, 4] f32
    part_l: MtlBuffer,          // [16, 7, 4] f32
    attn_heads: MtlBuffer,      // [7, 4096] bf16
    ao: MtlBuffer,              // [7, 2048] bf16
    oad_mid: MtlBuffer,         // [7, 256] bf16
    oad_out: MtlBuffer,         // [7, 2048] bf16

    // Sparse QSA block filter (for a > 2048)
    sel_filtered: MtlBuffer,    // [384] i32
    n_sparse: MtlBuffer,        // [1] u32

    // GDN reader scratch (B = 10 = 3 bnd + 7 cur)
    gdn_in10: MtlBuffer,        // [10, 2048] bf16
    gdn_qkv10: MtlBuffer,       // [10, 8192] bf16
    gdn_z: MtlBuffer,           // [7, 4096] bf16
    gdn_ab: MtlBuffer,          // [7, 64] bf16
    gdn_q_f32: MtlBuffer,       // [7, 16, 128] f32
    gdn_k_f32: MtlBuffer,       // [7, 16, 128] f32
    gdn_v_f32: MtlBuffer,       // [7, 32, 128] f32
    gdn_g_f32: MtlBuffer,       // [7, 32] f32
    gdn_b_f32: MtlBuffer,       // [7, 32] f32
    gdn_og: MtlBuffer,          // [7, 4096] bf16
    gdn_out: MtlBuffer,         // [7, 2048] bf16

    // MLP scratch
    mlp_gu: MtlBuffer,          // [7, 12288] bf16
    mlp_mid: MtlBuffer,         // [7, 6144] bf16
    mlp_out: MtlBuffer,         // [7, 2048] bf16

    // QSP bridge scratch
    qsp_hq: MtlBuffer,          // [6, 2048] bf16
    qsp_gd: MtlBuffer,          // [6, 768] bf16
    qsp_sw: MtlBuffer,          // [6, 384] bf16
    qsp_up: MtlBuffer,          // [6, 2048] bf16
    qsp_logits: MtlBuffer,      // [6, 8192] bf16
    qsp_top16_ids: MtlBuffer,   // [6, 16] u32
    qsp_top16_probs: MtlBuffer, // [6, 16] f32
    qsp_e_in: MtlBuffer,        // [7, 2048] bf16
    qsp_h_norm: MtlBuffer,      // [7, 2048] bf16
    qsp_e_norm: MtlBuffer,      // [7, 2048] bf16
    qsp_q: MtlBuffer,           // [7, 512] bf16
    qsp_kv: MtlBuffer,          // [7, 1024] bf16
    qsp_u: MtlBuffer,           // [7, 512] bf16
    qsp_delta: MtlBuffer,       // [7, 2048] bf16

    // Pass-1 shortlist & Pass-2 causal tail scratch
    p1_logits_short: MtlBuffer,        // [7, SHORTLIST_MAX_TILES * 16] f32
    p1_logits_full: Option<MtlBuffer>, // lazy [7, vocab_size] f32 (only if PUPS_DSPINE2_FULL_LM=1)
    cand_ids: MtlBuffer,               // [7, 1024] u32
    h_tail: MtlBuffer,                 // [7, 2048] bf16
    tail_cat: MtlBuffer,               // [4096] bf16
    tail_gu: MtlBuffer,                // [8192] bf16
    tail_sw: MtlBuffer,                // [4096] bf16
    tail_down: MtlBuffer,              // [2048] bf16
    tail_x: MtlBuffer,                 // [2048] bf16
    tail_scores: MtlBuffer,            // [1024] f32
    cur_tok_buf: MtlBuffer,            // [1] u32
    miss_step_buf: MtlBuffer,          // [1] u32
    emb_fallback: MtlBuffer,           // [2048] bf16
    draft_out: MtlBuffer,              // [7] u32
}

impl DSpine2Scratch {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let b = DSPINE2_NUM_PROPOSALS;
        let h = DSPINE2_HIDDEN;
        Ok(Self {
            raw_e: MtlBuffer::alloc(device, h * 2)?,
            aux_cat: MtlBuffer::alloc(device, 5 * h * 2)?,
            taps6: MtlBuffer::alloc(device, 6 * h * 2)?,
            res_ctx: MtlBuffer::alloc(device, 5 * h * 2)?,
            aux_lat: MtlBuffer::alloc(device, 512 * 2)?,
            aux_up_out: MtlBuffer::alloc(device, h * 2)?,
            base_ctx: MtlBuffer::alloc(device, h * 2)?,
            anc_rms: MtlBuffer::alloc(device, 4)?,
            mtp_cat: MtlBuffer::alloc(device, 2 * h * 2)?,
            si_cat: MtlBuffer::alloc(device, 2 * h * 2)?,
            ctx5: MtlBuffer::alloc(device, 5 * h * 2)?,
            mtp_delta: MtlBuffer::alloc(device, h * 2)?,
            si_lat: MtlBuffer::alloc(device, 3072 * 2)?,
            tail_delta: MtlBuffer::alloc(device, 6 * h * 2)?,
            ctx_delta: MtlBuffer::alloc(device, 5 * h * 2)?,

            h: MtlBuffer::alloc(device, b * h * 2)?,
            hn: MtlBuffer::alloc(device, b * h * 2)?,
            conv_proj: MtlBuffer::alloc(device, b * 512 * 2)?,
            hn_conv: MtlBuffer::alloc(device, b * h * 2)?,
            q_gate: MtlBuffer::alloc(device, b * 8192 * 2)?,
            kv_blk_raw: MtlBuffer::alloc(device, b * 1024 * 2)?,
            q_rot: MtlBuffer::alloc(device, 16 * b * 256 * 2)?,
            gate: MtlBuffer::alloc(device, b * 4096 * 2)?,
            k_blk: MtlBuffer::alloc(device, 2 * b * 256 * 2)?,
            v_blk: MtlBuffer::alloc(device, 2 * b * 256 * 2)?,
            part_o: MtlBuffer::alloc(device, 16 * b * 4 * 256 * 4)?,
            part_m: MtlBuffer::alloc(device, 16 * b * 4 * 4)?,
            part_l: MtlBuffer::alloc(device, 16 * b * 4 * 4)?,
            attn_heads: MtlBuffer::alloc(device, b * 4096 * 2)?,
            ao: MtlBuffer::alloc(device, b * h * 2)?,
            oad_mid: MtlBuffer::alloc(device, b * 256 * 2)?,
            oad_out: MtlBuffer::alloc(device, b * h * 2)?,

            sel_filtered: MtlBuffer::alloc(device, DSPINE2_MAX_SPARSE_BLKS * 4)?,
            n_sparse: MtlBuffer::alloc(device, 4)?,

            gdn_in10: MtlBuffer::alloc(device, (3 + b) * h * 2)?,
            gdn_qkv10: MtlBuffer::alloc(device, (3 + b) * 8192 * 2)?,
            gdn_z: MtlBuffer::alloc(device, b * 4096 * 2)?,
            gdn_ab: MtlBuffer::alloc(device, b * 64 * 2)?,
            gdn_q_f32: MtlBuffer::alloc(device, b * 16 * 128 * 4)?,
            gdn_k_f32: MtlBuffer::alloc(device, b * 16 * 128 * 4)?,
            gdn_v_f32: MtlBuffer::alloc(device, b * 32 * 128 * 4)?,
            gdn_g_f32: MtlBuffer::alloc(device, b * 32 * 4)?,
            gdn_b_f32: MtlBuffer::alloc(device, b * 32 * 4)?,
            gdn_og: MtlBuffer::alloc(device, b * 4096 * 2)?,
            gdn_out: MtlBuffer::alloc(device, b * h * 2)?,

            mlp_gu: MtlBuffer::alloc(device, b * (2 * DSPINE2_INTER) * 2)?,
            mlp_mid: MtlBuffer::alloc(device, b * DSPINE2_INTER * 2)?,
            mlp_out: MtlBuffer::alloc(device, b * h * 2)?,

            qsp_hq: MtlBuffer::alloc(device, (b - 1) * h * 2)?,
            qsp_gd: MtlBuffer::alloc(device, (b - 1) * 768 * 2)?,
            qsp_sw: MtlBuffer::alloc(device, (b - 1) * 384 * 2)?,
            qsp_up: MtlBuffer::alloc(device, (b - 1) * h * 2)?,
            qsp_logits: MtlBuffer::alloc(device, (b - 1) * DSPINE2_QSP_CORE_K * 2)?,
            qsp_top16_ids: MtlBuffer::alloc(device, (b - 1) * 16 * 4)?,
            qsp_top16_probs: MtlBuffer::alloc(device, (b - 1) * 16 * 4)?,
            qsp_e_in: MtlBuffer::alloc(device, b * h * 2)?,
            qsp_h_norm: MtlBuffer::alloc(device, b * h * 2)?,
            qsp_e_norm: MtlBuffer::alloc(device, b * h * 2)?,
            qsp_q: MtlBuffer::alloc(device, b * 512 * 2)?,
            qsp_kv: MtlBuffer::alloc(device, b * 1024 * 2)?,
            qsp_u: MtlBuffer::alloc(device, b * 512 * 2)?,
            qsp_delta: MtlBuffer::alloc(device, b * h * 2)?,

            p1_logits_short: MtlBuffer::alloc(device, b * (SHORTLIST_MAX_TILES * 16) * 4)?,
            p1_logits_full: None,
            cand_ids: MtlBuffer::alloc(device, b * DSPINE2_PASS1_TOPK * 4)?,
            h_tail: MtlBuffer::alloc(device, b * h * 2)?,
            tail_cat: MtlBuffer::alloc(device, 2 * h * 2)?,
            tail_gu: MtlBuffer::alloc(device, 8192 * 2)?,
            tail_sw: MtlBuffer::alloc(device, 4096 * 2)?,
            tail_down: MtlBuffer::alloc(device, h * 2)?,
            tail_x: MtlBuffer::alloc(device, h * 2)?,
            tail_scores: MtlBuffer::alloc(device, DSPINE2_PASS1_TOPK * 4)?,
            cur_tok_buf: MtlBuffer::alloc(device, 4)?,
            miss_step_buf: MtlBuffer::alloc(device, 4)?,
            emb_fallback: MtlBuffer::alloc(device, h * 2)?,
            draft_out: MtlBuffer::alloc(device, b * 4)?,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let mut total = self.raw_e.len()
            + self.aux_cat.len()
            + self.taps6.len()
            + self.res_ctx.len()
            + self.aux_lat.len()
            + self.aux_up_out.len()
            + self.base_ctx.len()
            + self.anc_rms.len()
            + self.mtp_cat.len()
            + self.si_cat.len()
            + self.ctx5.len()
            + self.mtp_delta.len()
            + self.si_lat.len()
            + self.tail_delta.len()
            + self.ctx_delta.len()
            + self.h.len()
            + self.hn.len()
            + self.conv_proj.len()
            + self.hn_conv.len()
            + self.q_gate.len()
            + self.kv_blk_raw.len()
            + self.q_rot.len()
            + self.gate.len()
            + self.k_blk.len()
            + self.v_blk.len()
            + self.part_o.len()
            + self.part_m.len()
            + self.part_l.len()
            + self.attn_heads.len()
            + self.ao.len()
            + self.oad_mid.len()
            + self.oad_out.len()
            + self.sel_filtered.len()
            + self.n_sparse.len()
            + self.gdn_in10.len()
            + self.gdn_qkv10.len()
            + self.gdn_z.len()
            + self.gdn_ab.len()
            + self.gdn_q_f32.len()
            + self.gdn_k_f32.len()
            + self.gdn_v_f32.len()
            + self.gdn_g_f32.len()
            + self.gdn_b_f32.len()
            + self.gdn_og.len()
            + self.gdn_out.len()
            + self.mlp_gu.len()
            + self.mlp_mid.len()
            + self.mlp_out.len()
            + self.qsp_hq.len()
            + self.qsp_gd.len()
            + self.qsp_sw.len()
            + self.qsp_up.len()
            + self.qsp_logits.len()
            + self.qsp_top16_ids.len()
            + self.qsp_top16_probs.len()
            + self.qsp_e_in.len()
            + self.qsp_h_norm.len()
            + self.qsp_e_norm.len()
            + self.qsp_q.len()
            + self.qsp_kv.len()
            + self.qsp_u.len()
            + self.qsp_delta.len()
            + self.p1_logits_short.len()
            + self.cand_ids.len()
            + self.h_tail.len()
            + self.tail_cat.len()
            + self.tail_gu.len()
            + self.tail_sw.len()
            + self.tail_down.len()
            + self.tail_x.len()
            + self.tail_scores.len()
            + self.cur_tok_buf.len()
            + self.miss_step_buf.len()
            + self.emb_fallback.len()
            + self.draft_out.len();
        if let Some(ref b) = self.p1_logits_full {
            total += b.len();
        }
        total
    }
}

/// Complete `Qwen4DSpine2DraftModel` loaded into Metal unified memory (Q4 or Q8 g128).
pub struct DSpine2Drafter {
    pub weights_buf: MtlBuffer,
    pub tok_to_core_buf: MtlBuffer,
    pub tok_to_core_cpu: Vec<i16>,
    pub quant_bits: u8,
    pub use_full_lm: bool,
    pub vocab_size: usize,
    pub valid_vocab: usize,
    pub checkpoint_path: PathBuf,
    pub tensor_count: usize,

    // Entry offsets inside `weights_buf`
    aux_norms: usize,    // [5, 2048] f32
    aux_down: QMatOff,   // [512, 10240]
    aux_up: QMatOff,     // [2048, 512]
    mtp_ew: usize,       // [2048] f32
    mtp_hw: usize,       // [2048] f32
    mtp_eh: QMatOff,     // [2048, 4096] (pre-folded with mtp_slot0.gate)
    si_ew: usize,        // [2048] f32
    si_hw: usize,        // [2048] f32
    si_down: QMatOff,    // [3072, 4096]
    si_up: [QMatOff; 6], // 6 x [2048, 512] (transposed from [6, 512, 2048])
    si_embed: usize,     // [6, 2048] bf16
    ctx_proj: QMatOff,   // [2048, 12288]
    ctx_norm_w: usize,   // [2048] f32
    probs_5x6: usize,    // [5, 6] f32
    final_norm: usize,   // [2048] f32

    // 5 decoder layers
    layers: [DSpine2LayerOff; DSPINE2_LAYERS],

    // QSP Token Spine Bridge
    lm_core: QMatOff,       // [8192, 2048]
    emb_core: usize,        // [8192, 2048] bf16
    spine_q: QMatOff,       // [512, 2048]
    spine_kv: QMatOff,      // [1024, 2048]
    hops: [DSpine2BridgeHopOff; 2],

    // Causal dual tail corrector
    tail_hn: usize,     // [2048] f32
    tail_en: usize,     // [2048] f32
    tail_gu: QMatOff,   // [8192, 4096]
    tail_down: QMatOff, // [2048, 4096]
}

impl DSpine2Drafter {
    /// Load `tencent/Qwen4-35B-A3B-DSpine2-b8` (`model.safetensors`), fold static gates in FP32,
    /// quantize 2D weights in parallel to Q4 g128 (or Q8 if `PUPS_DSPINE2_Q8=1`), and extract
    /// `lm_core` + `emb_core` + `tok_to_core_idx` from the active `PupEngine`.
    pub fn load_for_engine(engine: &PupEngine, explicit_path: Option<&Path>) -> Result<Self> {
        let path = resolve_dspine2_safetensors(explicit_path)?;
        let (lm_bits, lm_q_off, lm_qh_off, lm_s_off) = engine.lm_head_offsets();
        Self::load_from_parts(
            &engine.ctx.device,
            &path,
            &engine.shared_buf,
            lm_bits,
            lm_q_off,
            lm_qh_off,
            lm_s_off,
            &engine.embed,
            engine.manifest.vocab_size,
            engine.manifest.valid_vocab,
            dspine2_use_q8(),
            dspine2_use_full_lm(),
        )
    }

    /// Low-level loader (used by both [`Self::load_for_engine`] and unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_parts(
        device: &ProtocolObject<dyn MTLDevice>,
        safetensors_path: &Path,
        target_shared_buf: &MtlBuffer,
        lm_head_bits: u8,
        lm_q_or_ql_off: usize,
        lm_qh_off: usize,
        lm_s_off: usize,
        target_embed: &EmbedTable,
        vocab_size: usize,
        valid_vocab: usize,
        use_q8: bool,
        use_full_lm: bool,
    ) -> Result<Self> {
        let file = File::open(safetensors_path).with_context(|| {
            format!("Failed to open DSpine2 safetensors '{}'", safetensors_path.display())
        })?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| {
            format!("Failed to mmap DSpine2 safetensors '{}'", safetensors_path.display())
        })?;
        let st = SafeTensors::deserialize(&mmap)
            .context("Failed to deserialize DSpine2 model.safetensors")?;

        let quant_bits: u8 = if use_q8 { 8 } else { 4 };
        let mut used: HashSet<String> = HashSet::with_capacity(DSPINE2_EXPECTED_TENSORS);

        // Helper to read tensor with optional "model." prefix fallback while tracking coverage.
        let mut get_view = |name: &str| -> Result<TensorView<'_>> {
            if let Ok(v) = st.tensor(name) {
                used.insert(name.to_string());
                return Ok(v);
            }
            let alt = format!("model.{name}");
            if let Ok(v) = st.tensor(&alt) {
                used.insert(alt);
                return Ok(v);
            }
            bail!("DSpine2 checkpoint missing required tensor '{name}'")
        };

        // Quantization job descriptor for parallel rayon quantization
        struct QuantJob {
            rows: usize,
            cols: usize,
            data: Vec<f32>,
        }
        let mut qjobs: Vec<QuantJob> = Vec::with_capacity(96);
        let mut add_qjob = |rows: usize, cols: usize, data: Vec<f32>| -> usize {
            let idx = qjobs.len();
            qjobs.push(QuantJob { rows, cols, data });
            idx
        };

        let mut arena = ArenaBuilder::new(if use_q8 { 680 * 1024 * 1024 } else { 370 * 1024 * 1024 });

        // 1. Entry tensors
        let mut aux_norms_all = Vec::with_capacity(5 * DSPINE2_HIDDEN);
        for i in 0..5 {
            let v = view_to_f32(&get_view(&format!("aux_fusion.norms.{i}.weight"))?)?;
            aux_norms_all.extend_from_slice(&v);
        }
        let aux_norms = arena.push_f32(&aux_norms_all);
        let j_aux_down = add_qjob(512, 10240, view_to_f32(&get_view("aux_fusion.down.weight")?)?);
        let j_aux_up = add_qjob(2048, 512, view_to_f32(&get_view("aux_fusion.up.weight")?)?);

        let mtp_ew = arena.push_f32(&view_to_f32(&get_view("mtp_slot0.enorm.weight")?)?);
        let mtp_hw = arena.push_f32(&view_to_f32(&get_view("mtp_slot0.hnorm.weight")?)?);
        let mut mtp_eh_f32 = view_to_f32(&get_view("mtp_slot0.eh_proj.weight")?)?;
        let mtp_gate = view_to_f32(&get_view("mtp_slot0.gate")?)?;
        fold_row_scale(&mut mtp_eh_f32, 2048, 4096, &mtp_gate)?;
        let j_mtp_eh = add_qjob(2048, 4096, mtp_eh_f32);

        let si_ew = arena.push_f32(&view_to_f32(&get_view("slot_init.enorm.weight")?)?);
        let si_hw = arena.push_f32(&view_to_f32(&get_view("slot_init.hnorm.weight")?)?);
        let j_si_down = add_qjob(3072, 4096, view_to_f32(&get_view("slot_init.down.weight")?)?);
        let si_up_raw = view_to_f32(&get_view("slot_init.up")?)?; // [6, 512, 2048]
        if si_up_raw.len() != 6 * 512 * 2048 {
            bail!("Unexpected slot_init.up len {}", si_up_raw.len());
        }
        let mut j_si_up = [0usize; 6];
        for j in 0..6usize {
            let mut transposed = vec![0.0f32; 2048 * 512];
            let base = j * 512 * 2048;
            for r in 0..512usize {
                for c in 0..2048usize {
                    transposed[c * 512 + r] = si_up_raw[base + r * 2048 + c];
                }
            }
            j_si_up[j] = add_qjob(2048, 512, transposed);
        }
        let si_embed = arena.push_bf16_from_f32(&view_to_f32(&get_view("slot_init.slot_embed")?)?);

        let j_ctx_proj = add_qjob(2048, 12288, view_to_f32(&get_view("context_proj.weight")?)?);
        let ctx_norm_w = arena.push_f32(&view_to_f32(&get_view("context_norm.weight")?)?);
        let lfw = view_to_f32(&get_view("layer_fusion_weights")?)?; // [5, 6]
        if lfw.len() != 30 {
            bail!("Unexpected layer_fusion_weights len {}", lfw.len());
        }
        let mut probs = vec![0.0f32; 30];
        for row in 0..5usize {
            let sl = &lfw[row * 6..(row + 1) * 6];
            let mx = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..6 {
                let e = (sl[j] - mx).exp();
                probs[row * 6 + j] = e;
                sum += e;
            }
            for j in 0..6 {
                // Round through BF16 to match drafter.py line 430
                probs[row * 6 + j] = bf16_to_f32(f32_to_bf16_rne(probs[row * 6 + j] / sum));
            }
        }
        let probs_5x6 = arena.push_f32(&probs);
        let final_norm = arena.push_f32(&view_to_f32(&get_view("norm.weight")?)?);

        // 2. 5 Decoder Layers
        struct LayerJobs {
            in_norm: usize,
            post_norm: usize,
            j_ctx_inject: usize,
            attn_base0: usize,
            attn_base1: usize,
            j_attn_proj: usize,
            mlp_base0: usize,
            mlp_base1: usize,
            j_mlp_proj: usize,
            j_wq: usize,
            j_wkv: usize,
            j_wo: usize,
            q_norm_1p: usize,
            k_norm_1p: usize,
            q_scale_1p: usize,
            sink_logits: usize,
            j_oad_down: usize,
            j_oad_up: usize,
            j_w_gu: usize,
            j_w_down: usize,
            gdn: GdnLayerJobs,
        }
        enum GdnLayerJobs {
            None,
            ReadOnly {
                target_gdn_idx: usize,
                j_wq: usize,
                j_wz: usize,
                conv_q: usize,
                norm_w: usize,
                j_out: usize,
            },
            InBlockWy {
                target_gdn_idx: usize,
                target_bnd_slot: usize,
                j_wqkv: usize,
                j_wz: usize,
                wab_bf16: usize,
                conv_qkv: usize,
                dt_bias: usize,
                a_log: usize,
                norm_w: usize,
                j_out: usize,
            },
        }

        let mut layer_jobs = Vec::with_capacity(DSPINE2_LAYERS);
        for li in 0..DSPINE2_LAYERS {
            let p = format!("layers.{li}");
            let in_norm = arena.push_f32(&view_to_f32(&get_view(&format!("{p}.input_layernorm.weight"))?)?);
            let post_norm = arena.push_f32(&view_to_f32(&get_view(&format!("{p}.post_attention_layernorm.weight"))?)?);

            let mut ctx_w = view_to_f32(&get_view(&format!("{p}.ctx_inject_proj.weight"))?)?;
            let ctx_g = view_to_f32(&get_view(&format!("{p}.ctx_inject_gate"))?)?;
            fold_row_scale(&mut ctx_w, 2048, 2048, &ctx_g)?;
            let j_ctx_inject = add_qjob(2048, 2048, ctx_w);

            let attn_base = view_to_f32(&get_view(&format!("{p}.attn_conv.base_kernel"))?)?; // [2, 2, 2048]
            let attn_base0 = arena.push_f32(&attn_base[0..4096]);
            let attn_base1 = arena.push_f32(&attn_base[4096..8192]);
            let j_attn_proj = add_qjob(
                512,
                2048,
                view_to_f32(&get_view(&format!("{p}.attn_conv.kernel_projection.weight"))?)?,
            );

            let mlp_base = view_to_f32(&get_view(&format!("{p}.mlp_conv.base_kernel"))?)?;
            let mlp_base0 = arena.push_f32(&mlp_base[0..4096]);
            let mlp_base1 = arena.push_f32(&mlp_base[4096..8192]);
            let j_mlp_proj = add_qjob(
                512,
                2048,
                view_to_f32(&get_view(&format!("{p}.mlp_conv.kernel_projection.weight"))?)?,
            );

            let j_wq = add_qjob(8192, 2048, view_to_f32(&get_view(&format!("{p}.qsa_reader.q_proj.weight"))?)?);
            let mut kv_cat = view_to_f32(&get_view(&format!("{p}.qsa_reader.k_proj.weight"))?)?;
            kv_cat.extend_from_slice(&view_to_f32(&get_view(&format!("{p}.qsa_reader.v_proj.weight"))?)?);
            let j_wkv = add_qjob(1024, 2048, kv_cat);
            let j_wo = add_qjob(2048, 4096, view_to_f32(&get_view(&format!("{p}.qsa_reader.o_proj.weight"))?)?);

            let q_norm_1p_v: Vec<f32> = view_to_f32(&get_view(&format!("{p}.qsa_reader.q_norm.weight"))?)?
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            let k_norm_1p_v: Vec<f32> = view_to_f32(&get_view(&format!("{p}.qsa_reader.k_norm.weight"))?)?
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            let q_scale_1p_v: Vec<f32> = view_to_f32(&get_view(&format!("{p}.qsa_reader.q_scale"))?)?
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            let q_norm_1p = arena.push_f32(&q_norm_1p_v);
            let k_norm_1p = arena.push_f32(&k_norm_1p_v);
            let q_scale_1p = arena.push_f32(&q_scale_1p_v);
            let sink_logits = arena.push_f32(&view_to_f32(&get_view(&format!("{p}.qsa_reader.sink_logits"))?)?);

            let j_oad_down = add_qjob(256, 2048, view_to_f32(&get_view(&format!("{p}.qsa_reader.o_adapt_down.weight"))?)?);
            let j_oad_up = add_qjob(2048, 256, view_to_f32(&get_view(&format!("{p}.qsa_reader.o_adapt_up.weight"))?)?);

            let mut gu_cat = view_to_f32(&get_view(&format!("{p}.mlp.gate_proj.weight"))?)?;
            gu_cat.extend_from_slice(&view_to_f32(&get_view(&format!("{p}.mlp.up_proj.weight"))?)?);
            let j_w_gu = add_qjob(12288, 2048, gu_cat);
            let j_w_down = add_qjob(2048, 6144, view_to_f32(&get_view(&format!("{p}.mlp.down_proj.weight"))?)?);

            let gdn = match li {
                2 => {
                    let gp = format!("{p}.gdn_reader");
                    let j_wq = add_qjob(2048, 2048, view_to_f32(&get_view(&format!("{gp}.q_proj.weight"))?)?);
                    let j_wz = add_qjob(4096, 2048, view_to_f32(&get_view(&format!("{gp}.in_proj_z.weight"))?)?);
                    let conv_q = arena.push_f32(&view_to_f32(&get_view(&format!("{gp}.conv_q_weight"))?)?);
                    let norm_w = arena.push_f32(&view_to_f32(&get_view(&format!("{gp}.norm.weight"))?)?);
                    let mut out_w = view_to_f32(&get_view(&format!("{gp}.out_proj.weight"))?)?;
                    let base_scale = view_to_f32(&get_view(&format!("{p}.clsm_gate.base_scale"))?)?;
                    fold_row_scale(&mut out_w, 2048, 4096, &base_scale)?;
                    let j_out = add_qjob(2048, 4096, out_w);
                    GdnLayerJobs::ReadOnly {
                        target_gdn_idx: DSpine2TargetHooks::GDN_INDICES[0], // 26 (layer 34)
                        j_wq,
                        j_wz,
                        conv_q,
                        norm_w,
                        j_out,
                    }
                }
                3 | 4 => {
                    let gp = format!("{p}.gdn_reader");
                    let mut qkv_cat = view_to_f32(&get_view(&format!("{gp}.q_proj.weight"))?)?;
                    qkv_cat.extend_from_slice(&view_to_f32(&get_view(&format!("{gp}.kv_proj.weight"))?)?);
                    let j_wqkv = add_qjob(8192, 2048, qkv_cat);
                    let j_wz = add_qjob(4096, 2048, view_to_f32(&get_view(&format!("{gp}.in_proj_z.weight"))?)?);

                    let mut ab_cat = view_to_f32(&get_view(&format!("{gp}.in_proj_a.weight"))?)?;
                    ab_cat.extend_from_slice(&view_to_f32(&get_view(&format!("{gp}.in_proj_b.weight"))?)?);
                    let wab_bf16 = arena.push_bf16_from_f32(&ab_cat);

                    let mut conv_cat = view_to_f32(&get_view(&format!("{gp}.conv_q_weight"))?)?;
                    conv_cat.extend_from_slice(&view_to_f32(&get_view(&format!("{gp}.conv_kv_weight"))?)?);
                    let conv_qkv = arena.push_f32(&conv_cat);

                    let dt_bias = arena.push_f32(&view_to_f32(&get_view(&format!("{gp}.dt_bias"))?)?);
                    let a_log = arena.push_f32(&view_to_f32(&get_view(&format!("{gp}.A_log"))?)?);
                    let norm_w = arena.push_f32(&view_to_f32(&get_view(&format!("{gp}.norm.weight"))?)?);

                    let mut out_w = view_to_f32(&get_view(&format!("{gp}.out_proj.weight"))?)?;
                    let base_scale = view_to_f32(&get_view(&format!("{p}.clsm_gate.base_scale"))?)?;
                    fold_row_scale(&mut out_w, 2048, 4096, &base_scale)?;
                    let j_out = add_qjob(2048, 4096, out_w);

                    let slot = if li == 3 { 0 } else { 1 };
                    GdnLayerJobs::InBlockWy {
                        target_gdn_idx: DSpine2TargetHooks::GDN_INDICES[slot],
                        target_bnd_slot: slot,
                        j_wqkv,
                        j_wz,
                        wab_bf16,
                        conv_qkv,
                        dt_bias,
                        a_log,
                        norm_w,
                        j_out,
                    }
                }
                _ => GdnLayerJobs::None,
            };

            layer_jobs.push(LayerJobs {
                in_norm,
                post_norm,
                j_ctx_inject,
                attn_base0,
                attn_base1,
                j_attn_proj,
                mlp_base0,
                mlp_base1,
                j_mlp_proj,
                j_wq,
                j_wkv,
                j_wo,
                q_norm_1p,
                k_norm_1p,
                q_scale_1p,
                sink_logits,
                j_oad_down,
                j_oad_up,
                j_w_gu,
                j_w_down,
                gdn,
            });
        }

        // 3. QSP Bridge + Core vocab extraction
        let core_ids = view_to_u32_vec(&get_view("bridge.core_ids")?)?;
        if core_ids.len() != DSPINE2_QSP_CORE_K {
            bail!(
                "Unexpected bridge.core_ids len {}, expected {DSPINE2_QSP_CORE_K}",
                core_ids.len()
            );
        }
        let mut tok_to_core_cpu = vec![-1i16; vocab_size];
        for (cidx, &tid) in core_ids.iter().enumerate() {
            if (tid as usize) < vocab_size {
                tok_to_core_cpu[tid as usize] = cidx as i16;
            }
        }
        let tok_to_core_buf = MtlBuffer::from_slice(device, &tok_to_core_cpu)?;

        // Extract emb_core [8192, 2048] BF16 from target EmbedTable (MetalResident or SsdStream!)
        let mut emb_core_u16 = vec![0u16; DSPINE2_QSP_CORE_K * DSPINE2_HIDDEN];
        target_embed.gather_1stream_bf16(&core_ids, &mut emb_core_u16)?;
        let emb_core = arena.push_aligned(&u16_slice_to_bytes(&emb_core_u16));

        // Extract lm_core [8192, 2048] FP32 from target shared_buf lm_head (Q8 or Q6) and quantize!
        let lm_core_f32 = extract_lm_core_f32(
            target_shared_buf,
            lm_head_bits,
            lm_q_or_ql_off,
            lm_qh_off,
            lm_s_off,
            &core_ids,
            vocab_size,
            DSPINE2_HIDDEN,
        )?;
        let j_lm_core = add_qjob(DSPINE2_QSP_CORE_K, DSPINE2_HIDDEN, lm_core_f32);

        let raw_inv_temp = view_to_f32(&get_view("bridge.raw_inv_temp")?)?;
        let write_scales = view_to_f32(&get_view("bridge.write_scales")?)?;
        let read_res_scales = view_to_f32(&get_view("bridge.read_res_scales")?)?;

        let j_spine_q = add_qjob(512, 2048, view_to_f32(&get_view("bridge.pfx_q.weight")?)?);
        let mut skv = view_to_f32(&get_view("bridge.pfx_k.weight")?)?;
        skv.extend_from_slice(&view_to_f32(&get_view("bridge.pfx_v.weight")?)?);
        let j_spine_kv = add_qjob(1024, 2048, skv);

        struct HopJobs {
            read_norm: usize,
            j_read_gd: usize,
            j_read_up: usize,
            beta: f32,
            emb_norm: usize,
            state_norm: usize,
            j_write_proj: usize,
            write_scale: f32,
        }
        let mut hop_jobs = Vec::with_capacity(2);
        for hop in 0..2usize {
            let read_norm = arena.push_f32(&view_to_f32(&get_view(&format!("bridge.read_norms.{hop}.weight"))?)?);
            let mut gd = view_to_f32(&get_view(&format!("bridge.read_gate.{hop}.weight"))?)?;
            gd.extend_from_slice(&view_to_f32(&get_view(&format!("bridge.read_down.{hop}.weight"))?)?);
            let j_read_gd = add_qjob(768, 2048, gd);

            let mut ru = view_to_f32(&get_view(&format!("bridge.read_up.{hop}.weight"))?)?;
            let rsc = read_res_scales[hop];
            for x in &mut ru {
                *x *= rsc;
            }
            let j_read_up = add_qjob(2048, 384, ru);

            let sig = 1.0f32 / (1.0f32 + (-raw_inv_temp[hop]).exp());
            let beta = 0.5f32 + 11.5f32 * sig;
            let emb_norm = arena.push_f32(&view_to_f32(&get_view(&format!("bridge.emb_norms.{hop}.weight"))?)?);
            let state_norm = arena.push_f32(&view_to_f32(&get_view(&format!("bridge.state_norms.{hop}.weight"))?)?);
            let j_write_proj = add_qjob(2048, 512, view_to_f32(&get_view(&format!("bridge.write_projs.{hop}.weight"))?)?);
            hop_jobs.push(HopJobs {
                read_norm,
                j_read_gd,
                j_read_up,
                beta,
                emb_norm,
                state_norm,
                j_write_proj,
                write_scale: write_scales[hop],
            });
        }

        // 4. Tail Corrector
        let tail_hn = arena.push_f32(&view_to_f32(&get_view("tail_corrector.h_norm.weight")?)?);
        let tail_en = arena.push_f32(&view_to_f32(&get_view("tail_corrector.embed_norm.weight")?)?);
        let mut tgu = view_to_f32(&get_view("tail_corrector.gate_proj.weight")?)?;
        tgu.extend_from_slice(&view_to_f32(&get_view("tail_corrector.up_proj.weight")?)?);
        let j_tail_gu = add_qjob(8192, 4096, tgu);
        let j_tail_down = add_qjob(2048, 4096, view_to_f32(&get_view("tail_corrector.down_proj.weight")?)?);

        // Verify 100% tensor coverage (all 181 tensors consumed, 0 missing, 0 unused)
        let all_keys: HashSet<String> = st.names().into_iter().map(|s| s.to_string()).collect();
        let unused: Vec<String> = all_keys.difference(&used).cloned().collect();
        if !unused.is_empty() {
            bail!(
                "DSpine2 loader left {} unused checkpoint tensors: {:?}",
                unused.len(),
                &unused[..unused.len().min(8)]
            );
        }
        let tensor_count = used.len();

        // 5. Parallel rayon quantization across all 2D projection matrices!
        let quantized: Vec<(Vec<u8>, Vec<u8>)> = qjobs
            .into_par_iter()
            .map(|job| {
                if use_q8 {
                    quantize_f32_to_q8_g128(&job.data, job.rows, job.cols)
                } else {
                    quantize_f32_to_q4_g128(&job.data, job.rows, job.cols, None)
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut qoffs = Vec::with_capacity(quantized.len());
        for (q, s) in &quantized {
            qoffs.push(arena.push_qmat(q, s));
        }

        let si_up = [
            qoffs[j_si_up[0]],
            qoffs[j_si_up[1]],
            qoffs[j_si_up[2]],
            qoffs[j_si_up[3]],
            qoffs[j_si_up[4]],
            qoffs[j_si_up[5]],
        ];

        let layers_vec: Vec<DSpine2LayerOff> = layer_jobs
            .into_iter()
            .map(|lj| DSpine2LayerOff {
                in_norm: lj.in_norm,
                post_norm: lj.post_norm,
                ctx_inject: qoffs[lj.j_ctx_inject],
                attn_conv: DSpine2ConvOff {
                    base_side0: lj.attn_base0,
                    base_side1: lj.attn_base1,
                    proj: qoffs[lj.j_attn_proj],
                },
                mlp_conv: DSpine2ConvOff {
                    base_side0: lj.mlp_base0,
                    base_side1: lj.mlp_base1,
                    proj: qoffs[lj.j_mlp_proj],
                },
                wq: qoffs[lj.j_wq],
                wkv: qoffs[lj.j_wkv],
                wo: qoffs[lj.j_wo],
                q_norm_1p: lj.q_norm_1p,
                k_norm_1p: lj.k_norm_1p,
                q_scale_1p: lj.q_scale_1p,
                sink_logits: lj.sink_logits,
                oad_down: qoffs[lj.j_oad_down],
                oad_up: qoffs[lj.j_oad_up],
                w_gu: qoffs[lj.j_w_gu],
                w_down: qoffs[lj.j_w_down],
                gdn: match lj.gdn {
                    GdnLayerJobs::None => DSpine2GdnReaderOff::None,
                    GdnLayerJobs::ReadOnly {
                        target_gdn_idx,
                        j_wq,
                        j_wz,
                        conv_q,
                        norm_w,
                        j_out,
                    } => DSpine2GdnReaderOff::ReadOnly {
                        target_gdn_idx,
                        wq: qoffs[j_wq],
                        wz: qoffs[j_wz],
                        conv_q,
                        norm_w,
                        out_proj: qoffs[j_out],
                    },
                    GdnLayerJobs::InBlockWy {
                        target_gdn_idx,
                        target_bnd_slot,
                        j_wqkv,
                        j_wz,
                        wab_bf16,
                        conv_qkv,
                        dt_bias,
                        a_log,
                        norm_w,
                        j_out,
                    } => DSpine2GdnReaderOff::InBlockWy {
                        target_gdn_idx,
                        target_bnd_slot,
                        wqkv: qoffs[j_wqkv],
                        wz: qoffs[j_wz],
                        wab_bf16,
                        conv_qkv,
                        dt_bias,
                        a_log,
                        norm_w,
                        out_proj: qoffs[j_out],
                    },
                },
            })
            .collect();
        let layers: [DSpine2LayerOff; DSPINE2_LAYERS] = layers_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to assemble 5 DSpine2 layers"))?;

        let hops_vec: Vec<DSpine2BridgeHopOff> = hop_jobs
            .into_iter()
            .map(|hj| DSpine2BridgeHopOff {
                read_norm: hj.read_norm,
                w_read_gd: qoffs[hj.j_read_gd],
                read_up: qoffs[hj.j_read_up],
                beta: hj.beta,
                emb_norm: hj.emb_norm,
                state_norm: hj.state_norm,
                write_proj: qoffs[hj.j_write_proj],
                write_scale: hj.write_scale,
            })
            .collect();
        let hops: [DSpine2BridgeHopOff; 2] = hops_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to assemble 2 DSpine2 QSP bridge hops"))?;

        let weights_buf = MtlBuffer::from_slice(device, &arena.bytes)?;

        Ok(Self {
            weights_buf,
            tok_to_core_buf,
            tok_to_core_cpu,
            quant_bits,
            use_full_lm,
            vocab_size,
            valid_vocab,
            checkpoint_path: safetensors_path.to_path_buf(),
            tensor_count,
            aux_norms,
            aux_down: qoffs[j_aux_down],
            aux_up: qoffs[j_aux_up],
            mtp_ew,
            mtp_hw,
            mtp_eh: qoffs[j_mtp_eh],
            si_ew,
            si_hw,
            si_down: qoffs[j_si_down],
            si_up,
            si_embed,
            ctx_proj: qoffs[j_ctx_proj],
            ctx_norm_w,
            probs_5x6,
            final_norm,
            layers,
            lm_core: qoffs[j_lm_core],
            emb_core,
            spine_q: qoffs[j_spine_q],
            spine_kv: qoffs[j_spine_kv],
            hops,
            tail_hn,
            tail_en,
            tail_gu: qoffs[j_tail_gu],
            tail_down: qoffs[j_tail_down],
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.weights_buf.len() + self.tok_to_core_buf.len()
    }

    // =========================================================================
    // Low-Level Compute Dispatch Helpers
    // =========================================================================

    #[allow(clippy::too_many_arguments)]
    fn encode_qmat(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w: QMatOff,
        y_buf: &MtlBuffer,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        let p = GemvParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            out_f32: 0,
        };
        let bufs = [
            (x_buf.raw(), x_off),
            (self.weights_buf.raw(), w.q),
            (self.weights_buf.raw(), w.s),
            (y_buf.raw(), y_off),
        ];
        if self.quant_bits == 4 {
            if b == 1 {
                let pso = ctx.pipeline("q4_gemv_t1")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(8), 1, 1),
                    (128, 1, 1),
                );
            } else {
                let pso = ctx.pipeline("q4_gemv_smallb")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &bufs,
                    &[(4, bytemuck::bytes_of(&p))],
                    (m.div_ceil(32), 1, 1),
                    (128, 1, 1),
                );
            }
        } else if b == 1 {
            let pso = ctx.pipeline("q8_gemv_t1")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso = ctx.pipeline("q8_gemv_smallb_16")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(4, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_bf16_mat(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w_off: usize,
        y_buf: &MtlBuffer,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        let tile_b: usize = if m <= 64 { 1 } else { 4 };
        let p = Bf16MatmulParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            pad: tile_b as u32,
        };
        let pso = ctx.pipeline("bf16_gemv_smalln_1sg")?;
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[
                (x_buf.raw(), x_off),
                (self.weights_buf.raw(), w_off),
                (y_buf.raw(), y_off),
            ],
            &[(3, bytemuck::bytes_of(&p))],
            (m, b.div_ceil(tile_b), 1),
            (32, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        x_off: usize,
        w_off: usize,
        y_buf: &MtlBuffer,
        y_off: usize,
        rows: usize,
    ) -> Result<()> {
        let p = RmsNormParams {
            t: rows as u32,
            group_dim: DSPINE2_HIDDEN as u32,
            num_groups: 1,
            share_w: 1,
            eps: DSPINE2_RMS_EPS,
        };
        let pso = ctx.pipeline("rmsnorm_f32w")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[
                (x_buf.raw(), x_off),
                (self.weights_buf.raw(), w_off),
                (y_buf.raw(), y_off),
            ],
            &[(3, bytemuck::bytes_of(&p))],
            (rows, 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_silu(
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        out_buf: &MtlBuffer,
        count: usize,
    ) -> Result<()> {
        let p = Ds2SiluParams {
            count: count as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso = ctx.pipeline("ds2_silu_bf16")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(x_buf.raw(), 0), (out_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&p))],
            (count.div_ceil(256), 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_swiglu(
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        gu_buf: &MtlBuffer,
        out_buf: &MtlBuffer,
        rows: usize,
        inter: usize,
    ) -> Result<()> {
        let p = Ds2SwigluParams {
            rows: rows as u32,
            inter: inter as u32,
            pad0: 0,
            pad1: 0,
        };
        let pso = ctx.pipeline("ds2_swiglu_bf16")?;
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[(gu_buf.raw(), 0), (out_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&p))],
            (inter.div_ceil(256), rows, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    fn encode_vec_add(
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        a_buf: &MtlBuffer,
        a_off: usize,
        b_buf: &MtlBuffer,
        b_off: usize,
        out_buf: &MtlBuffer,
        out_off: usize,
        count: usize,
    ) -> Result<()> {
        let p = VecAddParams {
            count: count as u32,
        };
        let pso = ctx.pipeline("vec_add_bf16")?;
        MetalContext::dispatch_1d(
            enc,
            pso,
            &[(a_buf.raw(), a_off), (b_buf.raw(), b_off), (out_buf.raw(), out_off)],
            &[(3, bytemuck::bytes_of(&p))],
            (count.div_ceil(256), 1, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_conv(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &MtlBuffer,
        proj_buf: &MtlBuffer,
        base_off: usize,
        res_buf: &MtlBuffer,
        out_buf: &MtlBuffer,
        side: u32,
        has_residual: u32,
    ) -> Result<()> {
        let p = DFlashConvParams {
            l: DSPINE2_NUM_PROPOSALS as u32,
            h: DSPINE2_HIDDEN as u32,
            g: 128,
            gs: 16,
            taps: 2,
            side,
            has_residual,
            pad: 0,
        };
        let pso = ctx.pipeline("dflash_grouped_conv")?;
        MetalContext::dispatch_2d(
            enc,
            pso,
            &[
                (x_buf.raw(), 0),
                (proj_buf.raw(), 0),
                (self.weights_buf.raw(), base_off),
                (res_buf.raw(), 0),
                (out_buf.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&p))],
            (1, DSPINE2_NUM_PROPOSALS, 1),
            (256, 1, 1),
        );
        Ok(())
    }

    // =========================================================================
    // Stages 1 + 2 + 3 Encoding (Entry -> 5 Layers -> Pass-1 Top-1024)
    // =========================================================================

    fn encode_backbone_and_pass1(
        &self,
        engine: &PupEngine,
        state: &ModelState,
        scratch: &mut DSpine2Scratch,
        shortlist: &mut DFlashShortlist,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        anc_tok: u32,
    ) -> Result<()> {
        let ctx = &engine.ctx;
        let hooks = state
            .dspine2
            .as_ref()
            .ok_or_else(|| anyhow!("DSpine2TargetHooks not enabled on ModelState"))?;

        let anc_pos = state.seq_pos;
        let valid: u32 = if anc_pos > 0 { 1 } else { 0 };
        let bnd_valid_mask = hooks.gdn_bnd_valid_mask();
        let b = DSPINE2_NUM_PROPOSALS;

        // Gather anchor embedding `raw_e [2048]` BF16 on CPU (fast core lookup, fallback to target embed)
        {
            let raw_e_dst = scratch.raw_e.as_mut_slice::<u16>(DSPINE2_HIDDEN);
            let safe_anc = if (anc_tok as usize) < self.vocab_size {
                anc_tok
            } else {
                0
            };
            let cidx = self.tok_to_core_cpu[safe_anc as usize];
            if cidx >= 0 {
                let emb_all = self.weights_buf.as_slice::<u8>(self.weights_buf.len());
                let byte_off = self.emb_core + (cidx as usize) * DSPINE2_HIDDEN * 2;
                let src = &emb_all[byte_off..byte_off + DSPINE2_HIDDEN * 2];
                for (dst, chunk) in raw_e_dst.iter_mut().zip(src.chunks_exact(2)) {
                    *dst = u16::from_le_bytes([chunk[0], chunk[1]]);
                }
            } else {
                engine.embed.gather_1stream_bf16(&[safe_anc], raw_e_dst)?;
            }
        }

        // ---------------------------------------------------------------------
        // Stage 1: Entry Init (aux_fusion + mtp_slot0 + slot_init + ctx_delta)
        // ---------------------------------------------------------------------
        let entry_p = Ds2EntryParams {
            h: DSPINE2_HIDDEN as u32,
            valid,
            eps: DSPINE2_RMS_EPS,
            pad: 0,
        };
        {
            let pso = ctx.pipeline("ds2_entry_aux_and_taps")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[
                    (hooks.aux_prev.raw(), 0),
                    (self.weights_buf.raw(), self.aux_norms),
                    (hooks.h_prev.raw(), 0),
                    (self.weights_buf.raw(), self.probs_5x6),
                    (scratch.aux_cat.raw(), 0),
                    (scratch.taps6.raw(), 0),
                    (scratch.res_ctx.raw(), 0),
                ],
                &[(7, bytemuck::bytes_of(&entry_p))],
                (1, 6, 1),
                (256, 1, 1),
            );
        }
        self.encode_qmat(ctx, enc, &scratch.aux_cat, 0, self.aux_down, &scratch.aux_lat, 0, 512, 10240, 1)?;
        Self::encode_silu(ctx, enc, &scratch.aux_lat, &scratch.aux_lat, 512)?;
        self.encode_qmat(ctx, enc, &scratch.aux_lat, 0, self.aux_up, &scratch.aux_up_out, 0, 2048, 512, 1)?;
        self.encode_qmat(ctx, enc, &scratch.taps6, 0, self.ctx_proj, &scratch.base_ctx, 0, 2048, 12288, 1)?;

        {
            let pso = ctx.pipeline("ds2_entry_embed_and_cats")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[
                    (scratch.raw_e.raw(), 0),
                    (hooks.h_prev.raw(), 0),
                    (scratch.aux_up_out.raw(), 0),
                    (self.weights_buf.raw(), self.mtp_ew),
                    (self.weights_buf.raw(), self.mtp_hw),
                    (self.weights_buf.raw(), self.si_ew),
                    (self.weights_buf.raw(), self.si_hw),
                    (scratch.base_ctx.raw(), 0),
                    (scratch.res_ctx.raw(), 0),
                    (self.weights_buf.raw(), self.ctx_norm_w),
                    (scratch.anc_rms.raw(), 0),
                    (scratch.mtp_cat.raw(), 0),
                    (scratch.si_cat.raw(), 0),
                    (scratch.ctx5.raw(), 0),
                ],
                &[(14, bytemuck::bytes_of(&entry_p))],
                (1, 7, 1),
                (256, 1, 1),
            );
        }

        self.encode_qmat(ctx, enc, &scratch.mtp_cat, 0, self.mtp_eh, &scratch.mtp_delta, 0, 2048, 4096, 1)?;
        self.encode_qmat(ctx, enc, &scratch.si_cat, 0, self.si_down, &scratch.si_lat, 0, 3072, 4096, 1)?;
        Self::encode_silu(ctx, enc, &scratch.si_lat, &scratch.si_lat, 3072)?;
        for j in 0..6usize {
            self.encode_qmat(
                ctx,
                enc,
                &scratch.si_lat,
                j * 512 * 2,
                self.si_up[j],
                &scratch.tail_delta,
                j * DSPINE2_HIDDEN * 2,
                2048,
                512,
                1,
            )?;
        }
        for l in 0..DSPINE2_LAYERS {
            self.encode_qmat(
                ctx,
                enc,
                &scratch.ctx5,
                l * DSPINE2_HIDDEN * 2,
                self.layers[l].ctx_inject,
                &scratch.ctx_delta,
                l * DSPINE2_HIDDEN * 2,
                2048,
                2048,
                1,
            )?;
        }

        {
            let pso = ctx.pipeline("ds2_entry_assemble_h")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &[
                    (scratch.raw_e.raw(), 0),
                    (scratch.mtp_delta.raw(), 0),
                    (self.weights_buf.raw(), self.si_embed),
                    (scratch.tail_delta.raw(), 0),
                    (scratch.anc_rms.raw(), 0),
                    (scratch.ctx_delta.raw(), 0),
                    (self.weights_buf.raw(), self.layers[0].in_norm),
                    (scratch.h.raw(), 0),
                    (scratch.hn.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&entry_p))],
                (1, b, 1),
                (256, 1, 1),
            );
        }

        // ---------------------------------------------------------------------
        // Stage 2: 5 Decoder Layers (B = 7)
        // ---------------------------------------------------------------------
        for li in 0..DSPINE2_LAYERS {
            let lp = &self.layers[li];

            // 2A. Pre-attn wrapped 2-tap causal dynamic conv
            self.encode_qmat(ctx, enc, &scratch.hn, 0, lp.attn_conv.proj, &scratch.conv_proj, 0, 512, 2048, b)?;
            self.encode_conv(
                ctx,
                enc,
                &scratch.hn,
                &scratch.conv_proj,
                lp.attn_conv.base_side0,
                &scratch.h,
                &scratch.hn_conv,
                0,
                0,
            )?;

            // 2B. QSA Reader reading target `state.qsa[5 + li]` directly in Hadamard-64 TQ4!
            self.encode_qmat(ctx, enc, &scratch.hn_conv, 0, lp.wq, &scratch.q_gate, 0, 8192, 2048, b)?;
            self.encode_qmat(ctx, enc, &scratch.hn_conv, 0, lp.wkv, &scratch.kv_blk_raw, 0, 1024, 2048, b)?;
            {
                let prep_p = Ds2QsaPrepParams {
                    b: b as u32,
                    anc_pos: anc_pos as i32,
                    eps: DSPINE2_RMS_EPS,
                    neg_log2_step: DSPINE2_QSA_NEG_LOG2_STEP,
                };
                let pso = ctx.pipeline("ds2_qsa_qk_prep")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso,
                    &[
                        (scratch.q_gate.raw(), 0),
                        (scratch.kv_blk_raw.raw(), 0),
                        (self.weights_buf.raw(), lp.q_norm_1p),
                        (self.weights_buf.raw(), lp.k_norm_1p),
                        (self.weights_buf.raw(), lp.q_scale_1p),
                        (scratch.q_rot.raw(), 0),
                        (scratch.gate.raw(), 0),
                        (scratch.k_blk.raw(), 0),
                        (scratch.v_blk.raw(), 0),
                    ],
                    &[(9, bytemuck::bytes_of(&prep_p))],
                    (20, b, 1),
                    (128, 1, 1),
                );
            }

            let target_qsa = &state.qsa[5 + li];
            let prefix_len = target_qsa.offset.min(target_qsa.gpu_cap);
            let has_pre: u32 = if valid != 0 && prefix_len > 0 { 1 } else { 0 };
            let use_sparse = has_pre != 0 && prefix_len > DSPINE2_K_SEL && target_qsa.n_pooled > 0;
            let tail_start = if use_sparse {
                prefix_len.saturating_sub(DSPINE2_W_LOC)
            } else {
                0
            };

            if use_sparse {
                // Run target QSA sparse indexer on `hooks.qsa_query_prev[li]` at position `anc_pos - 1`
                let k_sel_in = engine.encode_dspine2_qsa_indexer(
                    enc,
                    state,
                    li,
                    &hooks.qsa_query_prev,
                    li * DSPINE2_HIDDEN * 2,
                    anc_pos - 1,
                )?;
                let fp = Ds2FilterSparseParams {
                    k_sel_in: k_sel_in as u32,
                    max_out: DSPINE2_MAX_SPARSE_BLKS as u32,
                    tail_start: tail_start as i32,
                    pad: 0,
                };
                let pso = ctx.pipeline("ds2_filter_sparse_blocks")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso,
                    &[
                        (state.scratch.sel_blocks.raw(), 0),
                        (scratch.sel_filtered.raw(), 0),
                        (scratch.n_sparse.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&fp))],
                    (1, 1, 1),
                    (1, 1, 1),
                );
            }

            let splits: u32 = if has_pre != 0 && prefix_len >= 256 { 4 } else { 1 };
            let attn_p = Ds2QsaAttnParams {
                b: b as u32,
                k_cap: target_qsa.gpu_cap as u32,
                prefix_len: prefix_len as i32,
                tail_start: tail_start as i32,
                splits,
                has_sparse: use_sparse as u32,
                has_pre,
                scale: DSPINE2_QSA_SCALE,
            };
            if has_pre != 0 {
                let pso_p1 = ctx.pipeline("ds2_qsa_tq4_attn_p1")?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_p1,
                    &[
                        (scratch.q_rot.raw(), 0),
                        (target_qsa.k_codes.raw(), 0),
                        (target_qsa.k_scales.raw(), 0),
                        (target_qsa.v_codes.raw(), 0),
                        (target_qsa.v_scales.raw(), 0),
                        (scratch.sel_filtered.raw(), 0),
                        (scratch.n_sparse.raw(), 0),
                        (scratch.part_o.raw(), 0),
                        (scratch.part_m.raw(), 0),
                        (scratch.part_l.raw(), 0),
                    ],
                    &[(10, bytemuck::bytes_of(&attn_p))],
                    (1, 2, b * (splits as usize)),
                    (32, 8, 1),
                );
            }
            {
                let pso_p2 = ctx.pipeline("ds2_qsa_tq4_attn_p2")?;
                MetalContext::dispatch_3d(
                    enc,
                    pso_p2,
                    &[
                        (scratch.q_rot.raw(), 0),
                        (scratch.k_blk.raw(), 0),
                        (scratch.v_blk.raw(), 0),
                        (scratch.part_o.raw(), 0),
                        (scratch.part_m.raw(), 0),
                        (scratch.part_l.raw(), 0),
                        (self.weights_buf.raw(), lp.sink_logits),
                        (scratch.gate.raw(), 0),
                        (scratch.attn_heads.raw(), 0),
                    ],
                    &[(9, bytemuck::bytes_of(&attn_p))],
                    (1, 16, b),
                    (32, 4, 1),
                );
            }

            // o_proj + o_adapt_up(SiLU(o_adapt_down(ao)))
            self.encode_qmat(ctx, enc, &scratch.attn_heads, 0, lp.wo, &scratch.ao, 0, 2048, 4096, b)?;
            self.encode_qmat(ctx, enc, &scratch.ao, 0, lp.oad_down, &scratch.oad_mid, 0, 256, 2048, b)?;
            Self::encode_silu(ctx, enc, &scratch.oad_mid, &scratch.oad_mid, b * 256)?;
            self.encode_qmat(ctx, enc, &scratch.oad_mid, 0, lp.oad_up, &scratch.oad_out, 0, 2048, 256, b)?;
            Self::encode_vec_add(ctx, enc, &scratch.ao, 0, &scratch.oad_out, 0, &scratch.ao, 0, b * DSPINE2_HIDDEN)?;

            // 2C. Non-Mutating GDN Reader (L2 readonly; L3 & L4 exact 7x7 Neumann WY)
            match lp.gdn {
                DSpine2GdnReaderOff::None => {}
                DSpine2GdnReaderOff::ReadOnly {
                    target_gdn_idx,
                    wq,
                    wz,
                    conv_q,
                    norm_w,
                    out_proj,
                } => {
                    let bnd_off = 0usize; // slot 0 = layer 34
                    let cat_p = Ds2GdnCatParams {
                        h: DSPINE2_HIDDEN as u32,
                        b: b as u32,
                        bnd_valid_mask,
                        pad: 0,
                    };
                    let pso_cat = ctx.pipeline("ds2_gdn_cat_bnd_cur")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso_cat,
                        &[
                            (hooks.gdn_bnd_hist.raw(), bnd_off),
                            (scratch.hn_conv.raw(), 0),
                            (scratch.gdn_in10.raw(), 0),
                        ],
                        &[(3, bytemuck::bytes_of(&cat_p))],
                        (1, 3 + b, 1),
                        (256, 1, 1),
                    );
                    self.encode_qmat(ctx, enc, &scratch.gdn_in10, 0, wq, &scratch.gdn_qkv10, 0, 2048, 2048, 3 + b)?;
                    self.encode_qmat(ctx, enc, &scratch.hn_conv, 0, wz, &scratch.gdn_z, 0, 4096, 2048, b)?;

                    let conv_p = Ds2GdnConvParams {
                        b: b as u32,
                        bnd_valid_mask,
                        mode_wy: 0,
                        pad: 0,
                    };
                    let pso_conv = ctx.pipeline("ds2_gdn_conv_and_gates")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso_conv,
                        &[
                            (scratch.gdn_qkv10.raw(), 0),
                            (self.weights_buf.raw(), conv_q),
                            (scratch.gdn_ab.raw(), 0),
                            (self.weights_buf.raw(), 0),
                            (self.weights_buf.raw(), 0),
                            (scratch.gdn_q_f32.raw(), 0),
                            (scratch.gdn_k_f32.raw(), 0),
                            (scratch.gdn_v_f32.raw(), 0),
                            (scratch.gdn_g_f32.raw(), 0),
                            (scratch.gdn_b_f32.raw(), 0),
                        ],
                        &[(10, bytemuck::bytes_of(&conv_p))],
                        (16, b, 1),
                        (32, 1, 1),
                    );

                    let rd_p = Ds2GdnReadParams {
                        b: b as u32,
                        s_valid: valid,
                        eps: DSPINE2_RMS_EPS,
                        scale: DSPINE2_GDN_SCALE,
                    };
                    let pso_ro = ctx.pipeline("ds2_gdn_readonly")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_ro,
                        &[
                            (scratch.gdn_q_f32.raw(), 0),
                            (state.gdn[target_gdn_idx].ssm_state.raw(), 0),
                            (scratch.gdn_z.raw(), 0),
                            (self.weights_buf.raw(), norm_w),
                            (scratch.gdn_og.raw(), 0),
                        ],
                        &[(5, bytemuck::bytes_of(&rd_p))],
                        (32, 1, 1),
                        (128, 1, 1),
                    );

                    self.encode_qmat(ctx, enc, &scratch.gdn_og, 0, out_proj, &scratch.gdn_out, 0, 2048, 4096, b)?;
                    Self::encode_vec_add(ctx, enc, &scratch.ao, 0, &scratch.gdn_out, 0, &scratch.ao, 0, b * DSPINE2_HIDDEN)?;
                }
                DSpine2GdnReaderOff::InBlockWy {
                    target_gdn_idx,
                    target_bnd_slot,
                    wqkv,
                    wz,
                    wab_bf16,
                    conv_qkv,
                    dt_bias,
                    a_log,
                    norm_w,
                    out_proj,
                } => {
                    let bnd_off = target_bnd_slot * DSpine2TargetHooks::GDN_HIST_ROWS * DSPINE2_HIDDEN * 2;
                    let cat_p = Ds2GdnCatParams {
                        h: DSPINE2_HIDDEN as u32,
                        b: b as u32,
                        bnd_valid_mask,
                        pad: 0,
                    };
                    let pso_cat = ctx.pipeline("ds2_gdn_cat_bnd_cur")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso_cat,
                        &[
                            (hooks.gdn_bnd_hist.raw(), bnd_off),
                            (scratch.hn_conv.raw(), 0),
                            (scratch.gdn_in10.raw(), 0),
                        ],
                        &[(3, bytemuck::bytes_of(&cat_p))],
                        (1, 3 + b, 1),
                        (256, 1, 1),
                    );
                    self.encode_qmat(ctx, enc, &scratch.gdn_in10, 0, wqkv, &scratch.gdn_qkv10, 0, 8192, 2048, 3 + b)?;
                    self.encode_qmat(ctx, enc, &scratch.hn_conv, 0, wz, &scratch.gdn_z, 0, 4096, 2048, b)?;
                    self.encode_bf16_mat(ctx, enc, &scratch.hn_conv, 0, wab_bf16, &scratch.gdn_ab, 0, 64, 2048, b)?;

                    let conv_p = Ds2GdnConvParams {
                        b: b as u32,
                        bnd_valid_mask,
                        mode_wy: 1,
                        pad: 0,
                    };
                    let pso_conv = ctx.pipeline("ds2_gdn_conv_and_gates")?;
                    MetalContext::dispatch_2d(
                        enc,
                        pso_conv,
                        &[
                            (scratch.gdn_qkv10.raw(), 0),
                            (self.weights_buf.raw(), conv_qkv),
                            (scratch.gdn_ab.raw(), 0),
                            (self.weights_buf.raw(), a_log),
                            (self.weights_buf.raw(), dt_bias),
                            (scratch.gdn_q_f32.raw(), 0),
                            (scratch.gdn_k_f32.raw(), 0),
                            (scratch.gdn_v_f32.raw(), 0),
                            (scratch.gdn_g_f32.raw(), 0),
                            (scratch.gdn_b_f32.raw(), 0),
                        ],
                        &[(10, bytemuck::bytes_of(&conv_p))],
                        (64, b, 1),
                        (32, 1, 1),
                    );

                    let rd_p = Ds2GdnReadParams {
                        b: b as u32,
                        s_valid: valid,
                        eps: DSPINE2_RMS_EPS,
                        scale: DSPINE2_GDN_SCALE,
                    };
                    let pso_wy = ctx.pipeline("ds2_gdn_inblock_wy7")?;
                    MetalContext::dispatch_1d(
                        enc,
                        pso_wy,
                        &[
                            (scratch.gdn_q_f32.raw(), 0),
                            (scratch.gdn_k_f32.raw(), 0),
                            (scratch.gdn_v_f32.raw(), 0),
                            (scratch.gdn_g_f32.raw(), 0),
                            (scratch.gdn_b_f32.raw(), 0),
                            (state.gdn[target_gdn_idx].ssm_state.raw(), 0),
                            (scratch.gdn_z.raw(), 0),
                            (self.weights_buf.raw(), norm_w),
                            (scratch.gdn_og.raw(), 0),
                        ],
                        &[(9, bytemuck::bytes_of(&rd_p))],
                        (32, 1, 1),
                        (128, 1, 1),
                    );

                    self.encode_qmat(ctx, enc, &scratch.gdn_og, 0, out_proj, &scratch.gdn_out, 0, 2048, 4096, b)?;
                    Self::encode_vec_add(ctx, enc, &scratch.ao, 0, &scratch.gdn_out, 0, &scratch.ao, 0, b * DSPINE2_HIDDEN)?;
                }
            }

            // 2D. Post-attn wrapped conv + residual -> h
            self.encode_conv(
                ctx,
                enc,
                &scratch.ao,
                &scratch.conv_proj,
                lp.attn_conv.base_side1,
                &scratch.h,
                &scratch.h,
                1,
                1,
            )?;

            // 2E. QSP Token Spine Bridge (layers 3 & 4, pre-MLP!)
            if li == 3 || li == 4 {
                let hop = &self.hops[li - 3];
                let s_rows = b - 1; // 6
                self.encode_rmsnorm(ctx, enc, &scratch.h, 0, hop.read_norm, &scratch.qsp_hq, 0, s_rows)?;
                self.encode_qmat(ctx, enc, &scratch.qsp_hq, 0, hop.w_read_gd, &scratch.qsp_gd, 0, 768, 2048, s_rows)?;
                Self::encode_swiglu(ctx, enc, &scratch.qsp_gd, &scratch.qsp_sw, s_rows, 384)?;
                self.encode_qmat(ctx, enc, &scratch.qsp_sw, 0, hop.read_up, &scratch.qsp_up, 0, 2048, 384, s_rows)?;
                Self::encode_vec_add(ctx, enc, &scratch.qsp_hq, 0, &scratch.qsp_up, 0, &scratch.qsp_hq, 0, s_rows * DSPINE2_HIDDEN)?;

                // Project h_q [6, 2048] @ lm_core [8192, 2048]^T -> [6, 8192] bf16
                self.encode_qmat(
                    ctx,
                    enc,
                    &scratch.qsp_hq,
                    0,
                    self.lm_core,
                    &scratch.qsp_logits,
                    0,
                    DSPINE2_QSP_CORE_K,
                    DSPINE2_HIDDEN,
                    s_rows,
                )?;

                // Top-16 softmax -> emb_core weighted mix -> e_in [7, 2048]
                let t16_p = Ds2QspTop16Params {
                    s: s_rows as u32,
                    k: DSPINE2_QSP_CORE_K as u32,
                    beta: hop.beta,
                    pad: 0,
                };
                let pso_t16 = ctx.pipeline("ds2_qsp_top16_softmax")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_t16,
                    &[
                        (scratch.qsp_logits.raw(), 0),
                        (scratch.qsp_top16_ids.raw(), 0),
                        (scratch.qsp_top16_probs.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&t16_p))],
                    (s_rows, 1, 1),
                    (128, 1, 1),
                );

                let mix_p = Ds2QspMixParams {
                    b: b as u32,
                    h: DSPINE2_HIDDEN as u32,
                    pad0: 0,
                    pad1: 0,
                };
                let pso_mix = ctx.pipeline("ds2_qsp_emb_mix")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_mix,
                    &[
                        (scratch.raw_e.raw(), 0),
                        (self.weights_buf.raw(), self.emb_core),
                        (scratch.qsp_top16_ids.raw(), 0),
                        (scratch.qsp_top16_probs.raw(), 0),
                        (scratch.qsp_e_in.raw(), 0),
                    ],
                    &[(5, bytemuck::bytes_of(&mix_p))],
                    (DSPINE2_HIDDEN.div_ceil(256), b, 1),
                    (256, 1, 1),
                );

                // 8-head causal ALiBi spine attention (D=512, nh=8, hd=64)
                self.encode_rmsnorm(ctx, enc, &scratch.h, 0, hop.state_norm, &scratch.qsp_h_norm, 0, b)?;
                self.encode_rmsnorm(ctx, enc, &scratch.qsp_e_in, 0, hop.emb_norm, &scratch.qsp_e_norm, 0, b)?;
                self.encode_qmat(ctx, enc, &scratch.qsp_h_norm, 0, self.spine_q, &scratch.qsp_q, 0, 512, 2048, b)?;
                self.encode_qmat(ctx, enc, &scratch.qsp_e_norm, 0, self.spine_kv, &scratch.qsp_kv, 0, 1024, 2048, b)?;

                let alibi_p = Ds2QspAlibiParams {
                    b: b as u32,
                    nh: 8,
                    hd: 64,
                    scale: 0.125,
                };
                let pso_alibi = ctx.pipeline("ds2_qsp_alibi_attn")?;
                MetalContext::dispatch_1d(
                    enc,
                    pso_alibi,
                    &[
                        (scratch.qsp_q.raw(), 0),
                        (scratch.qsp_kv.raw(), 0),
                        (scratch.qsp_u.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&alibi_p))],
                    (8, 1, 1),
                    (32, 1, 1),
                );

                self.encode_qmat(ctx, enc, &scratch.qsp_u, 0, hop.write_proj, &scratch.qsp_delta, 0, 2048, 512, b)?;
                let wr_p = Ds2QspWriteParams {
                    b: b as u32,
                    h: DSPINE2_HIDDEN as u32,
                    write_scale: hop.write_scale,
                    pad: 0,
                };
                let pso_wr = ctx.pipeline("ds2_qsp_write_residual")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_wr,
                    &[(scratch.h.raw(), 0), (scratch.qsp_delta.raw(), 0)],
                    &[(2, bytemuck::bytes_of(&wr_p))],
                    (1, b, 1),
                    (256, 1, 1),
                );
            }

            // 2F. Conv-wrapped SwiGLU MLP (inter = 6144)
            self.encode_rmsnorm(ctx, enc, &scratch.h, 0, lp.post_norm, &scratch.hn, 0, b)?;
            self.encode_qmat(ctx, enc, &scratch.hn, 0, lp.mlp_conv.proj, &scratch.conv_proj, 0, 512, 2048, b)?;
            self.encode_conv(
                ctx,
                enc,
                &scratch.hn,
                &scratch.conv_proj,
                lp.mlp_conv.base_side0,
                &scratch.h,
                &scratch.hn_conv,
                0,
                0,
            )?;
            self.encode_qmat(ctx, enc, &scratch.hn_conv, 0, lp.w_gu, &scratch.mlp_gu, 0, 2 * DSPINE2_INTER, 2048, b)?;
            Self::encode_swiglu(ctx, enc, &scratch.mlp_gu, &scratch.mlp_mid, b, DSPINE2_INTER)?;
            self.encode_qmat(ctx, enc, &scratch.mlp_mid, 0, lp.w_down, &scratch.mlp_out, 0, 2048, DSPINE2_INTER, b)?;
            self.encode_conv(
                ctx,
                enc,
                &scratch.mlp_out,
                &scratch.conv_proj,
                lp.mlp_conv.base_side1,
                &scratch.h,
                &scratch.h,
                1,
                1,
            )?;

            // 2G. Layer epilogue: + ctx_delta[li+1] & next in_norm, OR final_norm
            if li + 1 == DSPINE2_LAYERS {
                self.encode_rmsnorm(ctx, enc, &scratch.h, 0, self.final_norm, &scratch.hn, 0, b)?;
            } else {
                let ep_p = Ds2BroadcastNormParams {
                    b: b as u32,
                    h: DSPINE2_HIDDEN as u32,
                    add_ctx: valid,
                    eps: DSPINE2_RMS_EPS,
                };
                let pso_ep = ctx.pipeline("ds2_add_broadcast_and_rmsnorm")?;
                MetalContext::dispatch_2d(
                    enc,
                    pso_ep,
                    &[
                        (scratch.h.raw(), 0),
                        (scratch.ctx_delta.raw(), (li + 1) * DSPINE2_HIDDEN * 2),
                        (self.weights_buf.raw(), self.layers[li + 1].in_norm),
                        (scratch.hn.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&ep_p))],
                    (1, b, 1),
                    (256, 1, 1),
                );
            }
        }

        // `scratch.hn` is now `h_raw [7, 2048]` BF16!
        // Compute `h_tail = rms(h_raw, tail_hn)` for Stage 4!
        self.encode_rmsnorm(ctx, enc, &scratch.hn, 0, self.tail_hn, &scratch.h_tail, 0, b)?;

        // ---------------------------------------------------------------------
        // Stage 3: Pass-1 Target LM-Head Shortlist -> Top-1024 Candidate IDs
        // ---------------------------------------------------------------------
        let (p1_buf_ref, v_short, row_stride, map_tiles): (&MtlBuffer, usize, usize, u32) =
            if self.use_full_lm {
                if scratch.p1_logits_full.is_none() {
                    scratch.p1_logits_full = Some(MtlBuffer::alloc(
                        &ctx.device,
                        b * self.vocab_size * std::mem::size_of::<f32>(),
                    )?);
                }
                let full_buf = scratch.p1_logits_full.as_ref().unwrap();
                engine.encode_lm_head_full(enc, &scratch.hn, 0, full_buf, 0, b)?;
                (full_buf, self.valid_vocab, self.vocab_size, 0u32)
            } else {
                shortlist.sync();
                let m_active = shortlist.num_tiles();
                engine.encode_lm_head_shortlist(
                    enc,
                    &scratch.hn,
                    0,
                    shortlist.buffer(),
                    0,
                    &scratch.p1_logits_short,
                    0,
                    b,
                    m_active,
                )?;
                let cols = shortlist.num_cols();
                (&scratch.p1_logits_short, cols, cols, 1u32)
            };

        let tk_p = Ds2Topk1024Params {
            b: b as u32,
            v_short: v_short as u32,
            row_stride: row_stride as u32,
            k_out: DSPINE2_PASS1_TOPK as u32,
            map_tiles,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let pso_tk = ctx.pipeline("ds2_tail_topk1024")?;
        MetalContext::dispatch_2d(
            enc,
            pso_tk,
            &[
                (p1_buf_ref.raw(), 0),
                (shortlist.buffer().raw(), 0),
                (scratch.cand_ids.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&tk_p))],
            (1, b, 1),
            (256, 1, 1),
        );

        Ok(())
    }

    /// Encode ONE serial step `s in 0..7` of Stage 4 (Pass-2 Causal Dual Tail) onto `enc`.
    #[allow(clippy::too_many_arguments)]
    fn encode_tail_step(
        &self,
        engine: &PupEngine,
        scratch: &DSpine2Scratch,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        step_s: usize,
        use_fallback: bool,
        run_argmax: bool,
    ) -> Result<()> {
        let ctx = &engine.ctx;
        let (has_metal_embed, emb_raw, emb_q_off, emb_qh_off, emb_s_off) =
            if let Some(mb) = engine.embed.metal_buf() {
                let kind = if engine.embed.embed_bits == 6 { 2u32 } else { 1u32 };
                (
                    kind,
                    mb.raw(),
                    engine.embed.q_or_ql_offset(),
                    engine.embed.qh_offset(),
                    engine.embed.s_offset(),
                )
            } else {
                (0u32, scratch.emb_fallback.raw(), 0usize, 0usize, 0usize)
            };

        let prep_p = Ds2TailPrepParams {
            h: DSPINE2_HIDDEN as u32,
            vocab_size: self.vocab_size as u32,
            step_s: step_s as u32,
            has_metal_embed,
            use_fallback: use_fallback as u32,
            eps: DSPINE2_RMS_EPS,
            pad0: 0,
            pad1: 0,
        };
        let pso_prep = ctx.pipeline("ds2_tail_prep_cat")?;
        MetalContext::dispatch_1d(
            enc,
            pso_prep,
            &[
                (scratch.h_tail.raw(), step_s * DSPINE2_HIDDEN * 2),
                (scratch.cur_tok_buf.raw(), 0),
                (self.tok_to_core_buf.raw(), 0),
                (self.weights_buf.raw(), self.emb_core),
                (scratch.emb_fallback.raw(), 0),
                (emb_raw, emb_q_off),
                (emb_raw, emb_qh_off),
                (emb_raw, emb_s_off),
                (self.weights_buf.raw(), self.tail_en),
                (scratch.tail_cat.raw(), 0),
                (scratch.miss_step_buf.raw(), 0),
            ],
            &[(11, bytemuck::bytes_of(&prep_p))],
            (1, 1, 1),
            (256, 1, 1),
        );

        // tail_corrector SwiGLU MLP (B = 1): [4096] -> [8192] -> SwiGLU [4096] -> [2048] + h_raw[s]
        self.encode_qmat(ctx, enc, &scratch.tail_cat, 0, self.tail_gu, &scratch.tail_gu, 0, 8192, 4096, 1)?;
        Self::encode_swiglu(ctx, enc, &scratch.tail_gu, &scratch.tail_sw, 1, 4096)?;
        self.encode_qmat(ctx, enc, &scratch.tail_sw, 0, self.tail_down, &scratch.tail_down, 0, 2048, 4096, 1)?;
        Self::encode_vec_add(
            ctx,
            enc,
            &scratch.hn,
            step_s * DSPINE2_HIDDEN * 2,
            &scratch.tail_down,
            0,
            &scratch.tail_x,
            0,
            DSPINE2_HIDDEN,
        )?;

        // Scattered 1024-row dot product against target Q8 or Q6 lm_head!
        let (lm_bits, lm_q_off, lm_qh_off, lm_s_off) = engine.lm_head_offsets();
        let dot_p = Ds2GatherDotParams {
            k: DSPINE2_PASS1_TOPK as u32,
            n: DSPINE2_HIDDEN as u32,
            vocab_size: self.vocab_size as u32,
            pad: 0,
        };
        let cand_off = step_s * DSPINE2_PASS1_TOPK * 4;
        if lm_bits == 6 {
            let pso_dot = ctx.pipeline("ds2_gather_dot_q6")?;
            MetalContext::dispatch_1d(
                enc,
                pso_dot,
                &[
                    (scratch.tail_x.raw(), 0),
                    (scratch.cand_ids.raw(), cand_off),
                    (engine.shared_buf.raw(), lm_q_off),
                    (engine.shared_buf.raw(), lm_qh_off),
                    (engine.shared_buf.raw(), lm_s_off),
                    (scratch.tail_scores.raw(), 0),
                ],
                &[(6, bytemuck::bytes_of(&dot_p))],
                (DSPINE2_PASS1_TOPK.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
        } else {
            let pso_dot = ctx.pipeline("ds2_gather_dot_q8")?;
            MetalContext::dispatch_1d(
                enc,
                pso_dot,
                &[
                    (scratch.tail_x.raw(), 0),
                    (scratch.cand_ids.raw(), cand_off),
                    (engine.shared_buf.raw(), lm_q_off),
                    (engine.shared_buf.raw(), lm_s_off),
                    (scratch.tail_scores.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&dot_p))],
                (DSPINE2_PASS1_TOPK.div_ceil(4), 1, 1),
                (128, 1, 1),
            );
        }

        if run_argmax {
            let am_p = Ds2ArgmaxParams {
                k: DSPINE2_PASS1_TOPK as u32,
                step_s: step_s as u32,
                pad0: 0,
                pad1: 0,
            };
            let pso_am = ctx.pipeline("ds2_argmax_1024")?;
            MetalContext::dispatch_1d(
                enc,
                pso_am,
                &[
                    (scratch.tail_scores.raw(), 0),
                    (scratch.cand_ids.raw(), cand_off),
                    (scratch.draft_out.raw(), 0),
                    (scratch.cur_tok_buf.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&am_p))],
                (1, 1, 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    // =========================================================================
    // Public Proposal APIs (Greedy + Lossless Sampled)
    // =========================================================================

    /// Propose `7` speculative draft tokens starting from `anc_tok` (at position `state.seq_pos`),
    /// reading target QSA TQ4 KV caches (`state.qsa[5..=9]`) and target GDN states (`state.gdn[26, 29]`)
    /// directly in place with ZERO draft KV cache and ZERO mutation of target state!
    ///
    /// Executes the entire 5-layer backbone + 2 QSP bridge hops + Pass-1 shortlist + 7-step Pass-2
    /// causal tail walk in **ONE single `MTLCommandBuffer`** (with transparent CPU SSD fallback only
    /// if a rare non-core token occurs in `SsdStream` mode).
    pub fn propose_block(
        &self,
        engine: &PupEngine,
        state: &ModelState,
        scratch: &mut DSpine2Scratch,
        shortlist: &mut DFlashShortlist,
        anc_tok: u32,
    ) -> Result<[u32; DSPINE2_NUM_PROPOSALS]> {
        let safe_anc = if (anc_tok as usize) < self.vocab_size {
            anc_tok
        } else {
            0
        };
        scratch.cur_tok_buf.as_mut_slice::<u32>(1)[0] = safe_anc;
        scratch.miss_step_buf.as_mut_slice::<u32>(1)[0] = DSPINE2_NUM_PROPOSALS as u32;

        // If SsdStream and anchor token is not in emb_core, pre-populate emb_fallback for step 0!
        let anc_in_core = self.tok_to_core_cpu[safe_anc as usize] >= 0;
        let step0_fallback = !anc_in_core && engine.embed.metal_buf().is_none();
        if step0_fallback {
            let dst = scratch.emb_fallback.as_mut_slice::<u16>(DSPINE2_HIDDEN);
            engine.embed.gather_1stream_bf16(&[safe_anc], dst)?;
        }

        let cb = engine.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        self.encode_backbone_and_pass1(engine, state, scratch, shortlist, &enc, safe_anc)?;
        for s in 0..DSPINE2_NUM_PROPOSALS {
            self.encode_tail_step(engine, scratch, &enc, s, s == 0 && step0_fallback, true)?;
        }
        enc.endEncoding();
        cb.commit();
        engine
            .ctx
            .wait_completed_if_checked(&cb, engine.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;

        // Check for rare non-core token miss during Pass-2 in SsdStream mode and resume cleanly
        let mut miss = scratch.miss_step_buf.as_slice::<u32>(1)[0] as usize;
        while miss < DSPINE2_NUM_PROPOSALS {
            let cur_tok = if miss == 0 {
                safe_anc
            } else {
                scratch.draft_out.as_slice::<u32>(DSPINE2_NUM_PROPOSALS)[miss - 1]
            };
            let safe_cur = if (cur_tok as usize) < self.vocab_size {
                cur_tok
            } else {
                0
            };
            {
                let dst = scratch.emb_fallback.as_mut_slice::<u16>(DSPINE2_HIDDEN);
                engine.embed.gather_1stream_bf16(&[safe_cur], dst)?;
            }
            scratch.cur_tok_buf.as_mut_slice::<u32>(1)[0] = safe_cur;
            scratch.miss_step_buf.as_mut_slice::<u32>(1)[0] = DSPINE2_NUM_PROPOSALS as u32;

            let rcb = engine.ctx.new_command_buffer();
            let renc = MetalContext::new_serial_encoder(&rcb);
            for s in miss..DSPINE2_NUM_PROPOSALS {
                self.encode_tail_step(engine, scratch, &renc, s, s == miss, true)?;
            }
            renc.endEncoding();
            rcb.commit();
            engine
                .ctx
                .wait_completed_if_checked(&rcb, engine.expert_store.is_resident())
                .map_err(|e| anyhow!(e))?;
            miss = scratch.miss_step_buf.as_slice::<u32>(1)[0] as usize;
        }

        let mut out = [0u32; DSPINE2_NUM_PROPOSALS];
        out.copy_from_slice(scratch.draft_out.as_slice::<u32>(DSPINE2_NUM_PROPOSALS));
        Ok(out)
    }

    /// Sampled DSpine2 proposal returning `[u32; 7]` plus `[7, 1024]` candidate IDs & probabilities
    /// for 100% lossless Leviathan-Chen speculative verification.
    pub fn propose_block_sampled(
        &self,
        engine: &PupEngine,
        state: &ModelState,
        scratch: &mut DSpine2Scratch,
        shortlist: &mut DFlashShortlist,
        anc_tok: u32,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<DSpine2SampledDraft> {
        let safe_anc = if (anc_tok as usize) < self.vocab_size {
            anc_tok
        } else {
            0
        };

        // Run Stages 1 + 2 + 3 in ONE CB
        let cb = engine.ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        self.encode_backbone_and_pass1(engine, state, scratch, shortlist, &enc, safe_anc)?;
        enc.endEncoding();
        cb.commit();
        engine
            .ctx
            .wait_completed_if_checked(&cb, engine.expert_store.is_resident())
            .map_err(|e| anyhow!(e))?;

        let cand_ids = scratch
            .cand_ids
            .as_slice::<u32>(DSPINE2_NUM_PROPOSALS * DSPINE2_PASS1_TOPK)
            .to_vec();
        let mut cand_probs = vec![0.0f32; DSPINE2_NUM_PROPOSALS * DSPINE2_PASS1_TOPK];
        let mut tokens = [0u32; DSPINE2_NUM_PROPOSALS];
        let mut cur = safe_anc;

        for s in 0..DSPINE2_NUM_PROPOSALS {
            let safe_cur = if (cur as usize) < self.vocab_size { cur } else { 0 };
            let need_fb =
                self.tok_to_core_cpu[safe_cur as usize] < 0 && engine.embed.metal_buf().is_none();
            if need_fb {
                let dst = scratch.emb_fallback.as_mut_slice::<u16>(DSPINE2_HIDDEN);
                engine.embed.gather_1stream_bf16(&[safe_cur], dst)?;
            }
            scratch.cur_tok_buf.as_mut_slice::<u32>(1)[0] = safe_cur;
            scratch.miss_step_buf.as_mut_slice::<u32>(1)[0] = DSPINE2_NUM_PROPOSALS as u32;

            let scb = engine.ctx.new_command_buffer();
            let senc = MetalContext::new_serial_encoder(&scb);
            self.encode_tail_step(engine, scratch, &senc, s, need_fb, false)?;
            senc.endEncoding();
            scb.commit();
            engine
                .ctx
                .wait_completed_if_checked(&scb, engine.expert_store.is_resident())
                .map_err(|e| anyhow!(e))?;

            let scores = scratch.tail_scores.as_slice::<f32>(DSPINE2_PASS1_TOPK);
            let row_off = s * DSPINE2_PASS1_TOPK;
            let row_probs = &mut cand_probs[row_off..row_off + DSPINE2_PASS1_TOPK];
            let chosen_k = filter_and_sample_cand(scores, sampling, rng, row_probs);
            cur = cand_ids[row_off + chosen_k];
            tokens[s] = cur;
        }

        Ok(DSpine2SampledDraft {
            tokens,
            cand_ids,
            cand_probs,
        })
    }
}

/// Filter `[K]` scores with temperature/top-p into `out_probs` and draw one index.
fn filter_and_sample_cand(
    scores: &[f32],
    sampling: SamplingParams,
    rng: &mut Rng64,
    out_probs: &mut [f32],
) -> usize {
    let k = scores.len();
    let inv_t = 1.0f32 / sampling.temperature.max(1e-5);
    let mut mx = f32::NEG_INFINITY;
    for &s in scores {
        let v = s * inv_t;
        if v.is_finite() && v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f32;
    for (dst, &s) in out_probs.iter_mut().zip(scores.iter()) {
        let v = s * inv_t;
        let e = if v.is_finite() { (v - mx).exp() } else { 0.0 };
        *dst = e;
        sum += e;
    }
    let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for p in out_probs.iter_mut() {
        *p *= inv_sum;
    }

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_unstable_by(|&a, &b| {
        out_probs[b]
            .partial_cmp(&out_probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut csum = 0.0f32;
    let mut keep_sum = 0.0f32;
    for (rank, &idx) in order.iter().enumerate() {
        let p = out_probs[idx];
        let keep = rank == 0 || sampling.top_p >= 0.999_999 || csum < sampling.top_p;
        csum += p;
        if keep {
            keep_sum += p;
        } else {
            out_probs[idx] = 0.0;
        }
    }
    if keep_sum > 0.0 {
        let inv = 1.0 / keep_sum;
        for p in out_probs.iter_mut() {
            *p *= inv;
        }
    } else {
        out_probs[order[0]] = 1.0;
    }

    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &idx in &order {
        acc += out_probs[idx];
        if acc >= u {
            return idx;
        }
    }
    order[0]
}

/// Lossless Leviathan-Chen speculative verification for DSpine2's `[7, 1024]` candidate distribution!
#[allow(clippy::too_many_arguments)]
pub fn verify_dspine2_sampled(
    drafts: &[u32],
    cand_ids: &[u32],
    cand_probs: &[f32],
    target_logits: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    sampling: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    let k_draft = drafts.len();
    for i in 0..k_draft {
        let row = &target_logits[i * vocab_stride..i * vocab_stride + valid_vocab];
        let mut p_buf = crate::sampling::compute_probs_top_p(row, sampling);
        let d = drafts[i] as usize;
        let p_d = if d < valid_vocab { p_buf[d] } else { 0.0 };

        let c_off = i * DSPINE2_PASS1_TOPK;
        let c_row = &cand_ids[c_off..c_off + DSPINE2_PASS1_TOPK];
        let q_row = &cand_probs[c_off..c_off + DSPINE2_PASS1_TOPK];
        let mut q_d = 0.0f32;
        for (j, &cid) in c_row.iter().enumerate() {
            if cid == drafts[i] {
                q_d += q_row[j];
            }
        }

        let accept_prob = if q_d <= 0.0 {
            if p_d > 0.0 { 1.0 } else { 0.0 }
        } else {
            (p_d / q_d).min(1.0)
        };
        if rng.next_f32() < accept_prob {
            continue;
        }
        // Rejection: sample from residual norm(max(0, p - q))
        for (j, &cid) in c_row.iter().enumerate() {
            let idx = cid as usize;
            if idx < valid_vocab {
                p_buf[idx] = (p_buf[idx] - q_row[j]).max(0.0);
            }
        }
        let mut rsum = 0.0f32;
        for &v in &p_buf {
            rsum += v;
        }
        if rsum > 1e-12 {
            let target = rng.next_f32() * rsum;
            let mut acc = 0.0f32;
            for (idx, &v) in p_buf.iter().enumerate() {
                acc += v;
                if acc >= target {
                    return (i, idx as u32);
                }
            }
        }
        return (i, crate::sampling::sample_from_logits(row, sampling, rng));
    }
    let bonus_row = &target_logits[k_draft * vocab_stride..k_draft * vocab_stride + valid_vocab];
    let bonus = crate::sampling::sample_from_logits(bonus_row, sampling, rng);
    (k_draft, bonus)
}

fn fold_row_scale(w: &mut [f32], rows: usize, cols: usize, scale: &[f32]) -> Result<()> {
    if w.len() != rows * cols || scale.len() != rows {
        bail!(
            "fold_row_scale shape mismatch: w={} ({}x{}), scale={}",
            w.len(),
            rows,
            cols,
            scale.len()
        );
    }
    for r in 0..rows {
        let sc = scale[r];
        let row = &mut w[r * cols..(r + 1) * cols];
        for x in row {
            *x *= sc;
        }
    }
    Ok(())
}

/// Dequantize the 8,192 `core_ids` rows from target `shared_buf` `lm_head` (Q8 or Q6_0) into FP32.
#[allow(clippy::too_many_arguments)]
fn extract_lm_core_f32(
    shared_buf: &MtlBuffer,
    lm_head_bits: u8,
    q_or_ql_off: usize,
    qh_off: usize,
    s_off: usize,
    core_ids: &[u32],
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Vec<f32>> {
    let n_groups = hidden_size / 128;
    let raw = shared_buf.as_slice::<u8>(shared_buf.len());
    let mut out = vec![0.0f32; core_ids.len() * hidden_size];

    out.par_chunks_exact_mut(hidden_size)
        .zip(core_ids.par_iter())
        .for_each(|(dst_row, &tok)| {
            let vid = if (tok as usize) < vocab_size {
                tok as usize
            } else {
                0
            };
            let s_base = s_off + vid * n_groups * 2;
            if lm_head_bits == 6 {
                let ql_base = q_or_ql_off + vid * (hidden_size / 2);
                let qh_base = qh_off + vid * (hidden_size / 4);
                for g in 0..n_groups {
                    let sc = f16::from_le_bytes([raw[s_base + g * 2], raw[s_base + g * 2 + 1]])
                        .to_f32()
                        .max(1e-8);
                    for k in 0..128usize {
                        let col = g * 128 + k;
                        let ql_b = raw[ql_base + (col >> 1)];
                        let lo4 = if (col & 1) == 0 { ql_b & 0xF } else { ql_b >> 4 };
                        let qh_b = raw[qh_base + (col >> 2)];
                        let hi2 = (qh_b >> ((col & 3) * 2)) & 3;
                        let q6 = ((lo4 | (hi2 << 4)) as f32) - 32.0;
                        dst_row[col] = q6 * sc;
                    }
                }
            } else {
                let q_base = q_or_ql_off + vid * hidden_size;
                for g in 0..n_groups {
                    let sc = f16::from_le_bytes([raw[s_base + g * 2], raw[s_base + g * 2 + 1]])
                        .to_f32()
                        .max(1e-8);
                    for k in 0..128usize {
                        let col = g * 128 + k;
                        dst_row[col] = ((raw[q_base + col] as f32) - 127.0) * sc;
                    }
                }
            }
        });
    Ok(out)
}

// =============================================================================
// Unit & Live Metal GPU Parity Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;
    use objc2_foundation::NSString;
    use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode};

    fn det_rng(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn tq4_sign_cpu(g: u32) -> f32 {
        let mut h = g.wrapping_mul(0x9E37_79B9).wrapping_add(0x7F4A_7C15);
        h ^= h >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        if (h & 1) != 0 { 1.0 } else { -1.0 }
    }

    const TQ4_CENTROIDS: [f32; 16] = [
        -2.7325896, -2.0690172, -1.6180464, -1.2562312,
        -0.9423405, -0.6567591, -0.3880483, -0.1283950,
         0.1283950,  0.3880483,  0.6567591,  0.9423405,
         1.2562312,  1.6180464,  2.0690172,  2.7325896,
    ];

    fn tq4_quantize_scalar_cpu(w: f32) -> u8 {
        let a = w.abs();
        let mag = (a >= 0.2582217) as u8
            + (a >= 0.5224037) as u8
            + (a >= 0.7995498) as u8
            + (a >= 1.0992858) as u8
            + (a >= 1.4371388) as u8
            + (a >= 1.8435318) as u8
            + (a >= 2.4008034) as u8;
        if w >= 0.0 { 8 + mag } else { 7 - mag }
    }

    fn fwht_64_scaled_cpu(buf: &mut [f32; 64]) {
        let mut stride = 1usize;
        while stride < 64 {
            let mut i = 0usize;
            while i < 64 {
                for j in 0..stride {
                    let u = buf[i + j];
                    let v = buf[i + j + stride];
                    buf[i + j] = u + v;
                    buf[i + j + stride] = u - v;
                }
                i += stride * 2;
            }
            stride <<= 1;
        }
        for x in buf.iter_mut() {
            *x *= 0.125;
        }
    }

    fn pack_tq4_vec(v: &[f32; 256], codes_out: &mut [u8; 128], scales_out: &mut [u16; 4]) -> [f32; 256] {
        let mut deq = [0.0f32; 256];
        for b in 0..4usize {
            let mut ss = 0.0f32;
            for j in 0..64 {
                let x = v[b * 64 + j];
                ss += x * x;
            }
            let s_h = f16::from_f32((ss / 64.0).sqrt() + 1e-8);
            scales_out[b] = s_h.to_bits();
            let s_eff = s_h.to_f32().max(1e-6);
            let inv_s = 1.0 / s_eff;

            let mut seg = [0.0f32; 64];
            for j in 0..64 {
                let g = (b * 64 + j) as u32;
                seg[j] = v[b * 64 + j] * inv_s * tq4_sign_cpu(g);
            }
            fwht_64_scaled_cpu(&mut seg);

            let mut qseg = [0.0f32; 64];
            for lane in 0..32usize {
                let c0 = tq4_quantize_scalar_cpu(seg[lane * 2]);
                let c1 = tq4_quantize_scalar_cpu(seg[lane * 2 + 1]);
                codes_out[b * 32 + lane] = c0 | (c1 << 4);
                qseg[lane * 2] = TQ4_CENTROIDS[c0 as usize] * s_eff;
                qseg[lane * 2 + 1] = TQ4_CENTROIDS[c1 as usize] * s_eff;
            }
            fwht_64_scaled_cpu(&mut qseg);
            for j in 0..64 {
                let g = (b * 64 + j) as u32;
                deq[b * 64 + j] = qseg[j] * tq4_sign_cpu(g);
            }
        }
        deq
    }

    fn sigmoid_cpu(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn silu_cpu(x: f32) -> f32 {
        x * sigmoid_cpu(x)
    }

    fn logaddexp_cpu(a: f32, b: f32) -> f32 {
        let hi = a.max(b);
        let lo = a.min(b);
        hi + (lo - hi).exp().ln_1p()
    }

    #[test]
    fn dspine2_shader_compiles_cleanly_metal31_and_metal40() {
        let Ok(ctx) = MetalContext::new() else {
            return;
        };
        let versions = if ctx.metal4_supported {
            vec![
                ("3.1", MTLLanguageVersion::Version3_1),
                ("4.0", MTLLanguageVersion::Version4_0),
            ]
        } else {
            vec![("3.1", MTLLanguageVersion::Version3_1)]
        };

        for (label, ver) in versions {
            let opts = MTLCompileOptions::new();
            opts.setMathMode(MTLMathMode::Fast);
            opts.setLanguageVersion(ver);
            let ns_src = NSString::from_str(DSPINE2_SHADER_SOURCE);
            let res = ctx
                .device
                .newLibraryWithSource_options_error(&ns_src, Some(&opts));
            match res {
                Ok(_lib) => {}
                Err(err) => panic!(
                    "dspine2.metal failed to compile on Metal {label}: {}",
                    err.localizedDescription()
                ),
            }
            // Also verify via xcrun metal CLI if available? No — verify zero warnings directly
            // via MetalContext::compile_library as well!
            let mut test_ctx = MetalContext::new().unwrap();
            test_ctx.lang_version = ver;
            test_ctx
                .compile_library(&[("dspine2", DSPINE2_SHADER_SOURCE)], None)
                .unwrap_or_else(|e| panic!("MetalContext compile failed on Metal {label}: {e}"));
            // Verify every expected kernel entry point exists
            for kname in [
                "ds2_silu_bf16",
                "ds2_swiglu_bf16",
                "ds2_entry_aux_and_taps",
                "ds2_entry_embed_and_cats",
                "ds2_entry_assemble_h",
                "ds2_add_broadcast_and_rmsnorm",
                "ds2_qsa_qk_prep",
                "ds2_filter_sparse_blocks",
                "ds2_qsa_tq4_attn_p1",
                "ds2_qsa_tq4_attn_p2",
                "ds2_gdn_cat_bnd_cur",
                "ds2_gdn_conv_and_gates",
                "ds2_gdn_readonly",
                "ds2_gdn_inblock_wy7",
                "ds2_qsp_top16_softmax",
                "ds2_qsp_emb_mix",
                "ds2_qsp_alibi_attn",
                "ds2_qsp_write_residual",
                "ds2_tail_topk1024",
                "ds2_tail_prep_cat",
                "ds2_gather_dot_q8",
                "ds2_gather_dot_q6",
                "ds2_argmax_1024",
            ] {
                assert!(
                    test_ctx.pipeline(kname).is_ok(),
                    "Missing kernel {kname} on Metal {label}"
                );
            }
        }
    }

    #[test]
    fn dspine2_qsa_tq4_attn_matches_cpu_fp32() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("dspine2", DSPINE2_SHADER_SOURCE)], None)
            .expect("compile dspine2.metal");

        let pso_p1 = ctx.pipeline("ds2_qsa_tq4_attn_p1").unwrap();
        let pso_p2 = ctx.pipeline("ds2_qsa_tq4_attn_p2").unwrap();

        const B: usize = 7;
        const HQ: usize = 16;
        const HKV: usize = 2;
        const D: usize = 256;
        const PREFIX: usize = 30;
        const K_CAP: usize = 64;

        let mut rng = 0xDEAD_BEEF_1234_5678u64;
        let mut q_u16 = vec![0u16; HQ * B * D];
        let mut kb_u16 = vec![0u16; HKV * B * D];
        let mut vb_u16 = vec![0u16; HKV * B * D];
        let mut gate_u16 = vec![0u16; B * HQ * D];
        let mut sink = vec![0.0f32; HQ];

        for x in &mut q_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        for x in &mut kb_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        for x in &mut vb_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        for x in &mut gate_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 1.5).to_bits();
        }
        for h in 0..HQ {
            sink[h] = -3.0 + (h as f32) * 0.25;
        }

        let mut k_codes = vec![0u8; HKV * K_CAP * 128];
        let mut v_codes = vec![0u8; HKV * K_CAP * 128];
        let mut k_scales = vec![0u16; HKV * K_CAP * 4];
        let mut v_scales = vec![0u16; HKV * K_CAP * 4];
        let mut k_deq = vec![[0.0f32; D]; HKV * PREFIX];
        let mut v_deq = vec![[0.0f32; D]; HKV * PREFIX];

        for kv_h in 0..HKV {
            for pos in 0..PREFIX {
                let mut kv = [0.0f32; D];
                let mut vv = [0.0f32; D];
                for d in 0..D {
                    kv[d] = det_rng(&mut rng) * 0.5;
                    vv[d] = det_rng(&mut rng) * 0.5;
                }
                let slot = kv_h * K_CAP + pos;
                let mut kc = [0u8; 128];
                let mut ks = [0u16; 4];
                let mut vc = [0u8; 128];
                let mut vs = [0u16; 4];
                k_deq[kv_h * PREFIX + pos] = pack_tq4_vec(&kv, &mut kc, &mut ks);
                v_deq[kv_h * PREFIX + pos] = pack_tq4_vec(&vv, &mut vc, &mut vs);
                k_codes[slot * 128..(slot + 1) * 128].copy_from_slice(&kc);
                k_scales[slot * 4..(slot + 1) * 4].copy_from_slice(&ks);
                v_codes[slot * 128..(slot + 1) * 128].copy_from_slice(&vc);
                v_scales[slot * 4..(slot + 1) * 4].copy_from_slice(&vs);
            }
        }

        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_u16).unwrap();
        let kb_buf = MtlBuffer::from_slice(&ctx.device, &kb_u16).unwrap();
        let vb_buf = MtlBuffer::from_slice(&ctx.device, &vb_u16).unwrap();
        let gate_buf = MtlBuffer::from_slice(&ctx.device, &gate_u16).unwrap();
        let sink_buf = MtlBuffer::from_slice(&ctx.device, &sink).unwrap();
        let kc_buf = MtlBuffer::from_slice(&ctx.device, &k_codes).unwrap();
        let ks_buf = MtlBuffer::from_slice(&ctx.device, &k_scales).unwrap();
        let vc_buf = MtlBuffer::from_slice(&ctx.device, &v_codes).unwrap();
        let vs_buf = MtlBuffer::from_slice(&ctx.device, &v_scales).unwrap();
        let sel_buf = MtlBuffer::from_slice(&ctx.device, &[0i32; 8]).unwrap();
        let nsp_buf = MtlBuffer::from_slice(&ctx.device, &[0u32]).unwrap();

        for splits in [1u32, 4u32] {
            let part_o = MtlBuffer::alloc(&ctx.device, HQ * B * (splits as usize) * D * 4).unwrap();
            let part_m = MtlBuffer::alloc(&ctx.device, HQ * B * (splits as usize) * 4).unwrap();
            let part_l = MtlBuffer::alloc(&ctx.device, HQ * B * (splits as usize) * 4).unwrap();
            let out_buf = MtlBuffer::alloc(&ctx.device, B * HQ * D * 2).unwrap();

            let params = Ds2QsaAttnParams {
                b: B as u32,
                k_cap: K_CAP as u32,
                prefix_len: PREFIX as i32,
                tail_start: 0,
                splits,
                has_sparse: 0,
                has_pre: 1,
                scale: DSPINE2_QSA_SCALE,
            };

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            MetalContext::dispatch_3d(
                &enc,
                pso_p1,
                &[
                    (q_buf.raw(), 0),
                    (kc_buf.raw(), 0),
                    (ks_buf.raw(), 0),
                    (vc_buf.raw(), 0),
                    (vs_buf.raw(), 0),
                    (sel_buf.raw(), 0),
                    (nsp_buf.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                ],
                &[(10, bytemuck::bytes_of(&params))],
                (1, 2, B * (splits as usize)),
                (32, 8, 1),
            );
            MetalContext::dispatch_3d(
                &enc,
                pso_p2,
                &[
                    (q_buf.raw(), 0),
                    (kb_buf.raw(), 0),
                    (vb_buf.raw(), 0),
                    (part_o.raw(), 0),
                    (part_m.raw(), 0),
                    (part_l.raw(), 0),
                    (sink_buf.raw(), 0),
                    (gate_buf.raw(), 0),
                    (out_buf.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&params))],
                (1, HQ, B),
                (32, 4, 1),
            );
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();

            let gpu_out = out_buf.as_slice::<u16>(B * HQ * D);
            let mut max_err = 0.0f32;
            for q_h in 0..HQ {
                let kv_h = q_h / 8;
                for qi in 0..B {
                    let qv: Vec<f32> = (0..D)
                        .map(|d| bf16::from_bits(q_u16[(q_h * B + qi) * D + d]).to_f32())
                        .collect();

                    // Prefix CPU FP32 over dequantized TQ4 KV
                    let mut pre_s = vec![0.0f32; PREFIX];
                    let mut pre_m = f32::NEG_INFINITY;
                    for p in 0..PREFIX {
                        let dot: f32 = (0..D).map(|d| qv[d] * k_deq[kv_h * PREFIX + p][d]).sum();
                        pre_s[p] = dot * DSPINE2_QSA_SCALE;
                        pre_m = pre_m.max(pre_s[p]);
                    }
                    let mut pre_l = 0.0f32;
                    let mut o_pre = [0.0f32; D];
                    for p in 0..PREFIX {
                        let w = (pre_s[p] - pre_m).exp();
                        pre_l += w;
                        for d in 0..D {
                            o_pre[d] += w * v_deq[kv_h * PREFIX + p][d];
                        }
                    }
                    for d in 0..D {
                        o_pre[d] /= pre_l;
                    }
                    let lse_pre = pre_m + pre_l.ln();

                    // Causal block CPU FP32
                    let mut blk_s = vec![0.0f32; qi + 1];
                    let mut blk_m = f32::NEG_INFINITY;
                    for j in 0..=qi {
                        let dot: f32 = (0..D)
                            .map(|d| qv[d] * bf16::from_bits(kb_u16[(kv_h * B + j) * D + d]).to_f32())
                            .sum();
                        blk_s[j] = dot * DSPINE2_QSA_SCALE;
                        blk_m = blk_m.max(blk_s[j]);
                    }
                    let mut blk_l = 0.0f32;
                    let mut o_blk = [0.0f32; D];
                    for j in 0..=qi {
                        let w = (blk_s[j] - blk_m).exp();
                        blk_l += w;
                        for d in 0..D {
                            o_blk[d] += w * bf16::from_bits(vb_u16[(kv_h * B + j) * D + d]).to_f32();
                        }
                    }
                    for d in 0..D {
                        o_blk[d] /= blk_l;
                    }
                    let lse_blk = blk_m + blk_l.ln();

                    let lse_kv = logaddexp_cpu(lse_pre, lse_blk);
                    let lse_all = logaddexp_cpu(lse_kv, sink[q_h]);
                    let w_blk = (lse_blk - lse_all).exp();
                    let w_pre = (lse_pre - lse_all).exp();

                    for d in 0..D {
                        let out_idx = (qi * HQ + q_h) * D + d;
                        let g = bf16::from_bits(gate_u16[out_idx]).to_f32();
                        let expected = (w_blk * o_blk[d] + w_pre * o_pre[d]) * sigmoid_cpu(g);
                        let got = bf16::from_bits(gpu_out[out_idx]).to_f32();
                        max_err = max_err.max((got - expected).abs());
                    }
                }
            }
            assert!(
                max_err < 3e-3,
                "ds2_qsa_tq4_attn (splits={splits}) max BF16 err {max_err} >= 3e-3"
            );
        }
    }

    #[test]
    fn dspine2_gdn_readonly_and_wy7_match_cpu_and_preserve_s() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("dspine2", DSPINE2_SHADER_SOURCE)], None)
            .expect("compile dspine2.metal");

        let pso_conv = ctx.pipeline("ds2_gdn_conv_and_gates").unwrap();
        let pso_ro = ctx.pipeline("ds2_gdn_readonly").unwrap();
        let pso_wy = ctx.pipeline("ds2_gdn_inblock_wy7").unwrap();

        const B: usize = 7;
        const HK: usize = 16;
        const HV: usize = 32;
        const D: usize = 128;

        let mut rng = 0xCAFE_BABE_9876_5432u64;
        let mut qkv10_u16 = vec![0u16; (3 + B) * 8192];
        for x in &mut qkv10_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.4).to_bits();
        }
        let mut conv_w = vec![0.0f32; 8192 * 4];
        for x in &mut conv_w {
            *x = det_rng(&mut rng) * 0.3;
        }
        let mut ab_u16 = vec![0u16; B * 64];
        for x in &mut ab_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        let mut a_log = vec![0.0f32; HV];
        let mut dt_bias = vec![0.0f32; HV];
        for h in 0..HV {
            a_log[h] = -1.5 + det_rng(&mut rng) * 0.5;
            dt_bias[h] = -1.0 + det_rng(&mut rng) * 0.5;
        }
        let mut s_init = vec![0.0f32; HV * D * D];
        for x in &mut s_init {
            *x = det_rng(&mut rng) * 0.15;
        }
        let s_orig_bytes: Vec<u32> = s_init.iter().map(|v| v.to_bits()).collect();
        let mut z_u16 = vec![0u16; B * 4096];
        for x in &mut z_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 1.2).to_bits();
        }
        let mut norm_w = vec![0.0f32; D];
        for x in &mut norm_w {
            *x = 1.0 + det_rng(&mut rng) * 0.2;
        }

        let qkv_buf = MtlBuffer::from_slice(&ctx.device, &qkv10_u16).unwrap();
        let cw_buf = MtlBuffer::from_slice(&ctx.device, &conv_w).unwrap();
        let ab_buf = MtlBuffer::from_slice(&ctx.device, &ab_u16).unwrap();
        let alog_buf = MtlBuffer::from_slice(&ctx.device, &a_log).unwrap();
        let dtb_buf = MtlBuffer::from_slice(&ctx.device, &dt_bias).unwrap();
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_init).unwrap();
        let z_buf = MtlBuffer::from_slice(&ctx.device, &z_u16).unwrap();
        let nw_buf = MtlBuffer::from_slice(&ctx.device, &norm_w).unwrap();

        let q_f32 = MtlBuffer::alloc(&ctx.device, B * HK * D * 4).unwrap();
        let k_f32 = MtlBuffer::alloc(&ctx.device, B * HK * D * 4).unwrap();
        let v_f32 = MtlBuffer::alloc(&ctx.device, B * HV * D * 4).unwrap();
        let g_f32 = MtlBuffer::alloc(&ctx.device, B * HV * 4).unwrap();
        let b_f32 = MtlBuffer::alloc(&ctx.device, B * HV * 4).unwrap();
        let og_ro = MtlBuffer::alloc(&ctx.device, B * 4096 * 2).unwrap();
        let og_wy = MtlBuffer::alloc(&ctx.device, B * 4096 * 2).unwrap();

        // Test with partial boundary valid mask = 0b110 (rows 1 & 2 valid, row 0 masked out)
        let bnd_mask: u32 = 0b110;
        let conv_p = Ds2GdnConvParams {
            b: B as u32,
            bnd_valid_mask: bnd_mask,
            mode_wy: 1,
            pad: 0,
        };
        let rd_p = Ds2GdnReadParams {
            b: B as u32,
            s_valid: 1,
            eps: DSPINE2_RMS_EPS,
            scale: DSPINE2_GDN_SCALE,
        };

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_conv,
            &[
                (qkv_buf.raw(), 0),
                (cw_buf.raw(), 0),
                (ab_buf.raw(), 0),
                (alog_buf.raw(), 0),
                (dtb_buf.raw(), 0),
                (q_f32.raw(), 0),
                (k_f32.raw(), 0),
                (v_f32.raw(), 0),
                (g_f32.raw(), 0),
                (b_f32.raw(), 0),
            ],
            &[(10, bytemuck::bytes_of(&conv_p))],
            (64, B, 1),
            (32, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_ro,
            &[
                (q_f32.raw(), 0),
                (s_buf.raw(), 0),
                (z_buf.raw(), 0),
                (nw_buf.raw(), 0),
                (og_ro.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&rd_p))],
            (32, 1, 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_wy,
            &[
                (q_f32.raw(), 0),
                (k_f32.raw(), 0),
                (v_f32.raw(), 0),
                (g_f32.raw(), 0),
                (b_f32.raw(), 0),
                (s_buf.raw(), 0),
                (z_buf.raw(), 0),
                (nw_buf.raw(), 0),
                (og_wy.raw(), 0),
            ],
            &[(9, bytemuck::bytes_of(&rd_p))],
            (32, 1, 1),
            (128, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        // 1. Assert S has 0-byte mutation!
        let s_after_bits: Vec<u32> = s_buf
            .as_slice::<f32>(HV * D * D)
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(s_after_bits, s_orig_bytes, "GDN reader MUST NOT mutate S!");

        // 2. Compute exact CPU sequential GDN reference and verify both readonly AND WY7!
        let mut q_cpu = vec![0.0f32; B * HK * D];
        let mut k_cpu = vec![0.0f32; B * HK * D];
        let mut v_cpu = vec![0.0f32; B * HV * D];
        for b in 0..B {
            for c in 0..8192usize {
                let mut acc = 0.0f32;
                for tap in 0..4usize {
                    let row = b + tap;
                    if row < 3 && ((bnd_mask >> row) & 1) == 0 {
                        continue;
                    }
                    acc += conv_w[c * 4 + tap] * bf16::from_bits(qkv10_u16[row * 8192 + c]).to_f32();
                }
                let sv = silu_cpu(acc);
                if c < 2048 {
                    q_cpu[b * 2048 + c] = sv;
                } else if c < 4096 {
                    k_cpu[b * 2048 + (c - 2048)] = sv;
                } else {
                    v_cpu[b * 4096 + (c - 4096)] = sv;
                }
            }
            for hk in 0..HK {
                let qs = &mut q_cpu[(b * HK + hk) * D..(b * HK + hk + 1) * D];
                let qn = (qs.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                for x in qs {
                    *x /= qn;
                }
                let ks = &mut k_cpu[(b * HK + hk) * D..(b * HK + hk + 1) * D];
                let kn = (ks.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                for x in ks {
                    *x /= kn;
                }
            }
        }

        let gpu_ro = og_ro.as_slice::<u16>(B * 4096);
        let gpu_wy = og_wy.as_slice::<u16>(B * 4096);
        let mut max_err_ro = 0.0f32;
        let mut max_err_wy = 0.0f32;

        for hv in 0..HV {
            let hk = hv / 2;
            let mut s_cur = s_init[hv * D * D..(hv + 1) * D * D].to_vec();
            for b in 0..B {
                let qv = &q_cpu[(b * HK + hk) * D..(b * HK + hk + 1) * D];
                let kv = &k_cpu[(b * HK + hk) * D..(b * HK + hk + 1) * D];
                let vv = &v_cpu[(b * HV + hv) * D..(b * HV + hv + 1) * D];

                // Readonly reference
                let mut o_ro = [0.0f32; D];
                for dv in 0..D {
                    let mut dsum = 0.0f32;
                    for dk in 0..D {
                        dsum += qv[dk] * s_init[(hv * D + dv) * D + dk];
                    }
                    o_ro[dv] = dsum * DSPINE2_GDN_SCALE;
                }
                let inv_ro = 1.0 / (o_ro.iter().map(|x| x * x).sum::<f32>() / (D as f32) + 1e-6).sqrt();
                for dv in 0..D {
                    let idx = (b * HV + hv) * D + dv;
                    let z = bf16::from_bits(z_u16[idx]).to_f32();
                    let exp = o_ro[dv] * inv_ro * norm_w[dv] * sigmoid_cpu(z);
                    let got = bf16::from_bits(gpu_ro[idx]).to_f32();
                    max_err_ro = max_err_ro.max((got - exp).abs());
                }

                // Exact sequential GDN recurrence (equivalent to 7x7 Neumann WY!)
                let a_val = bf16::from_bits(ab_u16[b * 64 + hv]).to_f32();
                let b_val = bf16::from_bits(ab_u16[b * 64 + 32 + hv]).to_f32();
                let x_sp = a_val + dt_bias[hv];
                let sp = if x_sp > 20.0 { x_sp } else { x_sp.exp().ln_1p() };
                let g_dec = (-a_log[hv].exp() * sp).exp();
                let beta = sigmoid_cpu(b_val);

                let mut o_wy = [0.0f32; D];
                for dv in 0..D {
                    let row = &mut s_cur[dv * D..(dv + 1) * D];
                    let mut mem = 0.0f32;
                    for dk in 0..D {
                        row[dk] *= g_dec;
                        mem += row[dk] * kv[dk];
                    }
                    let delta = (vv[dv] - mem) * beta;
                    let mut out_d = 0.0f32;
                    for dk in 0..D {
                        row[dk] += delta * kv[dk];
                        out_d += row[dk] * qv[dk];
                    }
                    o_wy[dv] = out_d * DSPINE2_GDN_SCALE;
                }
                let inv_wy = 1.0 / (o_wy.iter().map(|x| x * x).sum::<f32>() / (D as f32) + 1e-6).sqrt();
                for dv in 0..D {
                    let idx = (b * HV + hv) * D + dv;
                    let z = bf16::from_bits(z_u16[idx]).to_f32();
                    let exp = o_wy[dv] * inv_wy * norm_w[dv] * sigmoid_cpu(z);
                    let got = bf16::from_bits(gpu_wy[idx]).to_f32();
                    max_err_wy = max_err_wy.max((got - exp).abs());
                }
            }
        }
        assert!(max_err_ro < 2e-2, "ds2_gdn_readonly max err {max_err_ro}");
        assert!(max_err_wy < 2e-2, "ds2_gdn_inblock_wy7 max err {max_err_wy}");
    }

    #[test]
    fn dspine2_qsp_bridge_matches_cpu_fp32() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("dspine2", DSPINE2_SHADER_SOURCE)], None)
            .expect("compile dspine2.metal");

        let pso_t16 = ctx.pipeline("ds2_qsp_top16_softmax").unwrap();
        let pso_mix = ctx.pipeline("ds2_qsp_emb_mix").unwrap();
        let pso_alibi = ctx.pipeline("ds2_qsp_alibi_attn").unwrap();
        let pso_wr = ctx.pipeline("ds2_qsp_write_residual").unwrap();

        let mut rng = 0x1122_3344_5566_7788u64;
        const S: usize = 6;
        const B: usize = 7;
        const K: usize = 256; // smaller K for fast test
        const H: usize = 2048;

        let mut logits_u16 = vec![0u16; S * K];
        for x in &mut logits_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 4.0).to_bits();
        }
        let mut emb_u16 = vec![0u16; K * H];
        for x in &mut emb_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        let mut raw_e_u16 = vec![0u16; H];
        for x in &mut raw_e_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        let mut q_u16 = vec![0u16; B * 512];
        let mut kv_u16 = vec![0u16; B * 1024];
        for x in &mut q_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        for x in &mut kv_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        let mut h_u16 = vec![0u16; B * H];
        let mut delta_u16 = vec![0u16; B * H];
        for x in &mut h_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.8).to_bits();
        }
        for x in &mut delta_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.8).to_bits();
        }

        let logits_buf = MtlBuffer::from_slice(&ctx.device, &logits_u16).unwrap();
        let emb_buf = MtlBuffer::from_slice(&ctx.device, &emb_u16).unwrap();
        let raw_e_buf = MtlBuffer::from_slice(&ctx.device, &raw_e_u16).unwrap();
        let t16_ids = MtlBuffer::alloc(&ctx.device, S * 16 * 4).unwrap();
        let t16_probs = MtlBuffer::alloc(&ctx.device, S * 16 * 4).unwrap();
        let e_in_buf = MtlBuffer::alloc(&ctx.device, B * H * 2).unwrap();
        let q_buf = MtlBuffer::from_slice(&ctx.device, &q_u16).unwrap();
        let kv_buf = MtlBuffer::from_slice(&ctx.device, &kv_u16).unwrap();
        let u_buf = MtlBuffer::alloc(&ctx.device, B * 512 * 2).unwrap();
        let h_buf = MtlBuffer::from_slice(&ctx.device, &h_u16).unwrap();
        let delta_buf = MtlBuffer::from_slice(&ctx.device, &delta_u16).unwrap();

        let beta = 3.5f32;
        let write_scale = 0.045f32;

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        let t16_p = Ds2QspTop16Params { s: S as u32, k: K as u32, beta, pad: 0 };
        MetalContext::dispatch_1d(
            &enc,
            pso_t16,
            &[(logits_buf.raw(), 0), (t16_ids.raw(), 0), (t16_probs.raw(), 0)],
            &[(3, bytemuck::bytes_of(&t16_p))],
            (S, 1, 1),
            (128, 1, 1),
        );
        let mix_p = Ds2QspMixParams { b: B as u32, h: H as u32, pad0: 0, pad1: 0 };
        MetalContext::dispatch_2d(
            &enc,
            pso_mix,
            &[
                (raw_e_buf.raw(), 0),
                (emb_buf.raw(), 0),
                (t16_ids.raw(), 0),
                (t16_probs.raw(), 0),
                (e_in_buf.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&mix_p))],
            (H.div_ceil(256), B, 1),
            (256, 1, 1),
        );
        let alibi_p = Ds2QspAlibiParams { b: B as u32, nh: 8, hd: 64, scale: 0.125 };
        MetalContext::dispatch_1d(
            &enc,
            pso_alibi,
            &[(q_buf.raw(), 0), (kv_buf.raw(), 0), (u_buf.raw(), 0)],
            &[(3, bytemuck::bytes_of(&alibi_p))],
            (8, 1, 1),
            (32, 1, 1),
        );
        let wr_p = Ds2QspWriteParams { b: B as u32, h: H as u32, write_scale, pad: 0 };
        MetalContext::dispatch_2d(
            &enc,
            pso_wr,
            &[(h_buf.raw(), 0), (delta_buf.raw(), 0)],
            &[(2, bytemuck::bytes_of(&wr_p))],
            (1, B, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        // Check e_in against CPU FP32 top-16 + softmax + mix
        let gpu_ein = e_in_buf.as_slice::<u16>(B * H);
        assert_eq!(&gpu_ein[0..H], &raw_e_u16[..], "row 0 of e_in must equal raw_e");
        let mut max_mix_err = 0.0f32;
        for s in 0..S {
            let mut pairs: Vec<(f32, usize)> = (0..K)
                .map(|c| (bf16::from_bits(logits_u16[s * K + c]).to_f32(), c))
                .collect();
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            pairs.truncate(16);
            let mx = pairs[0].0 * beta;
            let exps: Vec<f32> = pairs.iter().map(|&(v, _)| (v * beta - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|&e| bf16::from_f32(e / sum).to_f32()).collect();
            for c in 0..H {
                let mut acc = 0.0f32;
                for m in 0..16 {
                    acc += probs[m] * bf16::from_bits(emb_u16[pairs[m].1 * H + c]).to_f32();
                }
                let got = bf16::from_bits(gpu_ein[(s + 1) * H + c]).to_f32();
                max_mix_err = max_mix_err.max((got - acc).abs());
            }
        }
        assert!(max_mix_err < 5e-3, "ds2_qsp_emb_mix max err {max_mix_err}");

        // Check ALiBi causal spine attention
        let gpu_u = u_buf.as_slice::<u16>(B * 512);
        let mut max_u_err = 0.0f32;
        for h in 0..8usize {
            let slope = -0.25f32 * 2.0f32.powf((h as f32) / 7.0);
            for i in 0..B {
                let mut sc = vec![0.0f32; i + 1];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=i {
                    let dot: f32 = (0..64)
                        .map(|d| {
                            bf16::from_bits(q_u16[i * 512 + h * 64 + d]).to_f32()
                                * bf16::from_bits(kv_u16[j * 1024 + h * 64 + d]).to_f32()
                        })
                        .sum();
                    sc[j] = dot * 0.125 + slope * ((i - j) as f32);
                    mx = mx.max(sc[j]);
                }
                let exps: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..64 {
                    let mut acc = 0.0f32;
                    for j in 0..=i {
                        acc += (exps[j] / sum)
                            * bf16::from_bits(kv_u16[j * 1024 + 512 + h * 64 + d]).to_f32();
                    }
                    let got = bf16::from_bits(gpu_u[i * 512 + h * 64 + d]).to_f32();
                    max_u_err = max_u_err.max((got - acc).abs());
                }
            }
        }
        assert!(max_u_err < 3e-3, "ds2_qsp_alibi_attn max err {max_u_err}");

        // Check write_residual
        let gpu_h = h_buf.as_slice::<u16>(B * H);
        let mut max_h_err = 0.0f32;
        for b in 0..B {
            let ss: f32 = (0..H)
                .map(|c| {
                    let v = bf16::from_bits(h_u16[b * H + c]).to_f32();
                    v * v
                })
                .sum();
            let rms = (ss / (H as f32)).max(1e-30).sqrt();
            for c in 0..H {
                let exp = bf16::from_bits(h_u16[b * H + c]).to_f32()
                    + rms * write_scale * bf16::from_bits(delta_u16[b * H + c]).to_f32();
                let got = bf16::from_bits(gpu_h[b * H + c]).to_f32();
                max_h_err = max_h_err.max((got - exp).abs());
            }
        }
        assert!(max_h_err < 5e-3, "ds2_qsp_write_residual max err {max_h_err}");
    }

    #[test]
    fn dspine2_tail_topk1024_and_gather_dot_q8_q6_match_cpu() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_library(&[("dspine2", DSPINE2_SHADER_SOURCE)], None)
            .expect("compile dspine2.metal");

        let pso_tk = ctx.pipeline("ds2_tail_topk1024").unwrap();
        let pso_q8 = ctx.pipeline("ds2_gather_dot_q8").unwrap();
        let pso_q6 = ctx.pipeline("ds2_gather_dot_q6").unwrap();
        let pso_am = ctx.pipeline("ds2_argmax_1024").unwrap();

        let mut rng = 0xABCD_EF01_2345_6789u64;
        const B: usize = 7;
        const V: usize = 4096;
        const K_OUT: usize = 1024;
        const D: usize = 2048;

        // 1. Test ds2_tail_topk1024 with both negative & positive logits + tile mapping!
        let mut logits = vec![0.0f32; B * V];
        for x in &mut logits {
            *x = det_rng(&mut rng) * 20.0;
        }
        let tile_ids: Vec<u32> = (0..(V / 16) as u32).map(|t| t * 3 + 7).collect();

        let logits_buf = MtlBuffer::from_slice(&ctx.device, &logits).unwrap();
        let tiles_buf = MtlBuffer::from_slice(&ctx.device, &tile_ids).unwrap();
        let cand_buf = MtlBuffer::alloc(&ctx.device, B * K_OUT * 4).unwrap();

        let tk_p = Ds2Topk1024Params {
            b: B as u32,
            v_short: V as u32,
            row_stride: V as u32,
            k_out: K_OUT as u32,
            map_tiles: 1,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_2d(
            &enc,
            pso_tk,
            &[(logits_buf.raw(), 0), (tiles_buf.raw(), 0), (cand_buf.raw(), 0)],
            &[(3, bytemuck::bytes_of(&tk_p))],
            (1, B, 1),
            (256, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let gpu_cands = cand_buf.as_slice::<u32>(B * K_OUT);
        for b in 0..B {
            let mut pairs: Vec<(f32, u32)> = (0..V)
                .map(|c| (logits[b * V + c], tile_ids[c >> 4] * 16 + ((c as u32) & 15)))
                .collect();
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let cutoff = pairs[K_OUT - 1].0;
            let row = &gpu_cands[b * K_OUT..(b + 1) * K_OUT];
            let uniq: HashSet<u32> = row.iter().copied().collect();
            assert_eq!(uniq.len(), K_OUT, "topk1024 row {b} must have 1024 unique IDs");
            let expected_strict: HashSet<u32> = pairs
                .iter()
                .filter(|&&(v, _)| v > cutoff)
                .map(|&(_, id)| id)
                .collect();
            for id in expected_strict {
                assert!(uniq.contains(&id), "topk1024 row {b} missed strict top element {id}");
            }
        }

        // 2. Test ds2_gather_dot_q8 + ds2_gather_dot_q6 + ds2_argmax_1024!
        const VOCAB: usize = 2048;
        let mut w_f32 = vec![0.0f32; VOCAB * D];
        for x in &mut w_f32 {
            *x = det_rng(&mut rng) * 0.25;
        }
        let (q8_q, q8_s) = quantize_f32_to_q8_g128(&w_f32, VOCAB, D).unwrap();
        let (q6_ql, q6_qh, q6_s) = crate::pack::quantize_f32_to_q6_g128(&w_f32, VOCAB, D).unwrap();
        let mut x_u16 = vec![0u16; D];
        for x in &mut x_u16 {
            *x = bf16::from_f32(det_rng(&mut rng) * 0.5).to_bits();
        }
        let cands: Vec<u32> = (0..K_OUT as u32).map(|i| (i * 7 + 13) % (VOCAB as u32)).collect();

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_u16).unwrap();
        let c_buf = MtlBuffer::from_slice(&ctx.device, &cands).unwrap();
        let q8q_buf = MtlBuffer::from_slice(&ctx.device, &q8_q).unwrap();
        let q8s_buf = MtlBuffer::from_slice(&ctx.device, &q8_s).unwrap();
        let q6ql_buf = MtlBuffer::from_slice(&ctx.device, &q6_ql).unwrap();
        let q6qh_buf = MtlBuffer::from_slice(&ctx.device, &q6_qh).unwrap();
        let q6s_buf = MtlBuffer::from_slice(&ctx.device, &q6_s).unwrap();
        let sc8_buf = MtlBuffer::alloc(&ctx.device, K_OUT * 4).unwrap();
        let sc6_buf = MtlBuffer::alloc(&ctx.device, K_OUT * 4).unwrap();
        let draft_buf = MtlBuffer::alloc(&ctx.device, 7 * 4).unwrap();
        let cur_buf = MtlBuffer::alloc(&ctx.device, 4).unwrap();

        let dot_p = Ds2GatherDotParams {
            k: K_OUT as u32,
            n: D as u32,
            vocab_size: VOCAB as u32,
            pad: 0,
        };
        let am_p = Ds2ArgmaxParams {
            k: K_OUT as u32,
            step_s: 3,
            pad0: 0,
            pad1: 0,
        };

        let cb2 = ctx.new_command_buffer();
        let enc2 = MetalContext::new_serial_encoder(&cb2);
        MetalContext::dispatch_1d(
            &enc2,
            pso_q8,
            &[
                (x_buf.raw(), 0),
                (c_buf.raw(), 0),
                (q8q_buf.raw(), 0),
                (q8s_buf.raw(), 0),
                (sc8_buf.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&dot_p))],
            (K_OUT.div_ceil(4), 1, 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc2,
            pso_q6,
            &[
                (x_buf.raw(), 0),
                (c_buf.raw(), 0),
                (q6ql_buf.raw(), 0),
                (q6qh_buf.raw(), 0),
                (q6s_buf.raw(), 0),
                (sc6_buf.raw(), 0),
            ],
            &[(6, bytemuck::bytes_of(&dot_p))],
            (K_OUT.div_ceil(4), 1, 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc2,
            pso_am,
            &[
                (sc8_buf.raw(), 0),
                (c_buf.raw(), 0),
                (draft_buf.raw(), 0),
                (cur_buf.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&am_p))],
            (1, 1, 1),
            (128, 1, 1),
        );
        enc2.endEncoding();
        cb2.commit();
        cb2.waitUntilCompleted();

        let gpu_sc8 = sc8_buf.as_slice::<f32>(K_OUT);
        let gpu_sc6 = sc6_buf.as_slice::<f32>(K_OUT);
        let n_groups = D / 128;
        let mut max_err8 = 0.0f32;
        let mut max_err6 = 0.0f32;
        let mut best_v = f32::NEG_INFINITY;
        let mut best_tok = 0u32;

        for k in 0..K_OUT {
            let vid = cands[k] as usize;
            let mut dot8 = 0.0f32;
            let mut dot6 = 0.0f32;
            for g in 0..n_groups {
                let s8 = f16::from_le_bytes([
                    q8_s[(vid * n_groups + g) * 2],
                    q8_s[(vid * n_groups + g) * 2 + 1],
                ])
                .to_f32();
                let s6 = f16::from_le_bytes([
                    q6_s[(vid * n_groups + g) * 2],
                    q6_s[(vid * n_groups + g) * 2 + 1],
                ])
                .to_f32();
                for j in 0..128 {
                    let col = g * 128 + j;
                    let xv = bf16::from_bits(x_u16[col]).to_f32();
                    let w8 = ((q8_q[vid * D + col] as f32) - 127.0) * s8;
                    let ql = q6_ql[vid * (D / 2) + (col >> 1)];
                    let lo4 = if (col & 1) == 0 { ql & 0xF } else { ql >> 4 };
                    let qh = q6_qh[vid * (D / 4) + (col >> 2)];
                    let hi2 = (qh >> ((col & 3) * 2)) & 3;
                    let w6 = (((lo4 | (hi2 << 4)) as f32) - 32.0) * s6;
                    dot8 += xv * w8;
                    dot6 += xv * w6;
                }
            }
            max_err8 = max_err8.max((gpu_sc8[k] - dot8).abs());
            max_err6 = max_err6.max((gpu_sc6[k] - dot6).abs());
            if gpu_sc8[k] > best_v {
                best_v = gpu_sc8[k];
                best_tok = cands[k];
            }
        }
        assert!(max_err8 < 1e-4, "ds2_gather_dot_q8 max err {max_err8}");
        assert!(max_err6 < 1e-4, "ds2_gather_dot_q6 max err {max_err6}");
        assert_eq!(draft_buf.as_slice::<u32>(7)[3], best_tok);
        assert_eq!(cur_buf.as_slice::<u32>(1)[0], best_tok);
    }

    #[test]
    fn dspine2_real_checkpoint_loads_all_181_tensors() {
        let Ok(st_path) = resolve_dspine2_safetensors(None) else {
            // Gracefully skip in CI if cached checkpoint is absent
            return;
        };
        let Ok(ctx) = MetalContext::new() else {
            return;
        };

        // Build a synthetic tiny Q8 target shared_buf + embed table on disk? Even simpler:
        // verify safetensors header has all 181 tensors and run the full loader with a minimal
        // synthetic Q8 lm_head + embed file in target/scratch/ (deleted before test returns)!
        let scratch_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch");
        std::fs::create_dir_all(&scratch_dir).unwrap();
        let dummy_emb_path = scratch_dir.join("dspine2_test_dummy_embed.bin");

        // All core_ids in real checkpoint lie in 0..248320; allocate a synthetic MetalResident
        // shared buffer with Q8 lm_head + dummy SSD embed file big enough for 248320 rows?
        // Actually `vocab_size = 248_320` Q8 embed is 516 MB — instead, let's check max(core_ids)
        // or use MetalResident with a sparse/small vocab? Wait: `bridge.core_ids` contains real IDs
        // up to 248,069! Writing 516 MB is slow, so instead let's construct a 248,320-row Q8
        // sparse file via `set_len` (0 disk blocks allocated on APFS!) for `EmbedTable::open_ssd_from_parts`
        // AND test with a small mock `extract_lm_core_f32` or sparse mmap!
        // Even better: check file size of `shared_buf` — allocating a 516 MB Metal buffer on Apple
        // Silicon takes ~2 ms and immediately frees on drop, AND a sparse file on APFS takes 0 KB on disk!
        let vocab = 248_320usize;
        let h = DSPINE2_HIDDEN;
        let q_bytes = vocab * h;
        let s_bytes = vocab * (h / 128) * 2;
        {
            let f = File::create(&dummy_emb_path).unwrap();
            f.set_len((q_bytes + s_bytes) as u64).unwrap();
        }
        let embed = EmbedTable::open_ssd_from_parts(
            &dummy_emb_path,
            vocab,
            h,
            8,
            0,
            0,
            q_bytes as u64,
        )
        .expect("open sparse dummy embed");
        let dummy_shared = MtlBuffer::alloc(&ctx.device, q_bytes + s_bytes).unwrap();

        let drafter = DSpine2Drafter::load_from_parts(
            &ctx.device,
            &st_path,
            &dummy_shared,
            8,
            0,
            0,
            q_bytes,
            &embed,
            vocab,
            248_077,
            false, // Q4 g128
            false,
        );
        let _ = std::fs::remove_file(&dummy_emb_path);
        let drafter = drafter.expect("Real cached DSpine2 checkpoint must load cleanly");
        assert_eq!(drafter.tensor_count, DSPINE2_EXPECTED_TENSORS);
        assert_eq!(drafter.quant_bits, 4);
        // Verify Q4 footprint is compact (< 420 MB including emb_core 33.5 MB + lm_core 8.65 MB!)
        assert!(
            drafter.resident_bytes() < 420 * 1024 * 1024,
            "Expected Q4 DSpine2 < 420 MB, got {} MB",
            drafter.resident_bytes() / (1024 * 1024)
        );
        // Verify tok_to_core_cpu has exactly 8192 mapped entries
        let mapped = drafter.tok_to_core_cpu.iter().filter(|&&v| v >= 0).count();
        assert_eq!(mapped, DSPINE2_QSP_CORE_K);
    }
}
