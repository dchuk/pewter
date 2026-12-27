//! Native Rust + Metal 3.1 inference engine for **Meta Muse Glimmer 1.5-30B**
//! (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`) + **DFlash-2** (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`).
//!
//! Architecture highlights:
//! - **52-layer Dense Hybrid-Attention Target (`H=6656`, `I=19968`, `32Q / 2KV`, `D=128`, `V=202048`)**:
//!   - 39 local sliding-window layers (`window=2048`, NORM interleaved RoPE `theta=500000`, `il % 4 != 3`)
//!   - 13 global full-causal layers (`window=0`, NoPE, `il % 4 == 3`)
//!   - Weightless `embd_norm`, F32-weighted `attn_norm`/`ffn_norm`/`output_norm` (`eps=1e-5`),
//!     `post_attention_norm`/`post_ffw_norm` (`eps=1e-8`), fused QK-norm + RoPE + Q8_0 4-group KV cache,
//!     fused `sigmoid(gate) * attn_out`, fused `q4k_swiglu_pair_t1` (`B=1`) / concurrent gate+up (`B>=2`),
//!     and `output.weight` Q4_K LM head with `logit_scale=0.196116135` + `tanh` softcap `20.0`.
//! - **Zero-Copy & Low-RAM Weight Management**:
//!   - `token_embd.weight` (`756.5 MB` Q4_K) is **SSD-streamed** via `GgufSsdReader` + bounded 6.8 MiB
//!     2-way set-associative CPU hot-token cache (never mapped into Metal!).
//!   - Resident mode (`layer_cache_mib: None`): all 52 layers zero-copy mapped via `GgufFile::map_range_metal`.
//!   - Low-RAM double-buffered streaming (`layer_cache_mib: Some(mib)`): pins layers `0..num_pinned`
//!     zero-copy in Metal and streams `num_pinned..52` through two `StorageModeShared` ping-pong staging
//!     buffers via `QD=4` parallel `F_NOCACHE` `pread`, overlapping layer `L+1` NVMe read with GPU
//!     execution of layer `L`.
//! - **DFlash-2 Speculative Drafter (`block_size=16`, `1` anchor + `15` mask proposals)**:
//!   - 5-layer bidirectional sliding-window block-diffusion transformer (`H=6656`, `I=19968`, `32Q / 8KV`,
//!     `D=128`, dynamic grouped causal `k=2` conv `G=416, GS=16`, circular context KV ring `cap=2032`).
//!   - `selector_predecessor` & `selector_successor` (`206.9 MB` BF16) are **SSD-streamed** via
//!     `F_NOCACHE` `pread` + bounded 4 MiB 2-way CPU cache and walked on CPU in `< 0.1 ms`.
//!   - Shortlist Q4_K LM head (`q4k_lm_head_shortlist` + `glimmer_dflash_topk16_shortlist`),
//!     confidence truncation (`p_min`), hybrid CPU prompt-lookup (up to 15 tokens), O(1) rollback
//!     (`state.seq_pos = new_pos`), and mathematically lossless Leviathan-Chen rejection sampling
//!     when `temperature > 0.0`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder,
    MTLComputeCommandEncoder, MTLDevice,
};
use serde_json::{Value as JsonValue, json};
use tokio::sync::mpsc;

use crate::dflash::resolve_shortlist_base_tiles;
use crate::gguf::{
    DEFAULT_GLIMMER_BOS_ID, DEFAULT_GLIMMER_EOM_ID, DEFAULT_GLIMMER_EOS_ID,
    DEFAULT_GLIMMER_EOT_ID, DEFAULT_GLIMMER_MASK_ID, GgmlType, GgufFile, GgufSsdReader,
    GgufTensorInfo, GlimmerTokenizer, MappedMetalSlice,
};
use crate::metal::{MetalContext, MtlBuffer};
use crate::model::LogitsMode;
use crate::pack::{bf16_to_f32, f32_to_bf16_rne};
use crate::prompt_lookup::{MAX_PROMPT_LOOKUP_DRAFT, propose_prompt_lookup};
use crate::sampling::{
    Rng64, SamplingParams, compute_probs_top_p, sample_categorical, sample_from_logits,
};
use crate::server::{GenChunk, GenRequest, InferenceBackend};
use crate::sysmon::{self, SysMonitor};
use crate::telemetry::{EngineConfigInfo, TelemetryStore};

// =============================================================================
// Public Constants & Model Discovery
// =============================================================================

/// Default model identifier reported by `/v1/models` and telemetry.
pub const GLIMMER_MODEL_ID: &str = "meta-models/Muse-Glimmer-1.5-30B";

/// Default maximum context length for global KV layers.
pub const GLIMMER_DEFAULT_MAX_SEQ: usize = 4096;

/// Default prefill chunk size (matches local KV safety margin `k_cap = window + 512`).
pub const GLIMMER_DEFAULT_PREFILL_CHUNK: usize = 512;

/// Maximum single-chunk prefill token count.
pub const GLIMMER_MAX_PREFILL_CHUNK: usize = 512;

/// Number of DFlash-2 decoder layers for Muse Glimmer.
pub const GLIMMER_DFLASH_LAYERS: usize = 5;

/// DFlash-2 draft block size (`1` anchor + `15` mask proposals).
pub const GLIMMER_DFLASH_BLOCK_SIZE: usize = 16;

/// Maximum number of speculative proposals per DFlash-2 / Prompt-Lookup block.
pub const GLIMMER_DFLASH_NUM_PROPOSALS: usize = 15;

/// Top-K candidates extracted per proposal slot for the bilinear selector.
pub const GLIMMER_DFLASH_TOPK: usize = 16;

/// Default base shortlist tile count (`3072 * 16 = 49,152` vocab rows).
pub const GLIMMER_SHORTLIST_BASE_TILES: usize = 3072;

/// Maximum shortlist tile count (`4096 * 16 = 65,536` vocab rows).
pub const GLIMMER_SHORTLIST_MAX_TILES: usize = 4096;

/// Default target tap layers (`entering` layer `L` in HF `hidden_states[L]`).
pub const GLIMMER_DEFAULT_TAP_LAYERS: [usize; 5] = [2, 14, 26, 38, 50];

/// Mandatory Muse Glimmer special token IDs always present in DFlash-2's shortlist.
pub const GLIMMER_MANDATORY_SPECIAL_TOKENS: [u32; 8] = [
    DEFAULT_GLIMMER_BOS_ID, // 200_000 <|begin_of_text|>
    DEFAULT_GLIMMER_EOS_ID, // 200_001 <|end_of_text|>
    DEFAULT_GLIMMER_EOM_ID, // 200_007 <|eom|>
    DEFAULT_GLIMMER_EOT_ID, // 200_008 <|eot|>
    200_018,                // <|finetune_right_pad|>
    200_022,                // <|start|>
    200_023,                // <|message|>
    DEFAULT_GLIMMER_MASK_ID, // 201_818 mask token
];

const GLIMMER_MAX_VERIFY_T: usize = GLIMMER_DFLASH_BLOCK_SIZE; // 16
const GLIMMER_MAX_ATTN_SPLITS: usize = 8;
const GLIMMER_DFLASH_MAX_SPLITS: usize = 4;
const GLIMMER_DFLASH_DEFAULT_MAX_CHUNK: usize = 256;
const GLIMMER_DEFAULT_POST_NORM_EPS: f32 = 1e-8;
const GLIMMER_DEFAULT_RMS_EPS: f32 = 1e-5;
const GLIMMER_DEFAULT_ROPE_THETA: f64 = 500_000.0;
const GLIMMER_DEFAULT_SLIDING_WINDOW: usize = 2048;
const GLIMMER_DEFAULT_SOFTCAP: f32 = 20.0;
/// Greedy argmax-match inverse-temperature multiplier relative to `target.hp.logit_scale`.
/// Under greedy decoding, `P(argmax(target) == argmax(draft))` is sharper than temperature-1.0
/// softmax (`logit_scale / sigma_noise` with `sigma_noise ~= 0.36` -> `~2.8x logit_scale ~= 0.55`).
const GLIMMER_GREEDY_PROB_SHARPNESS: f32 = 2.8;

const EMBED_CACHE_SETS: usize = 256; // 2-way -> 512 rows (~6.8 MiB for H=6656 bf16)
const EMBED_CACHE_WAYS: usize = 2;
const SELECTOR_CACHE_SETS: usize = 2048; // 2-way -> 4,096 rows (~2.0 MiB/table for R=256 bf16)
const SELECTOR_CACHE_WAYS: usize = 2;
const SELECTOR_MAX_RANK: usize = 256;
const EMPTY_CACHE_TAG: u32 = u32::MAX;

const GLIMMER_SHADER_SOURCES: &[(&str, &str)] = &[
    ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
    ("glimmer", include_str!("../shaders/glimmer.metal")),
];

/// Returns `true` if `path` refers to a target GGUF model file (verifies `"GGUF"` magic
/// when readable, falling back to `.gguf` extension while excluding `dflash-*` drafters).
pub fn is_gguf_model(path: &Path) -> bool {
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.starts_with("dflash") {
        return false;
    }
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() {
            return &magic == b"GGUF";
        }
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn hf_hub_roots() -> Vec<PathBuf> {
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

fn default_glimmer_shader_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/pewter/glimmer"))
}

/// Auto-discover `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` inside `$GLIMMER_GGUF` or the local
/// HuggingFace hub cache (`models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/*/`).
pub fn default_glimmer_gguf_path() -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GLIMMER_GGUF") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    for root in hf_hub_roots() {
        let snapshots = root
            .join("models--unsloth--Muse-Glimmer-1.5-30B-GGUF")
            .join("snapshots");
        let Ok(rd) = fs::read_dir(&snapshots) else {
            continue;
        };
        let mut snap_dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        snap_dirs.sort();
        snap_dirs.reverse();
        for dir in snap_dirs {
            let preferred = dir.join("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
            if preferred.is_file() {
                return Some(preferred);
            }
            if let Ok(files) = fs::read_dir(&dir) {
                let mut ggufs: Vec<PathBuf> = files
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.is_file() && is_gguf_model(p))
                    .collect();
                ggufs.sort();
                if let Some(found) = ggufs.into_iter().next() {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Auto-discover the sibling DFlash-2 drafter GGUF (`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`)
/// via `$GLIMMER_DFLASH_GGUF` or in the same directory as `model_path`.
pub fn discover_glimmer_dflash_gguf(model_path: &Path) -> Option<PathBuf> {
    if let Ok(v) = std::env::var("GLIMMER_DFLASH_GGUF") {
        let p = PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let parent = model_path.parent()?;
    let preferred = parent.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
    if preferred.is_file() {
        return Some(preferred);
    }
    let Ok(rd) = fs::read_dir(parent) else {
        return None;
    };
    let mut cands: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with("dflash"))
        })
        .collect();
    cands.sort();
    cands.into_iter().next()
}

fn parse_env_bool(key: &str) -> Option<bool> {
    let raw = std::env::var(key).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

// =============================================================================
// Public Configuration
// =============================================================================

/// Runtime configuration for loading and running Muse Glimmer 1.5-30B (+ optional DFlash-2).
#[derive(Debug, Clone)]
pub struct GlimmerConfig {
    pub model_path: PathBuf,
    pub dflash_path: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
    pub max_seq: usize,
    pub enable_dflash: bool,
    /// Maximum speculative proposals per verify step (`1..=15`, default `15`).
    pub dflash_k: usize,
    /// Optional confidence truncation threshold (`None` = auto, `Some(0.0)` = disabled).
    pub dflash_p_min: Option<f32>,
    /// Optional layer-cache RAM cap in MiB (`None` = Resident zero-copy mmap of all 52 layers;
    /// `Some(mib)` = double-buffered NVMe streaming of unpinned layers).
    pub layer_cache_mib: Option<usize>,
    /// Prefill chunk size override (`1..=512`, default `512`).
    pub prefill_chunk: Option<usize>,
    /// Default Jinja2 `reasoning_effort` (`""` auto-selects `"low"` / `"medium"` from `thinking`).
    pub reasoning_effort: String,
    pub quiet: bool,
}

impl GlimmerConfig {
    /// Create a sensible default configuration targeting `model_path` with auto-discovered DFlash-2.
    pub fn for_model(model_path: PathBuf) -> Self {
        let dflash_path = discover_glimmer_dflash_gguf(&model_path);
        let enable_dflash = dflash_path.is_some();
        Self {
            model_path,
            dflash_path,
            tokenizer_json: None,
            max_seq: GLIMMER_DEFAULT_MAX_SEQ,
            enable_dflash,
            dflash_k: GLIMMER_DFLASH_NUM_PROPOSALS,
            dflash_p_min: None,
            layer_cache_mib: None,
            prefill_chunk: None,
            reasoning_effort: String::new(),
            quiet: false,
        }
    }
}

// =============================================================================
// Metal Parameter Structs (100% verbatim match to q4k_gemv.metal & glimmer.metal)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q4kGemvParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Q4kShortlistParams {
    b: u32,
    n: u32,
    m_active: u32,
    valid_vocab: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerRmsNormParams {
    t: u32,
    d: u32,
    has_weight: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerPostNormAddParams {
    t: u32,
    d: u32,
    eps: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerQkRopeKvParams {
    t: u32,
    pos0: u32,
    k_cap: u32,
    window: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    q_row_stride: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    rope_mode: u32, // 0 = NoPE, 1 = NORM, 2 = NeoX
    eps: f32,
    neg_log2_step: f32,
    tree_depths: [u32; 4], // 16 packed u8 depths (used when is_tree != 0)
    is_tree: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerGqaAttnParams {
    t: u32,
    pos0: u32,
    k_cap: u32,
    window: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    splits: u32,
    has_gate: u32,
    scale: f32,
    is_tree: u32,
    pad1: u32,
    pad2: u32,
    tree_depths: [u32; 4],
    tree_anc_mask: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerCompactKvTreeParams {
    pos0: u32,
    k_cap: u32,
    window: u32,
    num_kv_heads: u32,
    keep: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    win_nodes: [u32; 4],
}

/// Packed GPU tree geometry for speculative draft-tree verification (`T <= 16`).
#[derive(Debug, Clone, Copy)]
pub struct GlimmerTreeSpec {
    pub tree_depths: [u32; 4],
    pub tree_anc_mask: [u32; 8],
}

impl GlimmerTreeSpec {
    pub fn from_parents_and_depths(parents: &[i32], depths: &[u8]) -> Self {
        let m = parents.len().min(depths.len()).min(GLIMMER_MAX_VERIFY_T);
        let mut packed_depths = [0u32; 4];
        let mut anc_u16 = [0u16; GLIMMER_MAX_VERIFY_T];
        for i in 0..m {
            packed_depths[i >> 2] |= (depths[i] as u32) << ((i & 3) * 8);
            let par = parents[i];
            let base = if par >= 0 && (par as usize) < i {
                anc_u16[par as usize]
            } else {
                0u16
            };
            anc_u16[i] = base | (1u16 << i);
        }
        let mut packed_anc = [0u32; 8];
        for i in 0..m {
            packed_anc[i >> 1] |= (anc_u16[i] as u32) << ((i & 1) * 16);
        }
        Self {
            tree_depths: packed_depths,
            tree_anc_mask: packed_anc,
        }
    }
}

#[inline]
fn pack_u8_16(vals: &[u8]) -> [u32; 4] {
    let mut out = [0u32; 4];
    for (i, &v) in vals.iter().take(GLIMMER_MAX_VERIFY_T).enumerate() {
        out[i >> 2] |= (v as u32) << ((i & 3) * 8);
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerSwiGluParams {
    t: u32,
    inter: u32,
    gate_stride: u32,
    up_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerArgmaxParams {
    b: u32,
    vocab_stride: u32,
    valid_vocab: u32,
    parts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerDFlashConvParams {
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
struct GlimmerBf16MatmulParams {
    b: u32,
    m: u32,
    k: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerDFlashRopeParams {
    offset: i32,
    l: u32,
    capacity: u32,
    write_head: u32,
    mode: u32,
    rope_is_neox: u32,
    q_row_stride: u32,
    k_row_stride: u32,
    v_row_stride: u32,
    eps: f32,
    neg_log2_step: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerDFlashRingAttnParams {
    ctx_len: u32,
    cap: u32,
    ring_start: u32,
    blk_len: u32,
    is_causal: u32,
    splits: u32,
    scale: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlimmerDFlashTopk16Params {
    s: u32,
    v_short: u32,
    map_tiles: u32,
    output_multiplier: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

// =============================================================================
// Pure Helper Math (Layer Spans, Sliding Window, Ring Start, Speculative Verify)
// =============================================================================

/// Compute minimal contiguous `[min_offset, span_bytes]` covering all `(offset, n_bytes)` spans.
pub fn compute_layer_span(spans: &[(u64, u64)]) -> Result<(u64, usize)> {
    if spans.is_empty() {
        bail!("Cannot compute layer span over empty tensor list");
    }
    let mut min_off = u64::MAX;
    let mut max_end = 0u64;
    for &(off, len) in spans {
        let end = off
            .checked_add(len)
            .ok_or_else(|| anyhow!("Layer tensor byte span overflow at offset {off}"))?;
        min_off = min_off.min(off);
        max_end = max_end.max(end);
    }
    let span = usize::try_from(max_end - min_off)
        .map_err(|_| anyhow!("Layer span {} overflows usize", max_end - min_off))?;
    Ok((min_off, span))
}

/// Plan how many target layers to pin zero-copy in Metal RAM given `layer_cache_mib`,
/// always reserving `2 * max_layer_span` bytes for the double-buffered ping-pong staging buffers.
pub fn plan_pinned_layers(
    layer_cache_mib: Option<usize>,
    num_layers: usize,
    max_layer_span: usize,
) -> usize {
    let Some(mib) = layer_cache_mib else {
        return num_layers;
    };
    if max_layer_span == 0 {
        return num_layers;
    }
    let budget = mib.saturating_mul(1024 * 1024);
    let staging_reserve = max_layer_span.saturating_mul(2);
    let pinned_budget = budget.saturating_sub(staging_reserve);
    (pinned_budget / max_layer_span).min(num_layers)
}

/// Circular local KV cache slot index for absolute sequence position `pos`.
#[inline]
pub fn local_kv_slot(pos: usize, window: usize, k_cap: usize) -> usize {
    if window > 0 { pos % k_cap } else { pos }
}

/// Inclusive-exclusive key range `[j_start, j_end)` attended by query at `q_pos`.
#[inline]
pub fn sliding_window_bounds(q_pos: usize, window: usize) -> (usize, usize) {
    let j_start = if window > 0 && q_pos >= window {
        q_pos + 1 - window
    } else {
        0
    };
    (j_start, q_pos + 1)
}

/// Circular starting index inside the DFlash-2 context KV ring (`0` before first wrap,
/// `write_head` once full).
#[inline]
pub fn dflash_ring_start(ctx_len: usize, cap: usize, write_head: usize) -> usize {
    if ctx_len < cap { 0 } else { write_head % cap }
}

/// Pure CPU bilinear lattice walk returning both the chosen token IDs `[S]` AND the full
/// post-selector scores `[S * K]` (`cand_logits + bilinear_score`) for calibrated probability estimation.
pub fn lattice_walk_with_scores_from_rows<FP, FS>(
    s_slots: usize,
    k_cands: usize,
    rank: usize,
    anchor_id: u32,
    cand_ids: &[u32],
    cand_logits: &[f32],
    h_proj_bf16: &[u16],
    mut load_pred_bf16: FP,
    mut load_succ_bf16: FS,
) -> Result<(Vec<u32>, Vec<f32>)>
where
    FP: FnMut(u32, &mut [u16]) -> Result<()>,
    FS: FnMut(u32, &mut [u16]) -> Result<()>,
{
    if rank == 0 || rank > SELECTOR_MAX_RANK {
        bail!("Unsupported selector rank {rank}");
    }
    if cand_ids.len() < s_slots * k_cands || cand_logits.len() < s_slots * k_cands {
        bail!("Selector candidate slices too short for S={s_slots}, K={k_cands}");
    }
    if h_proj_bf16.len() < s_slots * rank {
        bail!("Selector h_proj slice too short for S={s_slots}, R={rank}");
    }

    let mut out = vec![0u32; s_slots];
    let mut scores = vec![0.0f32; s_slots * k_cands];
    let mut pred_id = anchor_id;
    let mut pred_bf16 = [0u16; SELECTOR_MAX_RANK];
    let mut succ_bf16 = [0u16; SELECTOR_MAX_RANK];
    let mut scaled = [0.0f32; SELECTOR_MAX_RANK];

    for s in 0..s_slots {
        load_pred_bf16(pred_id, &mut pred_bf16[..rank])?;
        let hp = &h_proj_bf16[s * rank..(s + 1) * rank];
        for r in 0..rank {
            let prod = bf16_to_f32(pred_bf16[r]) * bf16_to_f32(hp[r]);
            scaled[r] = bf16_to_f32(f32_to_bf16_rne(prod));
        }

        let slot_off = s * k_cands;
        let mut best_c = 0usize;
        let mut best_sc = f32::NEG_INFINITY;

        for c in 0..k_cands {
            let cid = cand_ids[slot_off + c];
            load_succ_bf16(cid, &mut succ_bf16[..rank])?;
            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut acc2 = 0.0f32;
            let mut acc3 = 0.0f32;
            let mut r = 0usize;
            while r + 4 <= rank {
                acc0 = scaled[r].mul_add(bf16_to_f32(succ_bf16[r]), acc0);
                acc1 = scaled[r + 1].mul_add(bf16_to_f32(succ_bf16[r + 1]), acc1);
                acc2 = scaled[r + 2].mul_add(bf16_to_f32(succ_bf16[r + 2]), acc2);
                acc3 = scaled[r + 3].mul_add(bf16_to_f32(succ_bf16[r + 3]), acc3);
                r += 4;
            }
            let mut bi = (acc0 + acc1) + (acc2 + acc3);
            while r < rank {
                bi = scaled[r].mul_add(bf16_to_f32(succ_bf16[r]), bi);
                r += 1;
            }
            let total = cand_logits[slot_off + c] + bi;
            scores[slot_off + c] = total;
            if c == 0 || total > best_sc {
                best_sc = total;
                best_c = c;
            }
        }

        let chosen = cand_ids[slot_off + best_c];
        out[s] = chosen;
        pred_id = chosen;
    }

    Ok((out, scores))
}

/// Pure CPU bilinear lattice walk over BF16-decoded `[R]` predecessor/successor rows
/// (`cand_ids`: `[S, K]`, `cand_logits`: `[S, K]`, `h_proj_bf16`: `[S, R]`).
///
/// Matches exact DFlash-2 BF16 RNE intermediate rounding (`bfloat(pred * h_proj)`) and
/// strict-`>` argmax tie-breaking (lowest candidate index wins ties).
pub fn lattice_walk_from_rows<FP, FS>(
    s_slots: usize,
    k_cands: usize,
    rank: usize,
    anchor_id: u32,
    cand_ids: &[u32],
    cand_logits: &[f32],
    h_proj_bf16: &[u16],
    load_pred_bf16: FP,
    load_succ_bf16: FS,
) -> Result<Vec<u32>>
where
    FP: FnMut(u32, &mut [u16]) -> Result<()>,
    FS: FnMut(u32, &mut [u16]) -> Result<()>,
{
    let (out, _) = lattice_walk_with_scores_from_rows(
        s_slots,
        k_cands,
        rank,
        anchor_id,
        cand_ids,
        cand_logits,
        h_proj_bf16,
        load_pred_bf16,
        load_succ_bf16,
    )?;
    Ok(out)
}

/// Extended hybrid CPU prompt-lookup proposing up to `k_draft` (`<= 15`) verbatim continuation
/// tokens from `fed_tokens` using `crate::prompt_lookup` plus non-overlapping tail extension.
pub fn propose_glimmer_prompt_lookup(
    fed_tokens: &[u32],
    anchor_tok: u32,
    k_draft: usize,
) -> Option<Vec<u32>> {
    let cap = k_draft.min(GLIMMER_DFLASH_NUM_PROPOSALS);
    if cap < 3 || fed_tokens.len() < 8 {
        return None;
    }

    let probe_k = cap.min(MAX_PROMPT_LOOKUP_DRAFT);
    let (base_drafts, base_len) = propose_prompt_lookup(fed_tokens, anchor_tok, probe_k)?;
    if base_len < 4.min(cap) {
        return None;
    }

    let mut drafts = Vec::with_capacity(cap);
    drafts.extend_from_slice(&base_drafts[..base_len]);

    if cap > MAX_PROMPT_LOOKUP_DRAFT && base_len == MAX_PROMPT_LOOKUP_DRAFT {
        let len = fed_tokens.len();
        let needle_prefix = &fed_tokens[len.saturating_sub(3)..];
        let search_limit = len.saturating_sub(4 + MAX_PROMPT_LOOKUP_DRAFT);
        for end in (3..=search_limit).rev() {
            if fed_tokens[end] == anchor_tok
                && fed_tokens[end - 3..end] == *needle_prefix
                && fed_tokens[end + 1..end + 1 + MAX_PROMPT_LOOKUP_DRAFT]
                    == base_drafts[..MAX_PROMPT_LOOKUP_DRAFT]
            {
                let suffix_start = len - 3;
                let cont_start = end + 1 + MAX_PROMPT_LOOKUP_DRAFT;
                let extra = suffix_start
                    .saturating_sub(cont_start)
                    .min(cap - MAX_PROMPT_LOOKUP_DRAFT);
                if extra > 0 {
                    drafts.extend_from_slice(&fed_tokens[cont_start..cont_start + extra]);
                }
                break;
            }
        }
    }

    Some(drafts)
}

/// Exact greedy prefix verification for up to 15 speculative drafts (`target_argmax.len() >= drafts.len() + 1`).
#[inline]
pub fn glimmer_verify_greedy(drafts: &[u32], target_argmax: &[u32]) -> (usize, u32) {
    let k = drafts.len();
    for (j, &d) in drafts.iter().enumerate() {
        let t = target_argmax[j];
        if t != d {
            return (j, t);
        }
    }
    (k, target_argmax[k])
}

/// Best-first DFlash-2 speculative draft tree (`m <= 16` nodes, node 0 = anchor token).
/// Nodes are topologically ordered (`parents[i] < i`) in decreasing cumulative probability order
/// so any prefix `0..m` is a valid, expected-acceptance-optimal speculative draft tree.
#[derive(Debug, Clone)]
pub struct GlimmerDraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u8>,
    pub cum_probs: Vec<f32>,
    pub step_probs: Vec<f32>,
}

impl GlimmerDraftTree {
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_linear(&self) -> bool {
        self.parents
            .iter()
            .enumerate()
            .all(|(i, &p)| p == (i as i32) - 1)
    }

    pub fn truncate(&mut self, m: usize) {
        self.tokens.truncate(m);
        self.parents.truncate(m);
        self.depths.truncate(m);
        self.cum_probs.truncate(m);
        self.step_probs.truncate(m);
    }

    pub fn spec(&self) -> GlimmerTreeSpec {
        GlimmerTreeSpec::from_parents_and_depths(&self.parents, &self.depths)
    }
}

/// Exact lossless greedy verification over an arbitrary topologically-ordered draft tree (`parents[i] < i`).
///
/// Returns `(emitted_tokens, win_path_nodes)` where `win_path_nodes` lists the accepted path
/// indices starting at root `0` (strictly ascending, `win_path[d] >= d`, length `keep = n_acc + 1`),
/// and `emitted_tokens` has length `keep` (`emitted[..n_acc]` = accepted drafts, `emitted[n_acc]` = bonus/correction).
pub fn glimmer_verify_tree_greedy(
    tree_tokens: &[u32],
    tree_parents: &[i32],
    target_argmax: &[u32],
) -> (Vec<u32>, Vec<u8>) {
    let m = tree_tokens
        .len()
        .min(tree_parents.len())
        .min(target_argmax.len());
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut emitted = Vec::with_capacity(m);
    let mut win_path = Vec::with_capacity(m);
    let mut cur = 0usize;
    win_path.push(0u8);
    loop {
        let target_tok = target_argmax[cur];
        emitted.push(target_tok);
        let mut next_child = None;
        for c in (cur + 1)..m {
            if tree_parents[c] == (cur as i32) && tree_tokens[c] == target_tok {
                next_child = Some(c);
                break;
            }
        }
        if let Some(child) = next_child {
            win_path.push(child as u8);
            cur = child;
        } else {
            break;
        }
    }
    (emitted, win_path)
}

/// Choose optimal speculative tree size `m* in 1..=tree.len()` maximizing expected tok/s using
/// exact linearity of expectation over mutually exclusive sibling branches:
/// `E[emit(m)] = 1 + sum_{i=1}^{m-1} prod_{edge on path 0->i} clamp(p_edge * cal, 0.01, 0.99)`.
pub fn choose_optimal_glimmer_tree_m(
    tree: &GlimmerDraftTree,
    max_nodes: usize,
    model: &GlimmerTimingModel,
) -> usize {
    let cap = max_nodes.min(tree.len()).min(GLIMMER_MAX_VERIFY_T);
    if cap <= 1 {
        return 1;
    }
    if model.is_streamed {
        return cap;
    }

    let cal = model.cal_factor();
    let mut cal_cum = vec![1.0f64; cap];
    let mut best_m = 2usize;
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_emit = 1.0f64;
    let mut exp_emit = 1.0f64;

    for m in 2..=cap {
        let i = m - 1;
        let par = tree.parents[i].max(0) as usize;
        let p_edge = (tree.step_probs[i] as f64 * cal).clamp(0.01, 0.99);
        cal_cum[i] = cal_cum[par] * p_edge;
        exp_emit += cal_cum[i];
        let cyc_ms = model.t_prop_ms + model.t_ver_ms(m) + model.t_app_ms;
        let tps = exp_emit / cyc_ms.max(1e-6);
        if tps > best_tps {
            best_tps = tps;
            best_m = m;
            best_emit = exp_emit;
        }
    }

    if !model.is_streamed {
        let mut depth1_sum = 0.0f64;
        for i in 1..best_m {
            if tree.depths[i] == 1 {
                depth1_sum += cal_cum[i];
            }
        }
        let marginal_spec_tps = best_emit / model.t_ver_ms(best_m).max(1e-6);
        let standalone_tps = 1.0 / model.t1_ms.max(1e-6);
        let margin = if best_m <= 4 { 1.18 } else { 1.0 };
        if depth1_sum < 0.35 || marginal_spec_tps < standalone_tps * margin {
            return 1;
        }
    }

    best_m
}

/// Compute calibrated per-slot acceptance probabilities `p[0..n]` over `[S, 16]` candidate
/// logits/scores by applying Muse Glimmer's target `logit_scale` (`0.196116`) and `softcap`
/// (`20.0`) before softmax so raw unscaled DFlash logits do not saturate to `0.9999`.
pub fn glimmer_slot_probs_from_logits(
    drafts: &[u32],
    cand_ids: &[[u32; GLIMMER_DFLASH_TOPK]],
    slot_logits: &[[f32; GLIMMER_DFLASH_TOPK]],
    logit_scale: f32,
    softcap: f32,
) -> Vec<f32> {
    let n = drafts
        .len()
        .min(cand_ids.len())
        .min(slot_logits.len())
        .min(GLIMMER_DFLASH_NUM_PROPOSALS);
    let mut probs = Vec::with_capacity(n);
    let apply_scale = logit_scale.is_finite() && logit_scale > 0.0 && logit_scale != 1.0;
    let apply_cap = softcap.is_finite() && softcap > 0.0;

    for s in 0..n {
        let logits = &slot_logits[s];
        let ids = &cand_ids[s];
        let mut scaled = [f32::NEG_INFINITY; GLIMMER_DFLASH_TOPK];
        let mut max_l = f32::NEG_INFINITY;
        for c in 0..GLIMMER_DFLASH_TOPK {
            let x = logits[c];
            if !x.is_finite() {
                continue;
            }
            let mut v = if apply_scale { x * logit_scale } else { x };
            if apply_cap {
                v = softcap * (v / softcap).clamp(-20.0, 20.0).tanh();
            }
            scaled[c] = v;
            if v > max_l {
                max_l = v;
            }
        }
        if !max_l.is_finite() {
            probs.push(0.0);
            continue;
        }
        let target = drafts[s];
        let mut sum = 0.0f64;
        let mut matched = 0.0f64;
        let mut found = false;
        for c in 0..GLIMMER_DFLASH_TOPK {
            let v = scaled[c];
            if !v.is_finite() {
                continue;
            }
            let e = ((v - max_l) as f64).exp();
            sum += e;
            if ids[c] == target {
                matched += e;
                found = true;
            }
        }
        let p = if found && sum > 0.0 && sum.is_finite() {
            (matched / sum).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        probs.push(p);
    }
    probs
}

/// Online EMA latency & acceptance-calibration model for Muse Glimmer 1.5-30B + DFlash-2.
///
/// Captures Apple Silicon Metal's exact kernel regimes:
/// - `m == 1`: `q4k_gemv_t1` / `q4k_swiglu_pair_t1` (`~92 ms`)
/// - `m in 2..=4`: zero-barrier register-unrolled `q4k_gemv_t24` / `q4k_swiglu_pair_t24` (`~124 / 158 / 199 ms`)
/// - `m in 5..=8`: dedicated 1-SG `BN=16` `q4k_gemv_smallb_b8` (`~224 ms`)
/// - `m in 9..=16`: 16-row `q4k_gemv_smallb` (`~329 ms`)
/// as well as flat NVMe-dominated latency in Low-RAM streaming mode where `k = 15` dominates.
#[derive(Debug, Clone)]
pub struct GlimmerTimingModel {
    pub is_streamed: bool,
    pub t1_ms: f64,
    pub t_prop_ms: f64,
    pub t24_ms: [f64; 3], // measured/prior anchors for m = 2, 3, 4
    pub t_ver_lo_ms: f64, // anchor at m = 8 (`5 <= m <= 8`)
    pub t_ver_hi_ms: f64, // anchor at m = 16 (`9 <= m <= 16`)
    pub t_app_ms: f64,
    pub pred_acc_ema: f64,
    pub obs_acc_ema: f64,
    pub spec_tps_ema: f64,
    pub low_acc_streak: u32,
    pub skip_draft_remaining: u32,
}

impl GlimmerTimingModel {
    pub fn new(is_streamed: bool) -> Self {
        if is_streamed {
            Self {
                is_streamed: true,
                t1_ms: 1200.0,
                t_prop_ms: 75.0,
                t24_ms: [1205.0, 1210.0, 1215.0],
                t_ver_lo_ms: 1220.0,
                t_ver_hi_ms: 1260.0,
                t_app_ms: 4.0,
                pred_acc_ema: 3.0,
                obs_acc_ema: 2.85,
                spec_tps_ema: 3.0,
                low_acc_streak: 0,
                skip_draft_remaining: 0,
            }
        } else {
            Self {
                is_streamed: false,
                t1_ms: 92.0,
                t_prop_ms: 75.0,
                t24_ms: [124.0, 158.0, 199.0],
                t_ver_lo_ms: 224.0,
                t_ver_hi_ms: 329.0,
                t_app_ms: 4.0,
                pred_acc_ema: 3.0,
                obs_acc_ema: 2.85,
                spec_tps_ema: 12.0,
                low_acc_streak: 0,
                skip_draft_remaining: 0,
            }
        }
    }

    /// Reset per-sequence acceptance / circuit-breaker state while retaining learned hardware timings.
    pub fn reset_sequence(&mut self) {
        self.pred_acc_ema = 3.0;
        self.obs_acc_ema = 2.85;
        self.spec_tps_ema = if self.is_streamed {
            3.0
        } else {
            (1000.0 / self.t1_ms.max(1.0)) * 1.15
        };
        self.low_acc_streak = 0;
        self.skip_draft_remaining = 0;
    }

    /// Predicted target verify latency (ms) for `m = k + 1` tokens (`1 <= m <= 16`).
    #[inline]
    pub fn t_ver_ms(&self, m: usize) -> f64 {
        if m <= 1 {
            self.t1_ms
        } else if m <= 4 {
            self.t24_ms[m - 2].max(self.t1_ms)
        } else if m <= 8 {
            (self.t_ver_lo_ms + 0.6 * (m as f64 - 8.0)).max(self.t24_ms[2])
        } else {
            (self.t_ver_hi_ms + 0.8 * (m as f64 - 16.0)).max(self.t_ver_lo_ms)
        }
    }

    #[inline]
    pub fn standalone_tps(&self) -> f64 {
        1000.0 / self.t1_ms.max(1.0)
    }

    #[inline]
    pub fn cal_factor(&self) -> f64 {
        (self.obs_acc_ema / self.pred_acc_ema.max(0.25)).clamp(0.45, 1.25)
    }

    pub fn observe_prop(&mut self, ms: f64) {
        if ms.is_finite() && ms > 5.0 && ms < 2000.0 {
            self.t_prop_ms = 0.75 * self.t_prop_ms + 0.25 * ms;
        }
    }

    pub fn observe_verify(&mut self, m: usize, ms: f64) {
        if !ms.is_finite() || ms < 5.0 || ms > 30_000.0 {
            return;
        }
        if m <= 1 {
            self.t1_ms = 0.75 * self.t1_ms + 0.25 * ms;
        } else if m <= 4 {
            self.t24_ms[m - 2] = 0.75 * self.t24_ms[m - 2] + 0.25 * ms;
        } else if m <= 8 {
            let norm8 = ms + 0.6 * (8.0 - m as f64);
            self.t_ver_lo_ms = 0.75 * self.t_ver_lo_ms + 0.25 * norm8;
        } else {
            let norm16 = ms + 0.8 * (16.0 - m as f64);
            self.t_ver_hi_ms = 0.75 * self.t_ver_hi_ms + 0.25 * norm16;
        }
    }

    pub fn observe_append(&mut self, ms: f64) {
        if ms.is_finite() && ms > 0.1 && ms < 500.0 {
            self.t_app_ms = 0.75 * self.t_app_ms + 0.25 * ms;
        }
    }

    pub fn observe_acceptance(&mut self, raw_probs: &[f32], k_draft: usize, n_acc: usize) {
        let obs = (n_acc + 1).min(k_draft).min(raw_probs.len());
        if obs == 0 {
            return;
        }
        let pred_sum: f64 = raw_probs[..obs].iter().map(|&p| p as f64).sum();
        self.pred_acc_ema = 0.80 * self.pred_acc_ema + 0.20 * pred_sum;
        self.obs_acc_ema = 0.80 * self.obs_acc_ema + 0.20 * (n_acc.min(obs) as f64);
    }

    /// Update rolling DFlash throughput and engage/clear the Resident `T=1` fallback circuit breaker.
    pub fn observe_dflash_cycle(&mut self, emitted: usize, cycle_ms: f64) {
        if self.is_streamed || !cycle_ms.is_finite() || cycle_ms <= 1.0 {
            return;
        }
        let cyc_tps = (emitted as f64) / (cycle_ms / 1000.0);
        self.spec_tps_ema = 0.65 * self.spec_tps_ema + 0.35 * cyc_tps;
        let base_tps = self.standalone_tps();

        if cyc_tps < base_tps * 0.92 && self.spec_tps_ema < base_tps * 0.96 {
            self.low_acc_streak = self.low_acc_streak.saturating_add(1);
            // Skip drafting for 4 -> 8 -> 12 standalone T=1 steps (capturing taps in batch)
            // before re-probing DFlash so hard prose stays near full T=1 speed!
            self.skip_draft_remaining = (self.low_acc_streak * 4).min(12);
        } else if cyc_tps >= base_tps {
            self.low_acc_streak = 0;
            self.skip_draft_remaining = 0;
        }
    }
}

/// Choose optimal speculative draft length `k* in 0..=max_k` maximizing expected tok/s:
/// `E[emit(k)] / (t_prop + t_ver(k + 1) + t_app)` where `E[emit(k)] = 1 + sum_{j=0}^{k-1} prod_{i=0}^{j} p_i`.
///
/// In Resident mode, returns `0` (abort verify to `T = 1`, saving `~136 ms` vs `T = 8`) when
/// `p_0 < 0.25` or when marginal verify throughput `E[emit(k*)] / t_ver(k* + 1)` falls below
/// standalone `1.0 / t1_ms`. In Low-RAM streaming mode, `t_ver(m)` is nearly flat so `k = max_k`
/// (`15`) is selected automatically.
pub fn choose_optimal_glimmer_k(
    slot_probs: &[f32],
    max_k: usize,
    model: &GlimmerTimingModel,
) -> usize {
    let cap = max_k
        .min(slot_probs.len())
        .min(GLIMMER_DFLASH_NUM_PROPOSALS);
    if cap == 0 {
        return 0;
    }
    // In Low-RAM NVMe streaming mode, 23+ layers stream from SSD (~400-1200 ms regardless of M),
    // so full-width M = cap + 1 always maximizes tokens emitted per NVMe layer sweep!
    if model.is_streamed {
        return cap;
    }

    let cal = model.cal_factor();
    let mut best_k = 1usize;
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_emit = 1.0f64;

    let mut prod = 1.0f64;
    let mut exp_emit = 1.0f64;
    for k in 1..=cap {
        let p = (slot_probs[k - 1] as f64 * cal).clamp(0.01, 0.99);
        prod *= p;
        exp_emit += prod;
        let cyc_ms = model.t_prop_ms + model.t_ver_ms(k + 1) + model.t_app_ms;
        let tps = exp_emit / cyc_ms.max(1e-6);
        if tps > best_tps {
            best_tps = tps;
            best_k = k;
            best_emit = exp_emit;
        }
    }

    if !model.is_streamed {
        let p0 = (slot_probs[0] as f64 * cal).clamp(0.0, 1.0);
        let marginal_spec_tps = best_emit / model.t_ver_ms(best_k + 1).max(1e-6);
        let standalone_tps = 1.0 / model.t1_ms.max(1e-6);
        // With fast T=2..4 kernels (`124-199 ms`), require a clear marginal gain (`1.18x`)
        // on short blocks (`k <= 3`) so borderline `p0 ~ 0.35-0.45` steps abort cleanly to
        // `T=1` (`92 ms`) instead of paying `75 ms` draft cost for ~1.4 tokens and tripping cooldown.
        let margin = if best_k <= 3 { 1.18 } else { 1.0 };
        if p0 < 0.35 || marginal_spec_tps < standalone_tps * margin {
            return 0;
        }
    }

    best_k
}

/// Compute per-slot softmax confidences over `[S, 16]` shortlist logits and truncate at the first
/// uncertain slot (`conf < p_min`), clamped to `[min_k.min(max_k), max_k]` (`max_k <= 15`).
pub fn glimmer_truncate_draft_by_confidence(
    drafts: &[u32],
    cand_ids: &[[u32; GLIMMER_DFLASH_TOPK]],
    cand_logits: &[[f32; GLIMMER_DFLASH_TOPK]],
    max_k: usize,
    min_k: usize,
    p_min: f32,
) -> usize {
    if !p_min.is_finite() || p_min <= 0.0 {
        return max_k.min(drafts.len());
    }
    let eff_max = max_k
        .min(drafts.len())
        .min(cand_ids.len())
        .min(cand_logits.len())
        .min(GLIMMER_DFLASH_NUM_PROPOSALS);
    let eff_min = min_k.min(eff_max);
    if eff_max <= eff_min {
        return eff_min;
    }

    let probs = glimmer_slot_probs_from_logits(
        &drafts[..eff_max],
        &cand_ids[..eff_max],
        &cand_logits[..eff_max],
        1.0,
        0.0,
    );
    let mut k = 0usize;
    for &conf in &probs {
        if conf >= p_min {
            k += 1;
        } else {
            break;
        }
    }
    k.max(eff_min)
}

/// Sample `k` (`<= 15`) draft tokens from DFlash-2's top-16 candidate logits at `(temperature, top_p)`.
pub fn glimmer_sample_dflash_drafts(
    cand_ids: &[[u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    cand_logits: &[[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    k: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (
    [u32; GLIMMER_DFLASH_NUM_PROPOSALS],
    [[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
) {
    let mut drafts = [0u32; GLIMMER_DFLASH_NUM_PROPOSALS];
    let mut q_probs = [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
    let k = k.min(GLIMMER_DFLASH_NUM_PROPOSALS);
    for j in 0..k {
        let q = compute_probs_top_p(&cand_logits[j], params);
        q_probs[j].copy_from_slice(&q[..GLIMMER_DFLASH_TOPK]);
        let choice = sample_categorical(&q_probs[j], rng);
        drafts[j] = cand_ids[j][choice];
    }
    (drafts, q_probs)
}

/// Mathematically lossless Leviathan-Chen speculative rejection sampling with residual correction
/// `(p - q)_+` supporting `k <= 15` Muse Glimmer DFlash-2 proposals.
#[allow(clippy::too_many_arguments)]
pub fn glimmer_verify_speculative_exact(
    drafts: &[u32],
    cand_ids: &[[u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    q_probs: &[[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    target_logits_all: &[f32],
    vocab_stride: usize,
    valid_vocab: usize,
    params: SamplingParams,
    rng: &mut Rng64,
) -> (usize, u32) {
    let k = drafts.len().min(GLIMMER_DFLASH_NUM_PROPOSALS);
    let mut n_accepted = 0usize;

    for j in 0..k {
        let row = &target_logits_all[j * vocab_stride..j * vocab_stride + valid_vocab];
        let mut p = compute_probs_top_p(row, params);

        let x = drafts[j] as usize;
        let p_x = p.get(x).copied().unwrap_or(0.0);
        let mut q_x = 0.0f32;
        for c in 0..GLIMMER_DFLASH_TOPK {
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

        for c in 0..GLIMMER_DFLASH_TOPK {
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
            sample_from_logits(row, params, rng)
        };
        return (n_accepted, corrected);
    }

    let bonus_row = &target_logits_all[k * vocab_stride..k * vocab_stride + valid_vocab];
    let bonus = sample_from_logits(bonus_row, params, rng);
    (n_accepted, bonus)
}

// =============================================================================
// Bounded CPU Hot-Token Embedding Cache (SSD-Streamed token_embd.weight)
// =============================================================================

struct GlimmerEmbedCache {
    tensor: GgufTensorInfo,
    hidden: usize,
    vocab_size: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    data: Vec<u16>,
    hits: u64,
    misses: u64,
}

impl GlimmerEmbedCache {
    fn new(tensor: GgufTensorInfo) -> Result<Self> {
        if tensor.dtype != GgmlType::Q4_K {
            bail!(
                "Expected Q4_K for token_embd.weight, got {:?}",
                tensor.dtype
            );
        }
        let hidden = tensor.n_cols();
        let vocab_size = tensor.n_rows();
        let slots = EMBED_CACHE_SETS * EMBED_CACHE_WAYS;
        Ok(Self {
            tensor,
            hidden,
            vocab_size,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; EMBED_CACHE_SETS],
            data: vec![0u16; slots * hidden],
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn clamp_tok(&self, tok: u32) -> u32 {
        if (tok as usize) < self.vocab_size {
            tok
        } else {
            0
        }
    }

    #[inline]
    fn get(&mut self, tok: u32) -> Option<&[u16]> {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        if self.tags[base] == tok {
            self.victim[set] = 1;
            self.hits += 1;
            let off = base * self.hidden;
            return Some(&self.data[off..off + self.hidden]);
        }
        if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            self.hits += 1;
            let off = (base + 1) * self.hidden;
            return Some(&self.data[off..off + self.hidden]);
        }
        self.misses += 1;
        None
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        self.tags[base] == tok || self.tags[base + 1] == tok
    }

    #[inline]
    fn insert(&mut self, tok: u32, row: &[u16]) {
        let set = (tok as usize) & (EMBED_CACHE_SETS - 1);
        let base = set * EMBED_CACHE_WAYS;
        let slot = if self.tags[base] == tok {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            base + 1
        } else if self.tags[base] == EMPTY_CACHE_TAG {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == EMPTY_CACHE_TAG {
            self.victim[set] = 0;
            base + 1
        } else {
            let w = self.victim[set] as usize;
            self.victim[set] = (w ^ 1) as u8;
            base + w
        };
        self.tags[slot] = tok;
        let off = slot * self.hidden;
        self.data[off..off + self.hidden].copy_from_slice(&row[..self.hidden]);
    }

    fn gather_bf16(
        &mut self,
        ssd: &GgufSsdReader,
        tokens: &[u32],
        dst: &mut [u16],
    ) -> Result<()> {
        let h = self.hidden;
        if dst.len() < tokens.len() * h {
            bail!(
                "GlimmerEmbedCache::gather_bf16 dst len {} < {}",
                dst.len(),
                tokens.len() * h
            );
        }
        if tokens.len() < 16 {
            for (i, &raw_tok) in tokens.iter().enumerate() {
                let tok = self.clamp_tok(raw_tok);
                let out_row = &mut dst[i * h..(i + 1) * h];
                if let Some(hit) = self.get(tok) {
                    out_row.copy_from_slice(hit);
                } else {
                    ssd.read_q4k_rows_bf16(&self.tensor, &[tok], out_row)?;
                    self.insert(tok, out_row);
                }
            }
            return Ok(());
        }

        // Batch prefill path: deduplicate misses, fetch in parallel via Rayon, then scatter.
        let mut misses: Vec<u32> = Vec::new();
        for &raw_tok in tokens {
            let tok = self.clamp_tok(raw_tok);
            if !self.contains(tok) {
                misses.push(tok);
            }
        }
        misses.sort_unstable();
        misses.dedup();
        self.misses += misses.len() as u64;

        let mut fetched = vec![0u16; misses.len() * h];
        if !misses.is_empty() {
            ssd.read_q4k_rows_bf16(&self.tensor, &misses, &mut fetched)?;
        }

        for (i, &raw_tok) in tokens.iter().enumerate() {
            let tok = self.clamp_tok(raw_tok);
            let out_row = &mut dst[i * h..(i + 1) * h];
            if let Ok(m_idx) = misses.binary_search(&tok) {
                out_row.copy_from_slice(&fetched[m_idx * h..(m_idx + 1) * h]);
            } else if let Some(hit) = self.get(tok) {
                out_row.copy_from_slice(hit);
            } else {
                ssd.read_q4k_rows_bf16(&self.tensor, &[tok], out_row)?;
                self.insert(tok, out_row);
            }
        }

        // Warm cache with up to the last 256 missed tokens for subsequent decode turns.
        let keep_start = misses.len().saturating_sub(256);
        for m_idx in keep_start..misses.len() {
            self.insert(misses[m_idx], &fetched[m_idx * h..(m_idx + 1) * h]);
        }
        Ok(())
    }

    fn cache_bytes(&self) -> usize {
        self.tags.len() * 4 + self.victim.len() + self.data.len() * 2
    }
}

// =============================================================================
// Target Model: Hyperparams, Layer Weight Spans, KV Cache, Scratch & Engine
// =============================================================================

/// Parsed Muse Glimmer target model hyperparameters from GGUF KV metadata.
#[derive(Debug, Clone)]
pub struct GlimmerHyperParams {
    pub num_layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f64,
    pub neg_log2_step: f32,
    pub sliding_window: usize,
    pub is_local_layer: Vec<bool>,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub attn_scale: f32,
}

impl GlimmerHyperParams {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let num_layers = gguf
            .get_u32("muse-glimmer.block_count")
            .unwrap_or(52) as usize;
        let hidden = gguf
            .get_u32("muse-glimmer.embedding_length")
            .unwrap_or(6656) as usize;
        let inter = gguf
            .get_u32("muse-glimmer.feed_forward_length")
            .unwrap_or(19_968) as usize;
        let n_heads = gguf
            .get_u32("muse-glimmer.attention.head_count")
            .unwrap_or(32) as usize;
        let n_kv_heads = gguf
            .get_u32("muse-glimmer.attention.head_count_kv")
            .unwrap_or(2) as usize;
        let head_dim = gguf
            .get_u32("muse-glimmer.attention.key_length")
            .unwrap_or(128) as usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let vocab_size = gguf.tensor("output.weight")?.n_rows();

        let rms_eps = gguf
            .get_f32("muse-glimmer.attention.layer_norm_rms_epsilon")
            .unwrap_or(GLIMMER_DEFAULT_RMS_EPS);
        let post_norm_eps = gguf
            .get_f32("muse-glimmer.post_norm_eps")
            .unwrap_or(GLIMMER_DEFAULT_POST_NORM_EPS);
        let rope_theta = gguf
            .get_f32("muse-glimmer.rope.freq_base")
            .map(|v| v as f64)
            .unwrap_or(GLIMMER_DEFAULT_ROPE_THETA);
        let neg_log2_step = -(rope_theta.log2() / (head_dim as f64 / 2.0)) as f32;

        let sliding_window = gguf
            .get_u32("muse-glimmer.attention.sliding_window")
            .unwrap_or(GLIMMER_DEFAULT_SLIDING_WINDOW as u32) as usize;

        let is_local_layer = match gguf.get_bool_array("muse-glimmer.attention.sliding_window_pattern") {
            Some(pat) if pat.len() == num_layers => pat,
            Some(pat) if !pat.is_empty() => (0..num_layers).map(|l| pat[l % pat.len()]).collect(),
            _ => (0..num_layers).map(|l| l % 4 != 3).collect(),
        };

        let logit_scale = gguf
            .get_f32("muse-glimmer.logit_scale")
            .or_else(|| gguf.get_f32("muse-glimmer.output_multiplier"))
            .unwrap_or_else(|| (1.0 / (hidden as f64 / 256.0).sqrt()) as f32);
        let logit_softcap = gguf
            .get_f32("muse-glimmer.final_logit_softcapping")
            .unwrap_or(GLIMMER_DEFAULT_SOFTCAP);
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        if !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || !q_dim.is_multiple_of(256)
            || head_dim != 128
            || n_heads != n_kv_heads * 16
        {
            bail!(
                "Unsupported Muse Glimmer dimensions: H={hidden}, I={inter}, Hq={n_heads}, Hkv={n_kv_heads}, D={head_dim}"
            );
        }

        Ok(Self {
            num_layers,
            hidden,
            inter,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            vocab_size,
            rms_eps,
            post_norm_eps,
            rope_theta,
            neg_log2_step,
            sliding_window,
            is_local_layer,
            logit_scale,
            logit_softcap,
            attn_scale,
        })
    }
}

/// Relative byte offsets of all 14 tensors inside one Muse Glimmer layer's contiguous file span.
#[derive(Debug, Clone, Copy)]
struct GlimmerLayerOffsets {
    attn_norm: usize,
    attn_q: usize,
    attn_k: usize,
    attn_v: usize,
    attn_gate: usize,
    attn_q_norm: usize,
    attn_k_norm: usize,
    attn_output: usize,
    post_attention_norm: usize,
    ffn_norm: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
    post_ffw_norm: usize,
}

#[derive(Debug, Clone)]
struct GlimmerLayerLayout {
    file_offset: u64,
    span_bytes: usize,
    offsets: GlimmerLayerOffsets,
}

enum GlimmerWeightStore {
    Resident {
        layers: Vec<MappedMetalSlice>,
    },
    Streamed {
        pinned: Vec<MappedMetalSlice>,
        stage: [MtlBuffer; 2],
        max_layer_span: usize,
        io_pool: rayon::ThreadPool,
    },
}

impl GlimmerWeightStore {
    fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed { .. })
    }

    fn num_pinned(&self) -> usize {
        match self {
            Self::Resident { layers } => layers.len(),
            Self::Streamed { pinned, .. } => pinned.len(),
        }
    }

    fn staging_bytes(&self) -> usize {
        match self {
            Self::Resident { .. } => 0,
            Self::Streamed { max_layer_span, .. } => 2 * *max_layer_span,
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { layers } => layers.iter().map(|s| s.byte_len).sum(),
            Self::Streamed {
                pinned,
                max_layer_span,
                ..
            } => pinned.iter().map(|s| s.byte_len).sum::<usize>() + 2 * *max_layer_span,
        }
    }
}

/// Per-layer Q8_0 4-group KV cache (`[n_kv_heads, k_cap, 128]` int8 + `[n_kv_heads, k_cap, 4]` fp16).
pub struct GlimmerKvLayer {
    pub is_local: bool,
    pub k_cap: usize,
    pub window: u32,
    pub k_q: MtlBuffer,
    pub k_s: MtlBuffer,
    pub v_q: MtlBuffer,
    pub v_s: MtlBuffer,
}

impl GlimmerKvLayer {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        n_kv_heads: usize,
        head_dim: usize,
        is_local: bool,
        sliding_window: usize,
        max_seq: usize,
    ) -> Result<Self> {
        let (k_cap, window) = if is_local {
            (sliding_window + GLIMMER_MAX_PREFILL_CHUNK, sliding_window as u32)
        } else {
            (max_seq, 0)
        };
        let q_bytes = n_kv_heads * k_cap * head_dim;
        let s_bytes = n_kv_heads * k_cap * 4 * 2;
        Ok(Self {
            is_local,
            k_cap,
            window,
            k_q: MtlBuffer::alloc(device, q_bytes)?,
            k_s: MtlBuffer::alloc(device, s_bytes)?,
            v_q: MtlBuffer::alloc(device, q_bytes)?,
            v_s: MtlBuffer::alloc(device, s_bytes)?,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.k_q.len() + self.k_s.len() + self.v_q.len() + self.v_s.len()
    }
}

/// Activation scratch arena supporting ephemeral prefill expansion & immediate reclamation
/// back to `t_cap = 16` after prefill (`two_scratch_` pattern).
pub struct GlimmerScratch {
    pub t_cap: usize,

    // Ephemeral activation buffers (sized for `t_cap`: 16 during decode, up to 512 during prefill)
    pub h: MtlBuffer,
    pub x_norm: MtlBuffer,
    pub q_buf: MtlBuffer,
    pub k_buf: MtlBuffer,
    pub v_buf: MtlBuffer,
    pub gate_buf: MtlBuffer,
    pub attn_out: MtlBuffer,
    pub o_out: MtlBuffer,
    pub ffn_gate: MtlBuffer,
    pub ffn_up: MtlBuffer,
    pub mlp_mid: MtlBuffer,
    pub down_out: MtlBuffer,

    // Fixed decode / verify buffers (T <= 16)
    pub part_o: MtlBuffer,
    pub part_m: MtlBuffer,
    pub part_l: MtlBuffer,
    pub logits: MtlBuffer,
    pub argmax_val: MtlBuffer,
    pub argmax_idx: MtlBuffer,
    pub argmax_out: MtlBuffer,
    pub taps_verify: Option<MtlBuffer>,
}

impl GlimmerScratch {
    fn alloc_activations(
        device: &ProtocolObject<dyn MTLDevice>,
        t_cap: usize,
        hp: &GlimmerHyperParams,
    ) -> Result<(
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
        MtlBuffer,
    )> {
        Ok((
            MtlBuffer::alloc(device, t_cap * hp.hidden * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.hidden * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.q_dim * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.kv_dim * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.kv_dim * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.q_dim * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.q_dim * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.hidden * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.inter * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.inter * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.inter * 2)?,
            MtlBuffer::alloc(device, t_cap * hp.hidden * 2)?,
        ))
    }

    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        enable_dflash: bool,
    ) -> Result<Self> {
        let t_cap = GLIMMER_MAX_VERIFY_T;
        let (h, x_norm, q_buf, k_buf, v_buf, gate_buf, attn_out, o_out, ffn_gate, ffn_up, mlp_mid, down_out) =
            Self::alloc_activations(device, t_cap, hp)?;

        let argmax_parts = hp.vocab_size.div_ceil(8192);
        let taps_verify = if enable_dflash {
            Some(MtlBuffer::alloc(
                device,
                GLIMMER_MAX_VERIFY_T * 5 * hp.hidden * 2,
            )?)
        } else {
            None
        };

        Ok(Self {
            t_cap,
            h,
            x_norm,
            q_buf,
            k_buf,
            v_buf,
            gate_buf,
            attn_out,
            o_out,
            ffn_gate,
            ffn_up,
            mlp_mid,
            down_out,
            part_o: MtlBuffer::alloc(
                device,
                hp.n_heads * GLIMMER_MAX_VERIFY_T * GLIMMER_MAX_ATTN_SPLITS * hp.head_dim * 4,
            )?,
            part_m: MtlBuffer::alloc(
                device,
                hp.n_heads * GLIMMER_MAX_VERIFY_T * GLIMMER_MAX_ATTN_SPLITS * 4,
            )?,
            part_l: MtlBuffer::alloc(
                device,
                hp.n_heads * GLIMMER_MAX_VERIFY_T * GLIMMER_MAX_ATTN_SPLITS * 4,
            )?,
            logits: MtlBuffer::alloc(device, GLIMMER_MAX_VERIFY_T * hp.vocab_size * 4)?,
            argmax_val: MtlBuffer::alloc(device, GLIMMER_MAX_VERIFY_T * argmax_parts * 4)?,
            argmax_idx: MtlBuffer::alloc(device, GLIMMER_MAX_VERIFY_T * argmax_parts * 4)?,
            argmax_out: MtlBuffer::alloc(device, GLIMMER_MAX_VERIFY_T * 4)?,
            taps_verify,
        })
    }

    pub fn ensure_prefill_capacity(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        needed_t: usize,
    ) -> Result<()> {
        if needed_t <= self.t_cap {
            return Ok(());
        }
        let new_cap = needed_t.min(GLIMMER_MAX_PREFILL_CHUNK);
        if needed_t > GLIMMER_MAX_PREFILL_CHUNK {
            bail!(
                "Prefill chunk {needed_t} exceeds GLIMMER_MAX_PREFILL_CHUNK ({GLIMMER_MAX_PREFILL_CHUNK})"
            );
        }
        let (h, x_norm, q_buf, k_buf, v_buf, gate_buf, attn_out, o_out, ffn_gate, ffn_up, mlp_mid, down_out) =
            Self::alloc_activations(device, new_cap, hp)?;
        self.h = h;
        self.x_norm = x_norm;
        self.q_buf = q_buf;
        self.k_buf = k_buf;
        self.v_buf = v_buf;
        self.gate_buf = gate_buf;
        self.attn_out = attn_out;
        self.o_out = o_out;
        self.ffn_gate = ffn_gate;
        self.ffn_up = ffn_up;
        self.mlp_mid = mlp_mid;
        self.down_out = down_out;
        self.t_cap = new_cap;
        Ok(())
    }

    pub fn reclaim_prefill_scratch(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
    ) -> Result<()> {
        if self.t_cap <= GLIMMER_MAX_VERIFY_T {
            return Ok(());
        }
        let new_cap = GLIMMER_MAX_VERIFY_T;
        let (h, x_norm, q_buf, k_buf, v_buf, gate_buf, attn_out, o_out, ffn_gate, ffn_up, mlp_mid, down_out) =
            Self::alloc_activations(device, new_cap, hp)?;
        self.h = h;
        self.x_norm = x_norm;
        self.q_buf = q_buf;
        self.k_buf = k_buf;
        self.v_buf = v_buf;
        self.gate_buf = gate_buf;
        self.attn_out = attn_out;
        self.o_out = o_out;
        self.ffn_gate = ffn_gate;
        self.ffn_up = ffn_up;
        self.mlp_mid = mlp_mid;
        self.down_out = down_out;
        self.t_cap = new_cap;
        Ok(())
    }

    pub fn resident_bytes(&self) -> usize {
        self.h.len()
            + self.x_norm.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.gate_buf.len()
            + self.attn_out.len()
            + self.o_out.len()
            + self.ffn_gate.len()
            + self.ffn_up.len()
            + self.mlp_mid.len()
            + self.down_out.len()
            + self.part_o.len()
            + self.part_m.len()
            + self.part_l.len()
            + self.logits.len()
            + self.argmax_val.len()
            + self.argmax_idx.len()
            + self.argmax_out.len()
            + self.taps_verify.as_ref().map_or(0, |b| b.len())
    }
}

/// Complete session KV + scratch state for Muse Glimmer 1.5-30B.
pub struct GlimmerState {
    pub kv_layers: Vec<GlimmerKvLayer>,
    pub scratch: GlimmerScratch,
    pub seq_pos: usize,
    pub max_seq: usize,
}

impl GlimmerState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        hp: &GlimmerHyperParams,
        max_seq: usize,
        enable_dflash: bool,
    ) -> Result<Self> {
        let max_seq = max_seq.max(64);
        let mut kv_layers = Vec::with_capacity(hp.num_layers);
        for l in 0..hp.num_layers {
            kv_layers.push(GlimmerKvLayer::new(
                device,
                hp.n_kv_heads,
                hp.head_dim,
                hp.is_local_layer[l],
                hp.sliding_window,
                max_seq,
            )?);
        }
        let scratch = GlimmerScratch::new(device, hp, enable_dflash)?;
        Ok(Self {
            kv_layers,
            scratch,
            seq_pos: 0,
            max_seq,
        })
    }

    /// O(1) sequence reset.
    #[inline]
    pub fn reset(&mut self) {
        self.seq_pos = 0;
    }

    /// O(1) rollback for rejected speculative tokens (pure attention: 0.00 ms!).
    #[inline]
    pub fn rollback(&mut self, new_pos: usize) {
        self.seq_pos = new_pos.min(self.seq_pos);
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_layers.iter().map(|k| k.resident_bytes()).sum()
    }

    pub fn resident_bytes(&self) -> usize {
        self.kv_bytes() + self.scratch.resident_bytes()
    }
}

/// Forward pass output containing greedy argmax IDs and count of computed logit rows.
pub struct GlimmerForwardOutput {
    pub argmax_ids: Vec<u32>,
    pub logit_rows: usize,
}

impl GlimmerForwardOutput {
    pub fn logits_slice<'a>(&self, state: &'a GlimmerState, vocab: usize) -> &'a [f32] {
        state.scratch.logits.as_slice::<f32>(self.logit_rows * vocab)
    }
}

/// Native Rust + Metal 3.1 Muse Glimmer 1.5-30B inference engine.
pub struct GlimmerEngine {
    pub ctx: MetalContext,
    pub hp: GlimmerHyperParams,
    pub gguf_path: PathBuf,
    ssd: GgufSsdReader,
    embed_cache: Mutex<GlimmerEmbedCache>,
    output_weight: MappedMetalSlice,
    output_norm: MappedMetalSlice,
    layer_layouts: Vec<GlimmerLayerLayout>,
    weights: GlimmerWeightStore,
    tap_layers: [usize; 5],
    tap_after: bool,
}

impl GlimmerEngine {
    /// Load Muse Glimmer 1.5-30B from a GGUF file in Resident (`layer_cache_mib: None`) or
    /// Low-RAM double-buffered streaming (`layer_cache_mib: Some(mib)`) mode.
    pub fn load(
        gguf_path: &Path,
        layer_cache_mib: Option<usize>,
        tap_layers: Option<[usize; 5]>,
    ) -> Result<(Self, GgufFile)> {
        let gguf = GgufFile::open(gguf_path)?;
        let hp = GlimmerHyperParams::from_gguf(&gguf)?;

        let mut ctx = MetalContext::new()?;
        let cache_dir = default_glimmer_shader_cache_dir();
        ctx.compile_library(GLIMMER_SHADER_SOURCES, cache_dir.as_deref())?;

        let ssd = GgufSsdReader::open(&gguf)?;
        let emb_info = gguf.tensor("token_embd.weight")?.clone();
        let embed_cache = Mutex::new(GlimmerEmbedCache::new(emb_info)?);

        let output_weight = gguf.map_tensor_metal("output.weight", &ctx.device)?;
        let output_norm = gguf.map_tensor_metal("output_norm.weight", &ctx.device)?;

        // Build contiguous byte span layouts for all 52 transformer blocks.
        let mut layer_layouts = Vec::with_capacity(hp.num_layers);
        let mut max_layer_span = 0usize;
        for l in 0..hp.num_layers {
            let get_t = |suffix: &str, expected_dt: GgmlType| -> Result<&GgufTensorInfo> {
                let name = format!("blk.{l}.{suffix}");
                let info = gguf.tensor(&name)?;
                if info.dtype != expected_dt {
                    bail!(
                        "Layer tensor '{name}' expected {expected_dt:?}, got {:?}",
                        info.dtype
                    );
                }
                Ok(info)
            };

            let t_attn_norm = get_t("attn_norm.weight", GgmlType::F32)?;
            let t_attn_q = get_t("attn_q.weight", GgmlType::Q4_K)?;
            let t_attn_k = get_t("attn_k.weight", GgmlType::Q4_K)?;
            let t_attn_v = get_t("attn_v.weight", GgmlType::Q4_K)?;
            let t_attn_gate = get_t("attn_gate.weight", GgmlType::Q4_K)?;
            let t_attn_q_norm = get_t("attn_q_norm.weight", GgmlType::F32)?;
            let t_attn_k_norm = get_t("attn_k_norm.weight", GgmlType::F32)?;
            let t_attn_output = get_t("attn_output.weight", GgmlType::Q4_K)?;
            let t_post_attn_norm = get_t("post_attention_norm.weight", GgmlType::F32)?;
            let t_ffn_norm = get_t("ffn_norm.weight", GgmlType::F32)?;
            let t_ffn_gate = get_t("ffn_gate.weight", GgmlType::Q4_K)?;
            let t_ffn_up = get_t("ffn_up.weight", GgmlType::Q4_K)?;
            let t_ffn_down = get_t("ffn_down.weight", GgmlType::Q4_K)?;
            let t_post_ffw_norm = get_t("post_ffw_norm.weight", GgmlType::F32)?;

            let all = [
                t_attn_norm,
                t_attn_q,
                t_attn_k,
                t_attn_v,
                t_attn_gate,
                t_attn_q_norm,
                t_attn_k_norm,
                t_attn_output,
                t_post_attn_norm,
                t_ffn_norm,
                t_ffn_gate,
                t_ffn_up,
                t_ffn_down,
                t_post_ffw_norm,
            ];
            let spans: Vec<(u64, u64)> = all.iter().map(|t| (t.offset, t.n_bytes)).collect();
            let (min_off, span_bytes) = compute_layer_span(&spans)?;
            max_layer_span = max_layer_span.max(span_bytes);

            let rel = |t: &GgufTensorInfo| (t.offset - min_off) as usize;
            layer_layouts.push(GlimmerLayerLayout {
                file_offset: gguf.data_start + min_off,
                span_bytes,
                offsets: GlimmerLayerOffsets {
                    attn_norm: rel(t_attn_norm),
                    attn_q: rel(t_attn_q),
                    attn_k: rel(t_attn_k),
                    attn_v: rel(t_attn_v),
                    attn_gate: rel(t_attn_gate),
                    attn_q_norm: rel(t_attn_q_norm),
                    attn_k_norm: rel(t_attn_k_norm),
                    attn_output: rel(t_attn_output),
                    post_attention_norm: rel(t_post_attn_norm),
                    ffn_norm: rel(t_ffn_norm),
                    ffn_gate: rel(t_ffn_gate),
                    ffn_up: rel(t_ffn_up),
                    ffn_down: rel(t_ffn_down),
                    post_ffw_norm: rel(t_post_ffw_norm),
                },
            });
        }

        let num_pinned = plan_pinned_layers(layer_cache_mib, hp.num_layers, max_layer_span);
        let weights = if layer_cache_mib.is_none() || num_pinned >= hp.num_layers {
            let mut layers = Vec::with_capacity(hp.num_layers);
            for lay in &layer_layouts {
                layers.push(gguf.map_range_metal(lay.file_offset, lay.span_bytes, &ctx.device)?);
            }
            GlimmerWeightStore::Resident { layers }
        } else {
            let mut pinned = Vec::with_capacity(num_pinned);
            for lay in &layer_layouts[..num_pinned] {
                pinned.push(gguf.map_range_metal(lay.file_offset, lay.span_bytes, &ctx.device)?);
            }
            let stage = [
                MtlBuffer::alloc(&ctx.device, max_layer_span)?,
                MtlBuffer::alloc(&ctx.device, max_layer_span)?,
            ];
            let io_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .thread_name(|i| format!("glimmer-ssd-{i}"))
                .build()
                .context("Failed to create Glimmer QD=4 SSD streaming thread pool")?;
            GlimmerWeightStore::Streamed {
                pinned,
                stage,
                max_layer_span,
                io_pool,
            }
        };

        let tap_after = parse_env_bool("GLIMMER_DFLASH_TAP_AFTER").unwrap_or(false);

        Ok((
            Self {
                ctx,
                hp,
                gguf_path: gguf_path.to_path_buf(),
                ssd,
                embed_cache,
                output_weight,
                output_norm,
                layer_layouts,
                weights,
                tap_layers: tap_layers.unwrap_or(GLIMMER_DEFAULT_TAP_LAYERS),
                tap_after,
            },
            gguf,
        ))
    }

    pub fn set_tap_layers(&mut self, layers: [usize; 5]) {
        self.tap_layers = layers;
    }

    #[inline]
    pub fn is_streamed(&self) -> bool {
        self.weights.is_streamed()
    }

    #[inline]
    pub fn num_pinned_layers(&self) -> usize {
        self.weights.num_pinned()
    }

    #[inline]
    pub fn staging_bytes(&self) -> usize {
        self.weights.staging_bytes()
    }

    #[inline]
    pub fn output_weight_slice(&self) -> &MappedMetalSlice {
        &self.output_weight
    }

    /// Gather raw BF16 token embeddings directly from the SSD-streamed cache (also used by DFlash-2).
    pub fn gather_embeddings_bf16(&self, tokens: &[u32], dst: &mut [u16]) -> Result<()> {
        let mut cache = self
            .embed_cache
            .lock()
            .map_err(|_| anyhow!("GlimmerEmbedCache mutex poisoned"))?;
        cache.gather_bf16(&self.ssd, tokens, dst)
    }

    pub fn active_ram_bytes(&self, state: &GlimmerState) -> usize {
        let embed_bytes = self
            .embed_cache
            .lock()
            .map(|c| c.cache_bytes())
            .unwrap_or(0);
        self.output_weight.byte_len
            + self.output_norm.byte_len
            + self.weights.resident_bytes()
            + state.resident_bytes()
            + embed_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q4k_proj(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_off: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        let p = Q4kGemvParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        let bufs = [(x_buf, x_off), (w_buf, w_off), (y_buf, y_off)];
        if b == 1 {
            let pso = self.ctx.pipeline("q4k_gemv_t1")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if b <= 4 {
            let pso = self.ctx.pipeline("q4k_gemv_t24")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if b <= 8 {
            let pso = self.ctx.pipeline("q4k_gemv_smallb_b8")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (32, 1, 1),
            );
        } else if b <= 16 {
            let pso = self.ctx.pipeline("q4k_gemv_smallb")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        } else {
            let pso = self.ctx.pipeline("q4k_gemm_prefill")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    fn encode_tap_blit(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        h_buf: &MtlBuffer,
        taps_buf: &MtlBuffer,
        base_byte_off: usize,
        slot: usize,
        t_len: usize,
    ) {
        let row_bytes = self.hp.hidden * 2;
        let tap_row_bytes = 5 * row_bytes;
        let blit = cb
            .blitCommandEncoder()
            .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
        for t in 0..t_len {
            let src_off = t * row_bytes;
            let dst_off = base_byte_off + t * tap_row_bytes + slot * row_bytes;
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    h_buf.raw(),
                    src_off,
                    taps_buf.raw(),
                    dst_off,
                    row_bytes,
                );
            }
        }
        blit.endEncoding();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
        enc: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        state: &GlimmerState,
        layer_idx: usize,
        w_buf: &ProtocolObject<dyn MTLBuffer>,
        w_base: usize,
        t_len: usize,
        pos0: usize,
        tap_out: Option<(&MtlBuffer, usize)>,
        tree: Option<&GlimmerTreeSpec>,
    ) -> Result<()> {
        let offs = &self.layer_layouts[layer_idx].offsets;
        let kv = &state.kv_layers[layer_idx];
        let sc = &state.scratch;
        let hp = &self.hp;

        // Optional DFlash-2 tap ENTERING layer `layer_idx` (default: HF hidden_states[L]).
        if !self.tap_after
            && let Some((taps_buf, base_off)) = tap_out
            && let Some(slot) = self.tap_layers.iter().position(|&l| l == layer_idx)
        {
            enc.endEncoding();
            self.encode_tap_blit(cb, &sc.h, taps_buf, base_off, slot, t_len);
            *enc = MetalContext::new_concurrent_encoder(cb);
        }

        let pso_rms = self.ctx.pipeline("glimmer_rmsnorm")?;
        let pso_post = self.ctx.pipeline("glimmer_post_norm_add")?;
        let pso_qk_rope = self.ctx.pipeline("glimmer_qk_norm_rope_kv_write")?;
        let pso_attn_p1 = self.ctx.pipeline("glimmer_gqa_attn_gated_p1")?;
        let pso_attn_p2 = self.ctx.pipeline("glimmer_gqa_attn_gated_p2")?;
        let pso_swiglu = self.ctx.pipeline("glimmer_swiglu")?;

        // 1. attn_norm: h -> x_norm
        let norm_p = GlimmerRmsNormParams {
            t: t_len as u32,
            d: hp.hidden as u32,
            has_weight: 1,
            eps: hp.rms_eps,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_rms,
            &[
                (sc.h.raw(), 0),
                (w_buf, w_base + offs.attn_norm),
                (sc.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 2. CONCURRENT Q, K, V, Gate projections reading immutable `x_norm` into disjoint buffers
        self.encode_q4k_proj(
            enc,
            sc.x_norm.raw(),
            0,
            w_buf,
            w_base + offs.attn_q,
            sc.q_buf.raw(),
            0,
            hp.q_dim,
            hp.hidden,
            t_len,
        )?;
        self.encode_q4k_proj(
            enc,
            sc.x_norm.raw(),
            0,
            w_buf,
            w_base + offs.attn_k,
            sc.k_buf.raw(),
            0,
            hp.kv_dim,
            hp.hidden,
            t_len,
        )?;
        self.encode_q4k_proj(
            enc,
            sc.x_norm.raw(),
            0,
            w_buf,
            w_base + offs.attn_v,
            sc.v_buf.raw(),
            0,
            hp.kv_dim,
            hp.hidden,
            t_len,
        )?;
        self.encode_q4k_proj(
            enc,
            sc.x_norm.raw(),
            0,
            w_buf,
            w_base + offs.attn_gate,
            sc.gate_buf.raw(),
            0,
            hp.q_dim,
            hp.hidden,
            t_len,
        )?;
        MetalContext::barrier_all(enc);

        // 3. Fused QK-RMSNorm + Conditional NORM RoPE (local) / NoPE (global) + Q8_0 KV Write
        let rope_mode = if kv.is_local { 1u32 } else { 0u32 };
        let (is_tree_u32, tree_depths, tree_anc_mask) = match tree {
            Some(spec) => (1u32, spec.tree_depths, spec.tree_anc_mask),
            None => (0u32, [0u32; 4], [0u32; 8]),
        };
        let qk_p = GlimmerQkRopeKvParams {
            t: t_len as u32,
            pos0: pos0 as u32,
            k_cap: kv.k_cap as u32,
            window: kv.window,
            num_q_heads: hp.n_heads as u32,
            num_kv_heads: hp.n_kv_heads as u32,
            q_row_stride: hp.q_dim as u32,
            k_row_stride: hp.kv_dim as u32,
            v_row_stride: hp.kv_dim as u32,
            rope_mode,
            eps: hp.rms_eps,
            neg_log2_step: hp.neg_log2_step,
            tree_depths,
            is_tree: is_tree_u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        MetalContext::dispatch_2d(
            enc,
            pso_qk_rope,
            &[
                (sc.q_buf.raw(), 0),
                (sc.k_buf.raw(), 0),
                (sc.v_buf.raw(), 0),
                (w_buf, w_base + offs.attn_q_norm),
                (w_buf, w_base + offs.attn_k_norm),
                (sc.q_buf.raw(), 0),
                (kv.k_q.raw(), 0),
                (kv.k_s.raw(), 0),
                (kv.v_q.raw(), 0),
                (kv.v_s.raw(), 0),
            ],
            &[(10, bytemuck::bytes_of(&qk_p))],
            (hp.n_heads + 2 * hp.n_kv_heads, t_len, 1),
            (32, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 4. Hardware MMA GQA 32Q/2KV FlashAttention over Q8_0 KV + fused sigmoid(gate) * attn_out
        let eff_keys = if kv.window > 0 {
            (pos0 + t_len).min(kv.window as usize)
        } else {
            pos0 + t_len
        };
        let splits: u32 = if t_len == 1 && eff_keys >= 512 {
            8
        } else if t_len <= GLIMMER_MAX_VERIFY_T && eff_keys >= 512 {
            4
        } else {
            1
        };
        let attn_p = GlimmerGqaAttnParams {
            t: t_len as u32,
            pos0: pos0 as u32,
            k_cap: kv.k_cap as u32,
            window: kv.window,
            num_q_heads: hp.n_heads as u32,
            num_kv_heads: hp.n_kv_heads as u32,
            splits,
            has_gate: 1,
            scale: hp.attn_scale,
            is_tree: is_tree_u32,
            pad1: 0,
            pad2: 0,
            tree_depths,
            tree_anc_mask,
        };
        MetalContext::dispatch_3d(
            enc,
            pso_attn_p1,
            &[
                (sc.q_buf.raw(), 0),
                (kv.k_q.raw(), 0),
                (kv.k_s.raw(), 0),
                (kv.v_q.raw(), 0),
                (kv.v_s.raw(), 0),
                (sc.gate_buf.raw(), 0),
                (sc.attn_out.raw(), 0),
                (sc.part_o.raw(), 0),
                (sc.part_m.raw(), 0),
                (sc.part_l.raw(), 0),
            ],
            &[(10, bytemuck::bytes_of(&attn_p))],
            (1, hp.n_kv_heads, t_len * splits as usize),
            (32, 4, 1),
        );
        MetalContext::barrier_all(enc);
        if splits > 1 {
            MetalContext::dispatch_3d(
                enc,
                pso_attn_p2,
                &[
                    (sc.part_o.raw(), 0),
                    (sc.part_m.raw(), 0),
                    (sc.part_l.raw(), 0),
                    (sc.gate_buf.raw(), 0),
                    (sc.attn_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&attn_p))],
                (1, hp.n_heads, t_len),
                (32, 1, 1),
            );
            MetalContext::barrier_all(enc);
        }

        // 5. o_proj -> post_attention_norm + residual add into h
        self.encode_q4k_proj(
            enc,
            sc.attn_out.raw(),
            0,
            w_buf,
            w_base + offs.attn_output,
            sc.o_out.raw(),
            0,
            hp.hidden,
            hp.q_dim,
            t_len,
        )?;
        MetalContext::barrier_all(enc);

        let post_p = GlimmerPostNormAddParams {
            t: t_len as u32,
            d: hp.hidden as u32,
            eps: hp.post_norm_eps,
            pad: 0,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_post,
            &[
                (sc.h.raw(), 0),
                (sc.o_out.raw(), 0),
                (w_buf, w_base + offs.post_attention_norm),
            ],
            &[(3, bytemuck::bytes_of(&post_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 6. ffn_norm: h -> x_norm
        MetalContext::dispatch_1d(
            enc,
            pso_rms,
            &[
                (sc.h.raw(), 0),
                (w_buf, w_base + offs.ffn_norm),
                (sc.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // 7. FFN SwiGLU: fused `q4k_swiglu_pair_t1` (T=1), fused `q4k_swiglu_pair_t24` (T=2..4),
        //    concurrent gate+up -> glimmer_swiglu for T>=5
        if t_len == 1 || (2..=4).contains(&t_len) {
            let pso_pair = self.ctx.pipeline(if t_len == 1 {
                "q4k_swiglu_pair_t1"
            } else {
                "q4k_swiglu_pair_t24"
            })?;
            let gp = Q4kGemvParams {
                m: hp.inter as u32,
                n: hp.hidden as u32,
                b: t_len as u32,
                out_f32: 0,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                enc,
                pso_pair,
                &[
                    (sc.x_norm.raw(), 0),
                    (w_buf, w_base + offs.ffn_gate),
                    (w_buf, w_base + offs.ffn_up),
                    (sc.mlp_mid.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&gp))],
                (hp.inter.div_ceil(8), 1, 1),
                (64, 1, 1),
            );
            MetalContext::barrier_all(enc);
        } else {
            self.encode_q4k_proj(
                enc,
                sc.x_norm.raw(),
                0,
                w_buf,
                w_base + offs.ffn_gate,
                sc.ffn_gate.raw(),
                0,
                hp.inter,
                hp.hidden,
                t_len,
            )?;
            self.encode_q4k_proj(
                enc,
                sc.x_norm.raw(),
                0,
                w_buf,
                w_base + offs.ffn_up,
                sc.ffn_up.raw(),
                0,
                hp.inter,
                hp.hidden,
                t_len,
            )?;
            MetalContext::barrier_all(enc);

            let sw_p = GlimmerSwiGluParams {
                t: t_len as u32,
                inter: hp.inter as u32,
                gate_stride: hp.inter as u32,
                up_stride: hp.inter as u32,
            };
            MetalContext::dispatch_2d(
                enc,
                pso_swiglu,
                &[
                    (sc.ffn_gate.raw(), 0),
                    (sc.ffn_up.raw(), 0),
                    (sc.mlp_mid.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&sw_p))],
                (hp.inter.div_ceil(256), t_len, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(enc);
        }

        // 8. ffn_down -> post_ffw_norm + residual add into h
        self.encode_q4k_proj(
            enc,
            sc.mlp_mid.raw(),
            0,
            w_buf,
            w_base + offs.ffn_down,
            sc.down_out.raw(),
            0,
            hp.hidden,
            hp.inter,
            t_len,
        )?;
        MetalContext::barrier_all(enc);

        MetalContext::dispatch_1d(
            enc,
            pso_post,
            &[
                (sc.h.raw(), 0),
                (sc.down_out.raw(), 0),
                (w_buf, w_base + offs.post_ffw_norm),
            ],
            &[(3, bytemuck::bytes_of(&post_p))],
            (t_len, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        // Optional DFlash-2 tap AFTER layer `layer_idx` (when GLIMMER_DFLASH_TAP_AFTER=1).
        if self.tap_after
            && let Some((taps_buf, base_off)) = tap_out
            && let Some(slot) = self.tap_layers.iter().position(|&l| l == layer_idx)
        {
            enc.endEncoding();
            self.encode_tap_blit(cb, &sc.h, taps_buf, base_off, slot, t_len);
            *enc = MetalContext::new_concurrent_encoder(cb);
        }

        Ok(())
    }

    fn encode_final_lm_head(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        state: &GlimmerState,
        t_len: usize,
        logits_mode: LogitsMode,
    ) -> Result<usize> {
        let hp = &self.hp;
        let sc = &state.scratch;
        let (h_byte_off, logit_rows) = match logits_mode {
            LogitsMode::None => return Ok(0),
            LogitsMode::LastTokenOnly => ((t_len - 1) * hp.hidden * 2, 1usize),
            LogitsMode::AllTokens => {
                if t_len > GLIMMER_MAX_VERIFY_T {
                    bail!(
                        "LogitsMode::AllTokens supports at most {GLIMMER_MAX_VERIFY_T} tokens, got {t_len}"
                    );
                }
                (0usize, t_len)
            }
        };

        let pso_rms = self.ctx.pipeline("glimmer_rmsnorm")?;
        let norm_p = GlimmerRmsNormParams {
            t: logit_rows as u32,
            d: hp.hidden as u32,
            has_weight: 1,
            eps: hp.rms_eps,
        };
        MetalContext::dispatch_1d(
            enc,
            pso_rms,
            &[
                (sc.h.raw(), h_byte_off),
                (self.output_norm.buf.raw(), self.output_norm.inner_offset),
                (sc.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_p))],
            (logit_rows, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);

        let lm_p = Q4kGemvParams {
            m: hp.vocab_size as u32,
            n: hp.hidden as u32,
            b: logit_rows as u32,
            out_f32: 1,
            logit_scale: hp.logit_scale,
            softcap: hp.logit_softcap,
            pad0: 0,
            pad1: 0,
        };
        let lm_bufs = [
            (sc.x_norm.raw(), 0),
            (
                self.output_weight.buf.raw(),
                self.output_weight.inner_offset,
            ),
            (sc.logits.raw(), 0),
        ];
        if logit_rows == 1 {
            let pso_lm = self.ctx.pipeline("q4k_lm_head_t1")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm,
                &lm_bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (hp.vocab_size.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if logit_rows <= 3 {
            let pso_lm = self.ctx.pipeline("q4k_lm_head_t24")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm,
                &lm_bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (hp.vocab_size.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if logit_rows <= 8 {
            let pso_lm = self.ctx.pipeline("q4k_lm_head_batch_b8")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm,
                &lm_bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (hp.vocab_size.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        } else {
            let pso_lm = self.ctx.pipeline("q4k_lm_head_batch")?;
            MetalContext::dispatch_1d(
                enc,
                pso_lm,
                &lm_bufs,
                &[(3, bytemuck::bytes_of(&lm_p))],
                (hp.vocab_size.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        }
        MetalContext::barrier_all(enc);

        let parts = hp.vocab_size.div_ceil(8192);
        let arg_p = GlimmerArgmaxParams {
            b: logit_rows as u32,
            vocab_stride: hp.vocab_size as u32,
            valid_vocab: hp.vocab_size as u32,
            parts: parts as u32,
        };
        let pso_am1 = self.ctx.pipeline("glimmer_argmax_p1")?;
        let pso_am2 = self.ctx.pipeline("glimmer_argmax_p2")?;
        MetalContext::dispatch_2d(
            enc,
            pso_am1,
            &[
                (sc.logits.raw(), 0),
                (sc.argmax_val.raw(), 0),
                (sc.argmax_idx.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&arg_p))],
            (parts, logit_rows, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(enc);
        MetalContext::dispatch_1d(
            enc,
            pso_am2,
            &[
                (sc.argmax_val.raw(), 0),
                (sc.argmax_idx.raw(), 0),
                (sc.argmax_out.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&arg_p))],
            (logit_rows, 1, 1),
            (32, 1, 1),
        );

        Ok(logit_rows)
    }

    /// Execute one forward pass over `tokens` (`1 <= T <= 512`).
    ///
    /// - Resident mode: entire 52-layer pass + LM head + argmax runs in ONE `MTLCommandBuffer`.
    /// - Low-RAM streaming mode: pinned layers run in one CB, then unpinned layers run double-buffered
    ///   with `QD=4` parallel NVMe prefetch of layer `L+1` overlapped with GPU execution of layer `L`.
    pub fn forward_step(
        &self,
        state: &mut GlimmerState,
        tokens: &[u32],
        logits_mode: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
    ) -> Result<GlimmerForwardOutput> {
        self.forward_step_tree(state, tokens, logits_mode, tap_out, None)
    }

    pub fn forward_step_tree(
        &self,
        state: &mut GlimmerState,
        tokens: &[u32],
        logits_mode: LogitsMode,
        tap_out: Option<(&MtlBuffer, usize)>,
        tree: Option<&GlimmerTreeSpec>,
    ) -> Result<GlimmerForwardOutput> {
        let t_len = tokens.len();
        if t_len == 0 {
            return Ok(GlimmerForwardOutput {
                argmax_ids: Vec::new(),
                logit_rows: 0,
            });
        }
        let pos0 = state.seq_pos;
        if pos0 + t_len > state.max_seq {
            bail!(
                "Sequence position {} + {} exceeds max_seq ({})",
                pos0,
                t_len,
                state.max_seq
            );
        }

        state
            .scratch
            .ensure_prefill_capacity(&self.ctx.device, &self.hp, t_len)?;

        // 0. Gather BF16 token embeddings from SSD-streamed hot cache directly into `state.scratch.h`.
        {
            let h_dst = state
                .scratch
                .h
                .as_mut_slice::<u16>(t_len * self.hp.hidden);
            self.gather_embeddings_bf16(tokens, h_dst)?;
        }

        let embd_norm_p = GlimmerRmsNormParams {
            t: t_len as u32,
            d: self.hp.hidden as u32,
            has_weight: 0,
            eps: self.hp.rms_eps,
        };
        let pso_rms = self.ctx.pipeline("glimmer_rmsnorm")?;

        let logit_rows: usize;

        match &self.weights {
            GlimmerWeightStore::Resident { layers } => {
                let cb = self.ctx.new_command_buffer();
                let mut enc = MetalContext::new_concurrent_encoder(&cb);

                // Weightless `embd_norm` in-place on `h`.
                MetalContext::dispatch_1d(
                    &enc,
                    pso_rms,
                    &[
                        (state.scratch.h.raw(), 0),
                        (self.output_norm.buf.raw(), self.output_norm.inner_offset),
                        (state.scratch.h.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&embd_norm_p))],
                    (t_len, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(&enc);

                for (l, slice) in layers.iter().enumerate() {
                    self.encode_layer(
                        &cb,
                        &mut enc,
                        state,
                        l,
                        slice.buf.raw(),
                        slice.inner_offset,
                        t_len,
                        pos0,
                        tap_out,
                        tree,
                    )?;
                }

                logit_rows = self.encode_final_lm_head(&enc, state, t_len, logits_mode)?;
                enc.endEncoding();
                cb.commit();
                cb.waitUntilCompleted();
                if let Some(err) = cb.error() {
                    bail!(
                        "Metal command buffer failed in GlimmerEngine::forward_step: {}",
                        err.localizedDescription()
                    );
                }
            }
            GlimmerWeightStore::Streamed {
                pinned,
                stage,
                io_pool,
                ..
            } => {
                let num_pinned = pinned.len();
                let n_layers = self.hp.num_layers;

                // Phase 1: embd_norm + pinned layers `0..num_pinned` on GPU, overlapped with
                // prefetching first streamed layer `num_pinned` into `stage[num_pinned & 1]`.
                let cb_init = self.ctx.new_command_buffer();
                let mut enc_init = MetalContext::new_concurrent_encoder(&cb_init);
                MetalContext::dispatch_1d(
                    &enc_init,
                    pso_rms,
                    &[
                        (state.scratch.h.raw(), 0),
                        (self.output_norm.buf.raw(), self.output_norm.inner_offset),
                        (state.scratch.h.raw(), 0),
                    ],
                    &[(3, bytemuck::bytes_of(&embd_norm_p))],
                    (t_len, 1, 1),
                    (256, 1, 1),
                );
                MetalContext::barrier_all(&enc_init);
                for (l, slice) in pinned.iter().enumerate() {
                    self.encode_layer(
                        &cb_init,
                        &mut enc_init,
                        state,
                        l,
                        slice.buf.raw(),
                        slice.inner_offset,
                        t_len,
                        pos0,
                        tap_out,
                        tree,
                    )?;
                }
                enc_init.endEncoding();
                cb_init.commit();

                if num_pinned < n_layers {
                    let lay = &self.layer_layouts[num_pinned];
                    let dst = stage[num_pinned & 1].as_mut_slice::<u8>(lay.span_bytes);
                    self.ssd
                        .pread_span_parallel(lay.file_offset, dst, io_pool)?;
                }

                // Phase 2: Double-buffered ping-pong streaming of layers `num_pinned..n_layers`.
                // `cb_init` executes strictly before `cb(num_pinned)` on the same Metal command queue
                // and does not touch `stage[0..2]`, so we commit `cb(num_pinned)` immediately without
                // stalling the GPU, overlapping layer `num_pinned + 1` NVMe read with GPU execution!
                let mut prev_cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> = None;
                let mut final_logit_rows = 0usize;

                for l in num_pinned..n_layers {
                    let cb = self.ctx.new_command_buffer();
                    let mut enc = MetalContext::new_concurrent_encoder(&cb);
                    self.encode_layer(
                        &cb,
                        &mut enc,
                        state,
                        l,
                        stage[l & 1].raw(),
                        0,
                        t_len,
                        pos0,
                        tap_out,
                        tree,
                    )?;
                    if l + 1 == n_layers {
                        final_logit_rows =
                            self.encode_final_lm_head(&enc, state, t_len, logits_mode)?;
                    }
                    enc.endEncoding();
                    cb.commit();

                    // Wait for `cb(l - 1)` (which read `stage[(l - 1) & 1] == stage[(l + 1) & 1]`)
                    // before loading layer `l + 1` into that ping-pong slot while GPU executes `cb(l)`!
                    if let Some(pcb) = prev_cb.take() {
                        pcb.waitUntilCompleted();
                        if let Some(err) = pcb.error() {
                            bail!(
                                "Metal command buffer failed at streamed layer {}: {}",
                                l - 1,
                                err.localizedDescription()
                            );
                        }
                    }

                    if l + 1 < n_layers {
                        let next_lay = &self.layer_layouts[l + 1];
                        let dst = stage[(l + 1) & 1].as_mut_slice::<u8>(next_lay.span_bytes);
                        self.ssd
                            .pread_span_parallel(next_lay.file_offset, dst, io_pool)?;
                    }

                    prev_cb = Some(cb);
                }

                if let Some(last_cb) = prev_cb {
                    last_cb.waitUntilCompleted();
                    if let Some(err) = last_cb.error() {
                        bail!(
                            "Metal command buffer failed at final streamed layer: {}",
                            err.localizedDescription()
                        );
                    }
                } else {
                    cb_init.waitUntilCompleted();
                }
                if let Some(err) = cb_init.error() {
                    bail!(
                        "Metal command buffer failed in GlimmerEngine pinned phase: {}",
                        err.localizedDescription()
                    );
                }
                logit_rows = final_logit_rows;
            }
        }

        state.seq_pos = pos0 + t_len;
        let argmax_ids = if logit_rows > 0 {
            state.scratch.argmax_out.as_slice::<u32>(logit_rows).to_vec()
        } else {
            Vec::new()
        };

        Ok(GlimmerForwardOutput {
            argmax_ids,
            logit_rows,
        })
    }

    /// Compact non-sequential winning tree KV slots `[pos0 + win_path[d]] -> [pos0 + d]` across
    /// all 52 layers concurrently (plus `taps_verify` rows via blit) in one GPU command buffer.
    /// Zero-cost no-op when `win_path == [0, 1, ..., keep - 1]`.
    pub fn compact_kv_tree(
        &self,
        state: &GlimmerState,
        pos0: usize,
        win_path: &[u8],
        taps_buf: Option<&MtlBuffer>,
    ) -> Result<()> {
        if win_path
            .iter()
            .enumerate()
            .all(|(d, &node)| (node as usize) == d)
        {
            return Ok(());
        }
        let keep = win_path.len();
        let win_nodes = pack_u8_16(win_path);
        let pso = self.ctx.pipeline("glimmer_compact_kv_tree")?;
        let cb = self.ctx.new_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);
        for kv in &state.kv_layers {
            let cp = GlimmerCompactKvTreeParams {
                pos0: pos0 as u32,
                k_cap: kv.k_cap as u32,
                window: kv.window,
                num_kv_heads: self.hp.n_kv_heads as u32,
                keep: keep as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
                win_nodes,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso,
                &[
                    (kv.k_q.raw(), 0),
                    (kv.k_s.raw(), 0),
                    (kv.v_q.raw(), 0),
                    (kv.v_s.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&cp))],
                (self.hp.n_kv_heads, 1, 1),
                (32, 1, 1),
            );
        }
        enc.endEncoding();

        if let Some(tbuf) = taps_buf {
            let tap_row_bytes = 5 * self.hp.hidden * 2;
            let blit = cb
                .blitCommandEncoder()
                .expect("MTLCommandBuffer.blitCommandEncoder() returned nil");
            for (d, &src_node) in win_path.iter().enumerate() {
                let s = src_node as usize;
                if s != d {
                    unsafe {
                        blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                            tbuf.raw(),
                            s * tap_row_bytes,
                            tbuf.raw(),
                            d * tap_row_bytes,
                            tap_row_bytes,
                        );
                    }
                }
            }
            blit.endEncoding();
        }

        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in GlimmerEngine::compact_kv_tree: {}",
                err.localizedDescription()
            );
        }
        Ok(())
    }

    /// Profile per-component cold-DRAM timing for `t_len` tokens (`1`, `8`, `16`, `512`).
    pub fn profile_step(&self, state: &mut GlimmerState, t_len: usize) -> Result<f64> {
        let saved_pos = state.seq_pos;
        let toks = vec![DEFAULT_GLIMMER_BOS_ID; t_len];
        let lmode = if t_len <= GLIMMER_MAX_VERIFY_T {
            LogitsMode::AllTokens
        } else {
            LogitsMode::LastTokenOnly
        };
        let t0 = Instant::now();
        let _ = self.forward_step(state, &toks, lmode, None)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        state.rollback(saved_pos);
        if t_len > GLIMMER_MAX_VERIFY_T {
            state.scratch.reclaim_prefill_scratch(&self.ctx.device, &self.hp)?;
        }
        Ok(ms)
    }
}

// =============================================================================
// DFlash-2 Speculative Drafter for Muse Glimmer (block_size=16, 15 proposals)
// =============================================================================

/// Dynamic 16-row tile vocabulary shortlist for Muse Glimmer (`vocab = 202,048`).
pub struct GlimmerDFlashShortlist {
    pub tile_ids: Vec<u32>,
    tile_ids_buf: MtlBuffer,
    seen_bits: Vec<u64>,
    base_tiles: usize,
    max_tile_id: u32,
    valid_vocab: usize,
    dirty: bool,
}

impl GlimmerDFlashShortlist {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, valid_vocab: usize) -> Result<Self> {
        let env_tiles = std::env::var("PUPS_DFLASH_SHORTLIST_TILES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let max_tile_id = valid_vocab.div_ceil(16);
        let base_tiles = resolve_shortlist_base_tiles(env_tiles, max_tile_id);
        Self::with_base_tiles(device, valid_vocab, base_tiles)
    }

    pub fn with_base_tiles(
        device: &ProtocolObject<dyn MTLDevice>,
        valid_vocab: usize,
        base_tiles: usize,
    ) -> Result<Self> {
        let max_tile_id = valid_vocab.div_ceil(16) as u32;
        let base_tiles = resolve_shortlist_base_tiles(Some(base_tiles), max_tile_id as usize);
        let bit_words = (max_tile_id as usize).div_ceil(64).max(1);
        let tile_ids_buf = MtlBuffer::alloc(device, GLIMMER_SHORTLIST_MAX_TILES * 4)?;
        let mut sl = Self {
            tile_ids: Vec::with_capacity(GLIMMER_SHORTLIST_MAX_TILES),
            tile_ids_buf,
            seen_bits: vec![0u64; bit_words],
            base_tiles,
            max_tile_id,
            valid_vocab,
            dirty: true,
        };
        sl.populate_defaults();
        sl.sync();
        Ok(sl)
    }

    fn populate_defaults(&mut self) {
        self.tile_ids.clear();
        self.seen_bits.fill(0);

        let base_end = (self.base_tiles as u32).min(self.max_tile_id);
        for t in 0..base_end {
            self.mark_bit(t);
            self.tile_ids.push(t);
        }

        let mut specials: Vec<u32> = GLIMMER_MANDATORY_SPECIAL_TOKENS
            .iter()
            .map(|&tok| tok / 16)
            .collect();
        specials.sort_unstable();
        specials.dedup();
        for tile in specials {
            if tile < self.max_tile_id
                && !self.is_seen(tile)
                && self.tile_ids.len() < GLIMMER_SHORTLIST_MAX_TILES
            {
                self.mark_bit(tile);
                self.tile_ids.push(tile);
            }
        }
        self.tile_ids.sort_unstable();
        self.dirty = true;
    }

    #[inline]
    fn is_seen(&self, tile: u32) -> bool {
        let idx = (tile as usize) >> 6;
        let bit = 1u64 << (tile & 63);
        (self.seen_bits[idx] & bit) != 0
    }

    #[inline]
    fn mark_bit(&mut self, tile: u32) {
        let idx = (tile as usize) >> 6;
        let bit = 1u64 << (tile & 63);
        self.seen_bits[idx] |= bit;
    }

    pub fn reset(&mut self) {
        self.populate_defaults();
    }

    pub fn observe_tokens(&mut self, ids: &[u32]) {
        let mut added = false;
        for &tok in ids {
            if (tok as usize) >= self.valid_vocab {
                continue;
            }
            let tile = tok / 16;
            if tile >= self.max_tile_id {
                continue;
            }
            if !self.is_seen(tile) && self.tile_ids.len() < GLIMMER_SHORTLIST_MAX_TILES {
                self.mark_bit(tile);
                self.tile_ids.push(tile);
                added = true;
            }
        }
        if added {
            self.tile_ids.sort_unstable();
            self.dirty = true;
        }
    }

    pub fn sync(&mut self) {
        if !self.dirty {
            return;
        }
        let n = self.tile_ids.len();
        if n > 0 {
            self.tile_ids_buf
                .as_mut_slice::<u32>(n)
                .copy_from_slice(&self.tile_ids);
        }
        self.dirty = false;
    }

    #[inline]
    pub fn num_tiles(&self) -> usize {
        self.tile_ids.len()
    }

    #[inline]
    pub fn buffer(&self) -> &MtlBuffer {
        &self.tile_ids_buf
    }
}

/// Bounded 2-way set-associative CPU BF16 cache (`4,096` rows × `256` BF16 = `2.0 MiB` per table).
struct Bf16RowCache {
    rank: usize,
    tags: Vec<u32>,
    victim: Vec<u8>,
    data: Vec<u16>,
    hits: u64,
    misses: u64,
}

impl Bf16RowCache {
    fn new(rank: usize) -> Self {
        let slots = SELECTOR_CACHE_SETS * SELECTOR_CACHE_WAYS;
        Self {
            rank,
            tags: vec![EMPTY_CACHE_TAG; slots],
            victim: vec![0u8; SELECTOR_CACHE_SETS],
            data: vec![0u16; slots * rank],
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn contains(&self, tok: u32) -> bool {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        self.tags[base] == tok || self.tags[base + 1] == tok
    }

    #[inline]
    fn get(&mut self, tok: u32) -> Option<&[u16]> {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        if self.tags[base] == tok {
            self.victim[set] = 1;
            self.hits += 1;
            let off = base * self.rank;
            return Some(&self.data[off..off + self.rank]);
        }
        if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            self.hits += 1;
            let off = (base + 1) * self.rank;
            return Some(&self.data[off..off + self.rank]);
        }
        self.misses += 1;
        None
    }

    #[inline]
    fn insert(&mut self, tok: u32, row: &[u16]) {
        let set = (tok as usize) & (SELECTOR_CACHE_SETS - 1);
        let base = set * SELECTOR_CACHE_WAYS;
        let slot = if self.tags[base] == tok {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == tok {
            self.victim[set] = 0;
            base + 1
        } else if self.tags[base] == EMPTY_CACHE_TAG {
            self.victim[set] = 1;
            base
        } else if self.tags[base + 1] == EMPTY_CACHE_TAG {
            self.victim[set] = 0;
            base + 1
        } else {
            let w = self.victim[set] as usize;
            self.victim[set] = (w ^ 1) as u8;
            base + w
        };
        self.tags[slot] = tok;
        let off = slot * self.rank;
        self.data[off..off + self.rank].copy_from_slice(&row[..self.rank]);
    }

    fn byte_size(&self) -> usize {
        self.tags.len() * 4 + self.victim.len() + self.data.len() * 2
    }
}

/// SSD-streamed BF16 `selector_predecessor` / `selector_successor` reader + bounded 4 MiB CPU cache
/// (saves `206.9 MB` of Metal RAM while running the `15 x 16 x 256` lattice walk in `< 0.1 ms`).
struct GlimmerSsdSelector {
    ssd: GgufSsdReader,
    pred_tensor: GgufTensorInfo,
    succ_tensor: GgufTensorInfo,
    rank: usize,
    vocab_size: usize,
    pred_cache: Bf16RowCache,
    succ_cache: Bf16RowCache,
}

impl GlimmerSsdSelector {
    fn open(gguf: &GgufFile) -> Result<Self> {
        let pred_tensor = gguf.tensor("selector_predecessor.weight")?.clone();
        let succ_tensor = gguf.tensor("selector_successor.weight")?.clone();
        if pred_tensor.dtype != GgmlType::BF16 || succ_tensor.dtype != GgmlType::BF16 {
            bail!(
                "Expected BF16 selector tables, got {:?} / {:?}",
                pred_tensor.dtype,
                succ_tensor.dtype
            );
        }
        let rank = pred_tensor.n_cols();
        let vocab_size = pred_tensor.n_rows();
        if rank == 0 || rank > SELECTOR_MAX_RANK || succ_tensor.n_cols() != rank {
            bail!(
                "Unsupported Glimmer DFlash selector rank: pred={:?}, succ={:?}",
                pred_tensor.dims,
                succ_tensor.dims
            );
        }
        let ssd = GgufSsdReader::open(gguf)?;
        Ok(Self {
            ssd,
            pred_tensor,
            succ_tensor,
            rank,
            vocab_size,
            pred_cache: Bf16RowCache::new(rank),
            succ_cache: Bf16RowCache::new(rank),
        })
    }

    #[inline]
    fn clamp_tok(&self, tok: u32) -> u32 {
        if (tok as usize) < self.vocab_size {
            tok
        } else {
            0
        }
    }

    fn prefetch_succ_misses(&mut self, cand_ids: &[u32]) -> Result<()> {
        let mut missing = Vec::new();
        for &raw_id in cand_ids {
            let sid = self.clamp_tok(raw_id);
            if !self.succ_cache.contains(sid) {
                missing.push(sid);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();
        self.succ_cache.misses += missing.len() as u64;

        let rank = self.rank;
        let mut fetched_f32 = vec![0.0f32; missing.len() * rank];
        self.ssd
            .read_bf16_rows_f32(&self.succ_tensor, &missing, &mut fetched_f32)?;
        let mut row_bf16 = [0u16; SELECTOR_MAX_RANK];
        for (i, &sid) in missing.iter().enumerate() {
            let src = &fetched_f32[i * rank..(i + 1) * rank];
            for r in 0..rank {
                row_bf16[r] = f32_to_bf16_rne(src[r]);
            }
            self.succ_cache.insert(sid, &row_bf16[..rank]);
        }
        Ok(())
    }

    fn lattice_walk_cpu(
        &mut self,
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
    ) -> Result<(
        [u32; GLIMMER_DFLASH_NUM_PROPOSALS],
        [[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    )> {
        let total = GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK;
        self.prefetch_succ_misses(&cand_ids[..total])?;

        let rank = self.rank;
        let safe_anchor = self.clamp_tok(anchor_id);
        let pred_tensor = self.pred_tensor.clone();
        let succ_tensor = self.succ_tensor.clone();
        let vocab_size = self.vocab_size;

        let ssd = &self.ssd;
        let pred_cache = &mut self.pred_cache;
        let succ_cache = &mut self.succ_cache;

        let clamp = |t: u32| if (t as usize) < vocab_size { t } else { 0 };

        let (chosen, scores_flat) = lattice_walk_with_scores_from_rows(
            GLIMMER_DFLASH_NUM_PROPOSALS,
            GLIMMER_DFLASH_TOPK,
            rank,
            safe_anchor,
            cand_ids,
            cand_logits,
            h_proj_bf16,
            |pid, dst| {
                let pid = clamp(pid);
                if let Some(hit) = pred_cache.get(pid) {
                    dst.copy_from_slice(hit);
                    return Ok(());
                }
                let row_bytes = rank * 2;
                let off = ssd.data_start() + pred_tensor.offset + (pid as u64) * (row_bytes as u64);
                ssd.pread_exact_at(off, bytemuck::cast_slice_mut(dst))?;
                pred_cache.insert(pid, dst);
                Ok(())
            },
            |sid, dst| {
                let sid = clamp(sid);
                if let Some(hit) = succ_cache.get(sid) {
                    dst.copy_from_slice(hit);
                    return Ok(());
                }
                let row_bytes = rank * 2;
                let off = ssd.data_start() + succ_tensor.offset + (sid as u64) * (row_bytes as u64);
                ssd.pread_exact_at(off, bytemuck::cast_slice_mut(dst))?;
                succ_cache.insert(sid, dst);
                Ok(())
            },
        )?;

        let mut out = [0u32; GLIMMER_DFLASH_NUM_PROPOSALS];
        out.copy_from_slice(&chosen);
        let mut slot_scores = [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        for s in 0..GLIMMER_DFLASH_NUM_PROPOSALS {
            slot_scores[s].copy_from_slice(
                &scores_flat[s * GLIMMER_DFLASH_TOPK..(s + 1) * GLIMMER_DFLASH_TOPK],
            );
        }
        Ok((out, slot_scores))
    }

    /// Build a best-first `nanoattention`-style DFlash-2 speculative draft tree (`<= max_nodes`,
    /// `<= max_depth`) directly from the `[15, 16]` candidate lattice and bilinear selector tables.
    ///
    /// Every node expansion computes the exact bilinear selector score conditioned on its parent
    /// token (using our already-warm `pred_cache`/`succ_cache`, `< 25 us` on CPU), converts to
    /// calibrated probabilities via `prob_scale`, and expands the highest cumulative-probability
    /// candidate next. Any prefix `0..m` is topologically valid (`parents[i] < i`) and maximizes
    /// expected accepted tokens under a fixed verify budget `m`.
    #[allow(clippy::too_many_arguments)]
    fn build_draft_tree_cpu(
        &mut self,
        cand_ids: &[u32],
        cand_logits: &[f32],
        h_proj_bf16: &[u16],
        anchor_id: u32,
        prob_scale: f32,
        max_depth: usize,
        max_nodes: usize,
    ) -> Result<GlimmerDraftTree> {
        let max_nodes = max_nodes.clamp(1, GLIMMER_MAX_VERIFY_T);
        let max_depth = max_depth.min(GLIMMER_DFLASH_NUM_PROPOSALS);
        let mut tree = GlimmerDraftTree {
            tokens: Vec::with_capacity(max_nodes),
            parents: Vec::with_capacity(max_nodes),
            depths: Vec::with_capacity(max_nodes),
            cum_probs: Vec::with_capacity(max_nodes),
            step_probs: Vec::with_capacity(max_nodes),
        };
        tree.tokens.push(anchor_id);
        tree.parents.push(-1);
        tree.depths.push(0);
        tree.cum_probs.push(1.0);
        tree.step_probs.push(1.0);
        if max_nodes <= 1 || max_depth == 0 {
            return Ok(tree);
        }

        let rank = self.rank;
        let vocab_size = self.vocab_size;
        let ssd = &self.ssd;
        let pred_tensor = &self.pred_tensor;
        let succ_tensor = &self.succ_tensor;
        let pred_cache = &mut self.pred_cache;
        let succ_cache = &mut self.succ_cache;

        #[inline]
        fn bf16_to_f32_local(bits: u16) -> f32 {
            f32::from_bits((bits as u32) << 16)
        }

        let mut pred_row = vec![0u16; rank];
        let mut succ_row = vec![0u16; rank];
        let mut ph = vec![0.0f32; rank];

        struct FrontierItem {
            cum_p: f32,
            step_p: f32,
            parent: u8,
            depth: u8,
            tok: u32,
            on_spine: bool,
        }
        let mut frontier: Vec<FrontierItem> = Vec::with_capacity(max_nodes * 3);

        let mut expand_node = |node_idx: usize,
                               node_tok: u32,
                               node_depth: usize,
                               node_cum_p: f32,
                               node_on_spine: bool,
                               frontier: &mut Vec<FrontierItem>|
         -> Result<()> {
            if !node_on_spine || node_depth >= max_depth {
                return Ok(());
            }
            let s = node_depth;
            let pid = if (node_tok as usize) < vocab_size {
                node_tok
            } else {
                0
            };
            if let Some(hit) = pred_cache.get(pid) {
                pred_row.copy_from_slice(hit);
            } else {
                let row_bytes = rank * 2;
                let off =
                    ssd.data_start() + pred_tensor.offset + (pid as u64) * (row_bytes as u64);
                ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut pred_row))?;
                pred_cache.insert(pid, &pred_row);
            }

            let h_off = s * rank;
            for r in 0..rank {
                ph[r] = bf16_to_f32_local(pred_row[r]) * bf16_to_f32_local(h_proj_bf16[h_off + r]);
            }

            let c_base = s * GLIMMER_DFLASH_TOPK;
            let mut scores = [f32::NEG_INFINITY; GLIMMER_DFLASH_TOPK];
            let mut max_sc = f32::NEG_INFINITY;
            for c in 0..GLIMMER_DFLASH_TOPK {
                let cid = cand_ids[c_base + c];
                let sid = if (cid as usize) < vocab_size { cid } else { 0 };
                if let Some(hit) = succ_cache.get(sid) {
                    succ_row.copy_from_slice(hit);
                } else {
                    let row_bytes = rank * 2;
                    let off = ssd.data_start()
                        + succ_tensor.offset
                        + (sid as u64) * (row_bytes as u64);
                    ssd.pread_exact_at(off, bytemuck::cast_slice_mut(&mut succ_row))?;
                    succ_cache.insert(sid, &succ_row);
                }
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot = ph[r].mul_add(bf16_to_f32_local(succ_row[r]), dot);
                }
                let raw = cand_logits[c_base + c] + dot;
                let scaled = if raw.is_finite() {
                    raw * prob_scale
                } else {
                    f32::NEG_INFINITY
                };
                scores[c] = scaled;
                if scaled > max_sc {
                    max_sc = scaled;
                }
            }
            if !max_sc.is_finite() {
                return Ok(());
            }

            let mut probs = [0.0f32; GLIMMER_DFLASH_TOPK];
            let mut sum = 0.0f64;
            for c in 0..GLIMMER_DFLASH_TOPK {
                if scores[c].is_finite() {
                    let e = ((scores[c] - max_sc) as f64).exp();
                    probs[c] = e as f32;
                    sum += e;
                }
            }
            if sum <= 0.0 || !sum.is_finite() {
                return Ok(());
            }
            let inv = (1.0 / sum) as f32;
            for p in &mut probs {
                *p *= inv;
            }

            // Spine-first hybrid branching (`nanoattention`):
            // - Always push top-1 (preserves the full primary lattice chain on confident math/code!).
            // - Only branch a rank-2 alternative at shallow uncertain slots (`depth <= 1`, `p_top1 < 0.68`,
            //   `p_rank2 >= 0.22`) so we never steal depth budget from high-acceptance 10-15 token runs.
            let mut order: [usize; GLIMMER_DFLASH_TOPK] = core::array::from_fn(|i| i);
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            let p_top1 = probs[order[0]];
            let allow_second = max_nodes >= 8 && node_depth <= 1 && p_top1 < 0.68;
            let mut added = 0usize;
            for &c in &order {
                let p = probs[c];
                if added > 0 && (!allow_second || p < 0.22) {
                    break;
                }
                let tok = cand_ids[c_base + c];
                if frontier
                    .iter()
                    .any(|it| it.parent == node_idx as u8 && it.tok == tok)
                {
                    continue;
                }
                frontier.push(FrontierItem {
                    cum_p: node_cum_p * p,
                    step_p: p,
                    parent: node_idx as u8,
                    depth: (node_depth + 1) as u8,
                    tok,
                    on_spine: added == 0,
                });
                added += 1;
                if added >= 2 {
                    break;
                }
            }
            Ok(())
        };

        expand_node(0, anchor_id, 0, 1.0, true, &mut frontier)?;

        while tree.len() < max_nodes && !frontier.is_empty() {
            let mut best_idx = 0usize;
            for i in 1..frontier.len() {
                // Prioritize continuing the primary spine whenever `cum_p` is comparable so
                // off-spine leaf hedges never truncate deep 10-15 token chains!
                let key = |it: &FrontierItem| if it.on_spine { it.cum_p * 1.15 } else { it.cum_p };
                if key(&frontier[i]) > key(&frontier[best_idx]) {
                    best_idx = i;
                }
            }
            let item = frontier.swap_remove(best_idx);
            let new_idx = tree.len();
            tree.tokens.push(item.tok);
            tree.parents.push(item.parent as i32);
            tree.depths.push(item.depth);
            tree.cum_probs.push(item.cum_p);
            tree.step_probs.push(item.step_p);

            if tree.len() < max_nodes && item.on_spine && (item.depth as usize) < max_depth {
                expand_node(
                    new_idx,
                    item.tok,
                    item.depth as usize,
                    item.cum_p,
                    true,
                    &mut frontier,
                )?;
            }
        }

        Ok(tree)
    }

    fn cache_bytes(&self) -> usize {
        self.pred_cache.byte_size() + self.succ_cache.byte_size()
    }
}

#[derive(Clone, Copy)]
struct GlimmerDFlashLayerOffsets {
    attn_norm: usize,
    attn_conv_base_s0: usize,
    attn_conv_base_s1: usize,
    attn_conv_proj: usize,
    attn_q: usize,
    attn_k: usize,
    attn_v: usize,
    attn_q_norm: usize,
    attn_k_norm: usize,
    attn_output: usize,
    ffn_norm: usize,
    ffn_conv_base_s0: usize,
    ffn_conv_base_s1: usize,
    ffn_conv_proj: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
}

/// Per-session DFlash-2 circular context KV ring (`[8, 2032, 128]` BF16 × 5 layers) +
/// pre-allocated GPU scratch buffers for zero-allocation block drafting.
pub struct GlimmerDFlashRingState {
    pub ring_k: [MtlBuffer; GLIMMER_DFLASH_LAYERS],
    pub ring_v: [MtlBuffer; GLIMMER_DFLASH_LAYERS],
    pub ring_cap: usize,
    pub ctx_len: usize,
    pub write_head: usize,
    pub seq_pos: usize,
    pub max_chunk: usize,

    // Block drafting scratch (`L = 16`)
    hidden: MtlBuffer,
    x_norm: MtlBuffer,
    conv_proj: MtlBuffer,
    conv_out: MtlBuffer,
    q_in: MtlBuffer,
    k_in: MtlBuffer,
    v_in: MtlBuffer,
    q_rot: MtlBuffer,
    blk_k: MtlBuffer,
    blk_v: MtlBuffer,
    attn_out: MtlBuffer,
    part_o: MtlBuffer,
    part_m: MtlBuffer,
    part_l: MtlBuffer,
    mlp_gate: MtlBuffer,
    mlp_up: MtlBuffer,
    mlp_mid: MtlBuffer,
    mlp_out: MtlBuffer,

    // Context append scratch (`ctx_k` / `ctx_v` hold all 5 layers concurrently!)
    ctx_h: MtlBuffer,
    ctx_h_norm: MtlBuffer,
    ctx_k: MtlBuffer,
    ctx_v: MtlBuffer,

    // Cached decoded BF16 embedding row for constant `mask_token_id`
    mask_embed_bf16: Option<Vec<u16>>,

    // Full-vocab (15 * vocab_size * 4 = 12.1 MB) or shortlist (15 * 65536 * 4 = 3.9 MB) LM head logits
    draft_logits: MtlBuffer,
    pub cand_ids: MtlBuffer,
    pub cand_logits: MtlBuffer,
    h_proj: MtlBuffer,
    pub last_slot_scores: [[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
}

impl GlimmerDFlashRingState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        drafter: &GlimmerDFlashDrafter,
        max_chunk: usize,
    ) -> Result<Self> {
        let max_chunk = max_chunk.max(16);
        let ring_cap = drafter.ring_cap;
        let n_kv = drafter.n_kv_heads;
        let n_q = drafter.n_heads;
        let d = drafter.head_dim;
        let h = drafter.hidden;
        let inter = drafter.inter;
        let blk = drafter.block_size;
        let props = drafter.num_proposals;
        let conv_proj_dim = 2 * drafter.conv_taps * drafter.conv_groups;

        let ring_bytes = n_kv * ring_cap * d * 2;
        let mut rk_vec = Vec::with_capacity(GLIMMER_DFLASH_LAYERS);
        let mut rv_vec = Vec::with_capacity(GLIMMER_DFLASH_LAYERS);
        for _ in 0..GLIMMER_DFLASH_LAYERS {
            rk_vec.push(MtlBuffer::alloc(device, ring_bytes)?);
            rv_vec.push(MtlBuffer::alloc(device, ring_bytes)?);
        }
        let ring_k: [MtlBuffer; GLIMMER_DFLASH_LAYERS] = rk_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize Glimmer DFlash ring_k"))?;
        let ring_v: [MtlBuffer; GLIMMER_DFLASH_LAYERS] = rv_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize Glimmer DFlash ring_v"))?;

        let draft_logits_cols = if drafter.use_shortlist {
            GLIMMER_SHORTLIST_MAX_TILES * 16
        } else {
            drafter.vocab_size
        };

        Ok(Self {
            ring_k,
            ring_v,
            ring_cap,
            ctx_len: 0,
            write_head: 0,
            seq_pos: 0,
            max_chunk,

            hidden: MtlBuffer::alloc(device, blk * h * 2)?,
            x_norm: MtlBuffer::alloc(device, blk * h * 2)?,
            conv_proj: MtlBuffer::alloc(device, blk * conv_proj_dim * 2)?,
            conv_out: MtlBuffer::alloc(device, blk * h * 2)?,
            q_in: MtlBuffer::alloc(device, blk * n_q * d * 2)?,
            k_in: MtlBuffer::alloc(device, blk * n_kv * d * 2)?,
            v_in: MtlBuffer::alloc(device, blk * n_kv * d * 2)?,
            q_rot: MtlBuffer::alloc(device, n_q * blk * d * 2)?,
            blk_k: MtlBuffer::alloc(device, n_kv * blk * d * 2)?,
            blk_v: MtlBuffer::alloc(device, n_kv * blk * d * 2)?,
            attn_out: MtlBuffer::alloc(device, blk * n_q * d * 2)?,
            part_o: MtlBuffer::alloc(
                device,
                n_q * blk * GLIMMER_DFLASH_MAX_SPLITS * d * 4,
            )?,
            part_m: MtlBuffer::alloc(device, n_q * blk * GLIMMER_DFLASH_MAX_SPLITS * 4)?,
            part_l: MtlBuffer::alloc(device, n_q * blk * GLIMMER_DFLASH_MAX_SPLITS * 4)?,
            mlp_gate: MtlBuffer::alloc(device, blk * inter * 2)?,
            mlp_up: MtlBuffer::alloc(device, blk * inter * 2)?,
            mlp_mid: MtlBuffer::alloc(device, blk * inter * 2)?,
            mlp_out: MtlBuffer::alloc(device, blk * h * 2)?,

            ctx_h: MtlBuffer::alloc(device, max_chunk * h * 2)?,
            ctx_h_norm: MtlBuffer::alloc(device, max_chunk * h * 2)?,
            ctx_k: MtlBuffer::alloc(device, GLIMMER_DFLASH_LAYERS * max_chunk * n_kv * d * 2)?,
            ctx_v: MtlBuffer::alloc(device, GLIMMER_DFLASH_LAYERS * max_chunk * n_kv * d * 2)?,

            mask_embed_bf16: None,

            draft_logits: MtlBuffer::alloc(device, props * draft_logits_cols * 4)?,
            cand_ids: MtlBuffer::alloc(device, props * GLIMMER_DFLASH_TOPK * 4)?,
            cand_logits: MtlBuffer::alloc(device, props * GLIMMER_DFLASH_TOPK * 4)?,
            h_proj: MtlBuffer::alloc(device, props * drafter.selector_rank * 2)?,
            last_slot_scores: [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.write_head = 0;
        self.seq_pos = 0;
    }

    /// Advance sequence position for prefill chunks strictly before the final `ring_cap`
    /// (`2,032`) tokens, eliding target hidden taps and drafter K/V projections that would be
    /// overwritten in the circular ring before prefill completes (`nanoattention` optimization).
    pub fn advance_skipped_prefix(&mut self, n_toks: usize) {
        self.seq_pos += n_toks;
    }

    /// O(1) rollback of the DFlash-2 circular context ring when the sequence has not wrapped
    /// (`self.seq_pos <= self.ring_cap` and `new_pos <= self.seq_pos`), enabling instant
    /// partial-prefix reuse under `--dflash` without re-prefilling the shared prompt!
    pub fn rollback(&mut self, new_pos: usize) -> bool {
        if self.seq_pos <= self.ring_cap && new_pos <= self.seq_pos {
            self.seq_pos = new_pos;
            self.ctx_len = new_pos;
            self.write_head = new_pos % self.ring_cap;
            true
        } else {
            false
        }
    }

    pub fn resident_bytes(&self) -> usize {
        let rings: usize = self
            .ring_k
            .iter()
            .chain(self.ring_v.iter())
            .map(|b| b.len())
            .sum();
        rings
            + self.hidden.len()
            + self.x_norm.len()
            + self.conv_proj.len()
            + self.conv_out.len()
            + self.q_in.len()
            + self.k_in.len()
            + self.v_in.len()
            + self.q_rot.len()
            + self.blk_k.len()
            + self.blk_v.len()
            + self.attn_out.len()
            + self.part_o.len()
            + self.part_m.len()
            + self.part_l.len()
            + self.mlp_gate.len()
            + self.mlp_up.len()
            + self.mlp_mid.len()
            + self.mlp_out.len()
            + self.ctx_h.len()
            + self.ctx_h_norm.len()
            + self.ctx_k.len()
            + self.ctx_v.len()
            + self.draft_logits.len()
            + self.cand_ids.len()
            + self.cand_logits.len()
            + self.h_proj.len()
    }
}

/// Complete native Rust + Metal 3.1 DFlash-2 drafter for Muse Glimmer 1.5-30B.
pub struct GlimmerDFlashDrafter {
    selector_hidden: MappedMetalSlice,
    body: MappedMetalSlice,
    ssd_selector: Mutex<GlimmerSsdSelector>,

    pub hidden: usize,
    pub inter: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub fc_in_dim: usize,
    pub block_size: usize,
    pub num_proposals: usize,
    pub ring_cap: usize,
    pub mask_token_id: u32,
    pub target_layers: [usize; 5],
    pub is_causal: bool,
    pub rope_is_neox: bool,
    pub apply_embd_norm: bool,
    pub rms_eps: f32,
    pub neg_log2_step: f32,
    pub attn_scale: f32,
    pub conv_taps: usize,
    pub conv_group_size: usize,
    pub conv_groups: usize,
    pub selector_rank: usize,
    pub vocab_size: usize,
    /// When `false` (default), DFlash-2 runs `q4k_lm_head_batch` over all `202,048` vocab rows.
    /// Set `GLIMMER_DFLASH_SHORTLIST=1` to fall back to the 49k-tile shortlist LM head.
    pub use_shortlist: bool,
    /// When `true` (`GLIMMER_DFLASH_APPLY_TARGET_SCALE=1`), `cand_logits` already carry target
    /// `logit_scale` and `softcap`; default `false` keeps raw unscaled logits for the selector.
    pub apply_target_scale: bool,

    fc_off: usize,
    enc_norm_off: usize,
    output_norm_off: usize,
    layers: [GlimmerDFlashLayerOffsets; GLIMMER_DFLASH_LAYERS],
}

impl GlimmerDFlashDrafter {
    /// Load `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, zero-copy mapping only active weights
    /// (`selector_hidden` + `fc..output_norm`) while SSD-streaming `selector_predecessor` and
    /// `selector_successor` (`-206.9 MB` RAM!).
    pub fn load(
        dflash_path: &Path,
        device: &ProtocolObject<dyn MTLDevice>,
        target_vocab_size: usize,
    ) -> Result<Self> {
        let gguf = GgufFile::open(dflash_path)?;

        let n_layers = gguf.get_u32("dflash.block_count").unwrap_or(5) as usize;
        if n_layers != GLIMMER_DFLASH_LAYERS {
            bail!(
                "Expected {GLIMMER_DFLASH_LAYERS} DFlash-2 layers, got {n_layers} in '{}'",
                dflash_path.display()
            );
        }
        let hidden = gguf.get_u32("dflash.embedding_length").unwrap_or(6656) as usize;
        let inter = gguf
            .get_u32("dflash.feed_forward_length")
            .unwrap_or(19_968) as usize;
        let n_heads = gguf
            .get_u32("dflash.attention.head_count")
            .unwrap_or(32) as usize;
        let n_kv_heads = gguf
            .get_u32("dflash.attention.head_count_kv")
            .unwrap_or(8) as usize;
        let head_dim = gguf
            .get_u32("dflash.attention.key_length")
            .unwrap_or(128) as usize;
        let block_size = gguf.get_u32("dflash.block_size").unwrap_or(16) as usize;
        if block_size != GLIMMER_DFLASH_BLOCK_SIZE {
            bail!(
                "Expected DFlash-2 block_size={GLIMMER_DFLASH_BLOCK_SIZE}, got {block_size}"
            );
        }
        let sliding_window = gguf
            .get_u32("dflash.attention.sliding_window")
            .unwrap_or(2048) as usize;
        let ring_cap = sliding_window.saturating_sub(block_size).max(block_size);
        let is_causal = gguf.get_bool("dflash.attention.causal").unwrap_or(false);
        let rms_eps = gguf
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(GLIMMER_DEFAULT_RMS_EPS);
        let rope_theta = gguf
            .get_f32("dflash.rope.freq_base")
            .map(|v| v as f64)
            .unwrap_or(GLIMMER_DEFAULT_ROPE_THETA);
        let neg_log2_step = -(rope_theta.log2() / (head_dim as f64 / 2.0)) as f32;

        let conv_taps = gguf.get_u32("dflash.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = gguf.get_u32("dflash.conv_group_size").unwrap_or(16) as usize;
        let conv_groups = hidden / conv_group_size;
        let selector_rank = gguf.get_u32("dflash.selector_rank").unwrap_or(256) as usize;
        let mask_token_id = gguf
            .get_u32("tokenizer.ggml.mask_token_id")
            .unwrap_or(DEFAULT_GLIMMER_MASK_ID);

        let target_layers = match gguf.get_u32_array("dflash.target_layers") {
            Some(v) if v.len() == 5 => [
                v[0] as usize,
                v[1] as usize,
                v[2] as usize,
                v[3] as usize,
                v[4] as usize,
            ],
            _ => GLIMMER_DEFAULT_TAP_LAYERS,
        };

        // llama.cpp LLM_ARCH_DFLASH uses NeoX split-half RoPE for Muse Glimmer DFlash-2,
        // overridable via GLIMMER_DFLASH_ROPE_NEOX=0|1.
        let rope_is_neox = parse_env_bool("GLIMMER_DFLASH_ROPE_NEOX").unwrap_or(true);
        let apply_embd_norm = parse_env_bool("GLIMMER_DFLASH_EMBD_NORM").unwrap_or(false);
        let use_shortlist = parse_env_bool("GLIMMER_DFLASH_SHORTLIST").unwrap_or(false);
        let apply_target_scale = parse_env_bool("GLIMMER_DFLASH_APPLY_TARGET_SCALE").unwrap_or(false);

        let selector_hidden = gguf.map_tensor_metal("selector_hidden.weight", device)?;
        let ssd_selector = Mutex::new(GlimmerSsdSelector::open(&gguf)?);

        // Compute contiguous body span covering all non-selector tensors (`fc.weight` .. `output_norm.weight`).
        let mut body_spans = Vec::new();
        for name in &gguf.tensor_order {
            if matches!(
                name.as_str(),
                "selector_hidden.weight"
                    | "selector_predecessor.weight"
                    | "selector_successor.weight"
            ) {
                continue;
            }
            let info = gguf.tensor(name)?;
            body_spans.push((info.offset, info.n_bytes));
        }
        let (body_min_off, body_span_bytes) = compute_layer_span(&body_spans)?;
        let body = gguf.map_range_metal(gguf.data_start + body_min_off, body_span_bytes, device)?;

        let rel = |name: &str, expected_dt: GgmlType| -> Result<(usize, &GgufTensorInfo)> {
            let info = gguf.tensor(name)?;
            if info.dtype != expected_dt {
                bail!(
                    "DFlash tensor '{name}' expected {expected_dt:?}, got {:?}",
                    info.dtype
                );
            }
            let off = info
                .offset
                .checked_sub(body_min_off)
                .ok_or_else(|| anyhow!("DFlash tensor '{name}' outside body span"))?
                as usize;
            Ok((off, info))
        };

        let (fc_off, fc_info) = rel("fc.weight", GgmlType::Q4_K)?;
        let fc_in_dim = fc_info.n_cols();
        let (enc_norm_off, _) = rel("enc.output_norm.weight", GgmlType::F32)?;
        let (output_norm_off, _) = rel("output_norm.weight", GgmlType::F32)?;

        let conv_side_stride = conv_taps * hidden * std::mem::size_of::<f32>();
        let mut layer_vec = Vec::with_capacity(GLIMMER_DFLASH_LAYERS);
        for l in 0..GLIMMER_DFLASH_LAYERS {
            let (attn_norm, _) = rel(&format!("blk.{l}.attn_norm.weight"), GgmlType::F32)?;
            let (attn_conv_base_s0, _) = rel(&format!("blk.{l}.attn_conv_base"), GgmlType::F32)?;
            let (attn_conv_proj, _) =
                rel(&format!("blk.{l}.attn_conv_proj.weight"), GgmlType::BF16)?;
            let (attn_q, _) = rel(&format!("blk.{l}.attn_q.weight"), GgmlType::Q4_K)?;
            let (attn_k, _) = rel(&format!("blk.{l}.attn_k.weight"), GgmlType::Q4_K)?;
            let (attn_v, _) = rel(&format!("blk.{l}.attn_v.weight"), GgmlType::Q4_K)?;
            let (attn_q_norm, _) = rel(&format!("blk.{l}.attn_q_norm.weight"), GgmlType::F32)?;
            let (attn_k_norm, _) = rel(&format!("blk.{l}.attn_k_norm.weight"), GgmlType::F32)?;
            let (attn_output, _) = rel(&format!("blk.{l}.attn_output.weight"), GgmlType::Q4_K)?;
            let (ffn_norm, _) = rel(&format!("blk.{l}.ffn_norm.weight"), GgmlType::F32)?;
            let (ffn_conv_base_s0, _) = rel(&format!("blk.{l}.ffn_conv_base"), GgmlType::F32)?;
            let (ffn_conv_proj, _) =
                rel(&format!("blk.{l}.ffn_conv_proj.weight"), GgmlType::BF16)?;
            let (ffn_gate, _) = rel(&format!("blk.{l}.ffn_gate.weight"), GgmlType::Q4_K)?;
            let (ffn_up, _) = rel(&format!("blk.{l}.ffn_up.weight"), GgmlType::Q4_K)?;
            let (ffn_down, _) = rel(&format!("blk.{l}.ffn_down.weight"), GgmlType::Q4_K)?;

            layer_vec.push(GlimmerDFlashLayerOffsets {
                attn_norm,
                attn_conv_base_s0,
                attn_conv_base_s1: attn_conv_base_s0 + conv_side_stride,
                attn_conv_proj,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                ffn_norm,
                ffn_conv_base_s0,
                ffn_conv_base_s1: ffn_conv_base_s0 + conv_side_stride,
                ffn_conv_proj,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let layers: [GlimmerDFlashLayerOffsets; GLIMMER_DFLASH_LAYERS] = layer_vec
            .try_into()
            .map_err(|_| anyhow!("Failed to initialize DFlash layer table"))?;

        Ok(Self {
            selector_hidden,
            body,
            ssd_selector,
            hidden,
            inter,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim: n_heads * head_dim,
            kv_dim: n_kv_heads * head_dim,
            fc_in_dim,
            block_size,
            num_proposals: block_size - 1,
            ring_cap,
            mask_token_id,
            target_layers,
            is_causal,
            rope_is_neox,
            apply_embd_norm,
            rms_eps,
            neg_log2_step,
            attn_scale: 1.0f32 / (head_dim as f32).sqrt(),
            conv_taps,
            conv_group_size,
            conv_groups,
            selector_rank,
            vocab_size: target_vocab_size,
            use_shortlist,
            apply_target_scale,
            fc_off,
            enc_norm_off,
            output_norm_off,
            layers,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let sel_cache = self
            .ssd_selector
            .lock()
            .map(|s| s.cache_bytes())
            .unwrap_or(0);
        self.selector_hidden.byte_len + self.body.byte_len + sel_cache
    }

    #[inline]
    fn body_bind(&self, rel_off: usize) -> (&ProtocolObject<dyn MTLBuffer>, usize) {
        (self.body.buf.raw(), self.body.inner_offset + rel_off)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_q4k_proj(
        &self,
        ctx: &MetalContext,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x_buf: &ProtocolObject<dyn MTLBuffer>,
        x_off: usize,
        w_rel: usize,
        y_buf: &ProtocolObject<dyn MTLBuffer>,
        y_off: usize,
        m: usize,
        n: usize,
        b: usize,
    ) -> Result<()> {
        let p = Q4kGemvParams {
            m: m as u32,
            n: n as u32,
            b: b as u32,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        let (w_raw, w_off) = self.body_bind(w_rel);
        let bufs = [(x_buf, x_off), (w_raw, w_off), (y_buf, y_off)];
        if b == 1 {
            let pso = ctx.pipeline("q4k_gemv_t1")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if b <= 4 {
            let pso = ctx.pipeline("q4k_gemv_t24")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (64, 1, 1),
            );
        } else if b <= 8 {
            let pso = ctx.pipeline("q4k_gemv_smallb_b8")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(16), 1, 1),
                (32, 1, 1),
            );
        } else if b <= 16 {
            let pso = ctx.pipeline("q4k_gemv_smallb")?;
            MetalContext::dispatch_1d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        } else {
            let pso = ctx.pipeline("q4k_gemm_prefill")?;
            MetalContext::dispatch_2d(
                enc,
                pso,
                &bufs,
                &[(3, bytemuck::bytes_of(&p))],
                (m.div_ceil(64), b.div_ceil(32), 1),
                (128, 1, 1),
            );
        }
        Ok(())
    }

    /// Project target hidden taps `[n_tokens, 5 * 6656]` BF16 into all 5 DFlash-2 layers'
    /// circular context KV ring in ONE command buffer.
    pub fn append_context_hidden(
        &self,
        ctx: &MetalContext,
        ring: &mut GlimmerDFlashRingState,
        taps_buf: &MtlBuffer,
        taps_byte_offset: usize,
        n_tokens: usize,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let cb = ctx.new_aux_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        let mut cur_seq_pos = ring.seq_pos;
        let mut cur_write_head = ring.write_head;
        let mut cur_ctx_len = ring.ctx_len;
        let (start_tok, total_to_write) = if n_tokens >= self.ring_cap {
            let skip = n_tokens - self.ring_cap;
            cur_seq_pos += skip;
            cur_write_head = 0;
            cur_ctx_len = 0;
            (skip, self.ring_cap)
        } else {
            (0, n_tokens)
        };

        let pso_rms = ctx.pipeline("glimmer_rmsnorm")?;
        let pso_rope = ctx.pipeline("glimmer_dflash_qk_rope")?;
        let tap_row_bytes = self.fc_in_dim * 2;
        let ctx_kv_layer_stride = ring.max_chunk * self.kv_dim * 2;

        let mut offset_tok = 0usize;
        while offset_tok < total_to_write {
            if offset_tok > 0 {
                MetalContext::barrier_all(&enc);
            }
            let chunk = (total_to_write - offset_tok).min(ring.max_chunk);
            let tap_off = taps_byte_offset + (start_tok + offset_tok) * tap_row_bytes;

            // 1. fc: [chunk, 33280] -> ctx_h [chunk, 6656]
            self.encode_q4k_proj(
                ctx,
                &enc,
                taps_buf.raw(),
                tap_off,
                self.fc_off,
                ring.ctx_h.raw(),
                0,
                self.hidden,
                self.fc_in_dim,
                chunk,
            )?;
            MetalContext::barrier_all(&enc);

            // 2. enc.output_norm: ctx_h -> ctx_h_norm
            let norm_p = GlimmerRmsNormParams {
                t: chunk as u32,
                d: self.hidden as u32,
                has_weight: 1,
                eps: self.rms_eps,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_rms,
                &[
                    (ring.ctx_h.raw(), 0),
                    self.body_bind(self.enc_norm_off),
                    (ring.ctx_h_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (chunk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 3a. CONCURRENT K & V projections across all 5 layers
            for (l, layer) in self.layers.iter().enumerate() {
                let l_off = l * ctx_kv_layer_stride;
                self.encode_q4k_proj(
                    ctx,
                    &enc,
                    ring.ctx_h_norm.raw(),
                    0,
                    layer.attn_k,
                    ring.ctx_k.raw(),
                    l_off,
                    self.kv_dim,
                    self.hidden,
                    chunk,
                )?;
                self.encode_q4k_proj(
                    ctx,
                    &enc,
                    ring.ctx_h_norm.raw(),
                    0,
                    layer.attn_v,
                    ring.ctx_v.raw(),
                    l_off,
                    self.kv_dim,
                    self.hidden,
                    chunk,
                )?;
            }
            MetalContext::barrier_all(&enc);

            // 3b. CONCURRENT K-norm + RoPE + circular ring write across all 5 layers
            let rope_p = GlimmerDFlashRopeParams {
                offset: cur_seq_pos as i32,
                l: chunk as u32,
                capacity: self.ring_cap as u32,
                write_head: cur_write_head as u32,
                mode: 1,
                rope_is_neox: u32::from(self.rope_is_neox),
                q_row_stride: self.q_dim as u32,
                k_row_stride: self.kv_dim as u32,
                v_row_stride: self.kv_dim as u32,
                eps: self.rms_eps,
                neg_log2_step: self.neg_log2_step,
                pad: 0,
            };
            for (l, layer) in self.layers.iter().enumerate() {
                let l_off = l * ctx_kv_layer_stride;
                MetalContext::dispatch_3d(
                    &enc,
                    pso_rope,
                    &[
                        (ring.q_in.raw(), 0), // unused in mode=1
                        (ring.ctx_k.raw(), l_off),
                        (ring.ctx_v.raw(), l_off),
                        self.body_bind(layer.attn_q_norm), // unused in mode=1
                        self.body_bind(layer.attn_k_norm),
                        (ring.q_rot.raw(), 0), // unused in mode=1
                        (ring.ring_k[l].raw(), 0),
                        (ring.ring_v[l].raw(), 0),
                    ],
                    &[(8, bytemuck::bytes_of(&rope_p))],
                    (1, 2 * self.n_kv_heads, chunk),
                    (32, 1, 1),
                );
            }

            cur_seq_pos += chunk;
            cur_write_head = (cur_write_head + chunk) % self.ring_cap;
            cur_ctx_len = (cur_ctx_len + chunk).min(self.ring_cap);
            offset_tok += chunk;
        }

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in GlimmerDFlashDrafter::append_context_hidden: {}",
                err.localizedDescription()
            );
        }

        ring.seq_pos = cur_seq_pos;
        ring.write_head = cur_write_head;
        ring.ctx_len = cur_ctx_len;
        Ok(())
    }

    /// Run one full 5-layer DFlash-2 block forward pass + target shortlist LM head +
    /// top-16 & selector_hidden_proj (concurrent) + CPU SSD-streamed bilinear lattice walk,
    /// returning `[u32; 15]` proposed draft tokens.
    pub fn propose_block(
        &self,
        target: &GlimmerEngine,
        ring: &mut GlimmerDFlashRingState,
        shortlist: &mut GlimmerDFlashShortlist,
        anchor_tok: u32,
    ) -> Result<[u32; GLIMMER_DFLASH_NUM_PROPOSALS]> {
        let m_active = if self.use_shortlist {
            shortlist.sync();
            let m = shortlist.num_tiles();
            if m == 0 {
                bail!("GlimmerDFlashShortlist has 0 active tiles");
            }
            m
        } else {
            0
        };

        let safe_anchor = if (anchor_tok as usize) < self.vocab_size {
            anchor_tok
        } else {
            0
        };

        // 1. Gather [anchor_tok, mask_token_id x 15] -> ring.hidden [16, 6656] BF16 (1 lookup + 15 memcpy!)
        if ring.mask_embed_bf16.is_none() {
            let mut mask_row = vec![0u16; self.hidden];
            target.gather_embeddings_bf16(&[self.mask_token_id], &mut mask_row)?;
            ring.mask_embed_bf16 = Some(mask_row);
        }
        {
            let dst = ring
                .hidden
                .as_mut_slice::<u16>(self.block_size * self.hidden);
            target.gather_embeddings_bf16(&[safe_anchor], &mut dst[..self.hidden])?;
            let mask_row = ring.mask_embed_bf16.as_ref().unwrap();
            for slot in dst[self.hidden..].chunks_exact_mut(self.hidden) {
                slot.copy_from_slice(mask_row);
            }
        }

        let ctx = &target.ctx;
        let cb = ctx.new_aux_command_buffer();
        let enc = MetalContext::new_concurrent_encoder(&cb);

        let pso_rms = ctx.pipeline("glimmer_rmsnorm")?;
        let pso_bf16 = ctx.pipeline("glimmer_dflash_bf16_matmul_mma")?;
        let pso_conv = ctx.pipeline("glimmer_dflash_conv")?;
        let pso_rope = ctx.pipeline("glimmer_dflash_qk_rope")?;
        let pso_attn_p1 = ctx.pipeline("glimmer_dflash_ring_attn_p1")?;
        let pso_attn_p2 = ctx.pipeline("glimmer_dflash_ring_attn_p2")?;
        let pso_swiglu = ctx.pipeline("glimmer_swiglu")?;
        let pso_topk16 = ctx.pipeline("glimmer_dflash_topk16_shortlist")?;

        if self.apply_embd_norm {
            let emb_norm_p = GlimmerRmsNormParams {
                t: self.block_size as u32,
                d: self.hidden as u32,
                has_weight: 0,
                eps: self.rms_eps,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_rms,
                &[
                    (ring.hidden.raw(), 0),
                    self.body_bind(self.output_norm_off),
                    (ring.hidden.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&emb_norm_p))],
                (self.block_size, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
        }

        let blk = self.block_size;
        let conv_proj_dim = 2 * self.conv_taps * self.conv_groups;
        let norm_p = GlimmerRmsNormParams {
            t: blk as u32,
            d: self.hidden as u32,
            has_weight: 1,
            eps: self.rms_eps,
        };
        let conv_proj_p = GlimmerBf16MatmulParams {
            b: blk as u32,
            m: conv_proj_dim as u32,
            k: self.hidden as u32,
            pad: 0,
        };
        let conv_s0_p = GlimmerDFlashConvParams {
            l: blk as u32,
            h: self.hidden as u32,
            g: self.conv_groups as u32,
            gs: self.conv_group_size as u32,
            taps: self.conv_taps as u32,
            side: 0,
            has_residual: 0,
            pad: 0,
        };
        let conv_s1_p = GlimmerDFlashConvParams {
            side: 1,
            has_residual: 1,
            ..conv_s0_p
        };
        let rope_p = GlimmerDFlashRopeParams {
            offset: ring.seq_pos as i32,
            l: blk as u32,
            capacity: self.ring_cap as u32,
            write_head: 0,
            mode: 0,
            rope_is_neox: u32::from(self.rope_is_neox),
            q_row_stride: self.q_dim as u32,
            k_row_stride: self.kv_dim as u32,
            v_row_stride: self.kv_dim as u32,
            eps: self.rms_eps,
            neg_log2_step: self.neg_log2_step,
            pad: 0,
        };
        let splits: u32 = if ring.ctx_len >= 512 { 4 } else { 1 };
        let ring_start = dflash_ring_start(ring.ctx_len, self.ring_cap, ring.write_head);
        let attn_p = GlimmerDFlashRingAttnParams {
            ctx_len: ring.ctx_len as u32,
            cap: self.ring_cap as u32,
            ring_start: ring_start as u32,
            blk_len: blk as u32,
            is_causal: u32::from(self.is_causal),
            splits,
            scale: self.attn_scale,
            pad: 0,
        };
        let swiglu_p = GlimmerSwiGluParams {
            t: blk as u32,
            inter: self.inter as u32,
            gate_stride: self.inter as u32,
            up_stride: self.inter as u32,
        };

        // 2. 5 DFlash-2 decoder layers
        for (l, layer) in self.layers.iter().enumerate() {
            // 2a. attn_norm: hidden -> x_norm
            MetalContext::dispatch_1d(
                &enc,
                pso_rms,
                &[
                    (ring.hidden.raw(), 0),
                    self.body_bind(layer.attn_norm),
                    (ring.x_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (blk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2b. attn_conv_proj + attn_conv (side=0): x_norm -> conv_out
            MetalContext::dispatch_2d(
                &enc,
                pso_bf16,
                &[
                    (ring.x_norm.raw(), 0),
                    self.body_bind(layer.attn_conv_proj),
                    (ring.conv_proj.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&conv_proj_p))],
                (conv_proj_dim.div_ceil(16), blk.div_ceil(16), 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_conv,
                &[
                    (ring.x_norm.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.attn_conv_base_s0),
                    (ring.hidden.raw(), 0),
                    (ring.conv_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&conv_s0_p))],
                (self.hidden.div_ceil(256), blk, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2c. CONCURRENT Q, K, V projections from `conv_out`
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.conv_out.raw(),
                0,
                layer.attn_q,
                ring.q_in.raw(),
                0,
                self.q_dim,
                self.hidden,
                blk,
            )?;
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.conv_out.raw(),
                0,
                layer.attn_k,
                ring.k_in.raw(),
                0,
                self.kv_dim,
                self.hidden,
                blk,
            )?;
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.conv_out.raw(),
                0,
                layer.attn_v,
                ring.v_in.raw(),
                0,
                self.kv_dim,
                self.hidden,
                blk,
            )?;
            MetalContext::barrier_all(&enc);

            // 2d. QK-norm + RoPE + transpose (mode=0)
            MetalContext::dispatch_3d(
                &enc,
                pso_rope,
                &[
                    (ring.q_in.raw(), 0),
                    (ring.k_in.raw(), 0),
                    (ring.v_in.raw(), 0),
                    self.body_bind(layer.attn_q_norm),
                    self.body_bind(layer.attn_k_norm),
                    (ring.q_rot.raw(), 0),
                    (ring.blk_k.raw(), 0),
                    (ring.blk_v.raw(), 0),
                ],
                &[(8, bytemuck::bytes_of(&rope_p))],
                (1, self.n_heads + 2 * self.n_kv_heads, blk),
                (32, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2e. Bidirectional circular-ring + block GQA 32Q/8KV attention
            MetalContext::dispatch_3d(
                &enc,
                pso_attn_p1,
                &[
                    (ring.q_rot.raw(), 0),
                    (ring.ring_k[l].raw(), 0),
                    (ring.ring_v[l].raw(), 0),
                    (ring.blk_k.raw(), 0),
                    (ring.blk_v.raw(), 0),
                    (ring.attn_out.raw(), 0),
                    (ring.part_o.raw(), 0),
                    (ring.part_m.raw(), 0),
                    (ring.part_l.raw(), 0),
                ],
                &[(9, bytemuck::bytes_of(&attn_p))],
                (1, self.n_kv_heads, blk.div_ceil(4) * splits as usize),
                (32, 4, 1),
            );
            MetalContext::barrier_all(&enc);
            if splits > 1 {
                MetalContext::dispatch_3d(
                    &enc,
                    pso_attn_p2,
                    &[
                        (ring.part_o.raw(), 0),
                        (ring.part_m.raw(), 0),
                        (ring.part_l.raw(), 0),
                        (ring.attn_out.raw(), 0),
                    ],
                    &[(4, bytemuck::bytes_of(&attn_p))],
                    (1, self.n_heads, blk),
                    (32, 1, 1),
                );
                MetalContext::barrier_all(&enc);
            }

            // 2f. attn_output -> attn_conv (side=1, fused residual into hidden)
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.attn_out.raw(),
                0,
                layer.attn_output,
                ring.conv_out.raw(),
                0,
                self.hidden,
                self.q_dim,
                blk,
            )?;
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_conv,
                &[
                    (ring.conv_out.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.attn_conv_base_s1),
                    (ring.hidden.raw(), 0),
                    (ring.hidden.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&conv_s1_p))],
                (self.hidden.div_ceil(256), blk, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2g. ffn_norm -> ffn_conv_proj + ffn_conv (side=0)
            MetalContext::dispatch_1d(
                &enc,
                pso_rms,
                &[
                    (ring.hidden.raw(), 0),
                    self.body_bind(layer.ffn_norm),
                    (ring.x_norm.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&norm_p))],
                (blk, 1, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_bf16,
                &[
                    (ring.x_norm.raw(), 0),
                    self.body_bind(layer.ffn_conv_proj),
                    (ring.conv_proj.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&conv_proj_p))],
                (conv_proj_dim.div_ceil(16), blk.div_ceil(16), 1),
                (128, 1, 1),
            );
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_conv,
                &[
                    (ring.x_norm.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.ffn_conv_base_s0),
                    (ring.hidden.raw(), 0),
                    (ring.conv_out.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&conv_s0_p))],
                (self.hidden.div_ceil(256), blk, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);

            // 2h. CONCURRENT ffn_gate & ffn_up -> glimmer_swiglu -> ffn_down
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.conv_out.raw(),
                0,
                layer.ffn_gate,
                ring.mlp_gate.raw(),
                0,
                self.inter,
                self.hidden,
                blk,
            )?;
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.conv_out.raw(),
                0,
                layer.ffn_up,
                ring.mlp_up.raw(),
                0,
                self.inter,
                self.hidden,
                blk,
            )?;
            MetalContext::barrier_all(&enc);
            MetalContext::dispatch_2d(
                &enc,
                pso_swiglu,
                &[
                    (ring.mlp_gate.raw(), 0),
                    (ring.mlp_up.raw(), 0),
                    (ring.mlp_mid.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&swiglu_p))],
                (self.inter.div_ceil(256), blk, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
            self.encode_q4k_proj(
                ctx,
                &enc,
                ring.mlp_mid.raw(),
                0,
                layer.ffn_down,
                ring.mlp_out.raw(),
                0,
                self.hidden,
                self.inter,
                blk,
            )?;
            MetalContext::barrier_all(&enc);

            // 2i. ffn_conv (side=1, fused residual into hidden)
            MetalContext::dispatch_2d(
                &enc,
                pso_conv,
                &[
                    (ring.mlp_out.raw(), 0),
                    (ring.conv_proj.raw(), 0),
                    self.body_bind(layer.ffn_conv_base_s1),
                    (ring.hidden.raw(), 0),
                    (ring.hidden.raw(), 0),
                ],
                &[(5, bytemuck::bytes_of(&conv_s1_p))],
                (self.hidden.div_ceil(256), blk, 1),
                (256, 1, 1),
            );
            MetalContext::barrier_all(&enc);
        }

        // 3. Final output_norm: hidden -> x_norm [16, 6656]
        MetalContext::dispatch_1d(
            &enc,
            pso_rms,
            &[
                (ring.hidden.raw(), 0),
                self.body_bind(self.output_norm_off),
                (ring.x_norm.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&norm_p))],
            (blk, 1, 1),
            (256, 1, 1),
        );
        MetalContext::barrier_all(&enc);

        // Proposal rows = x_norm[1..16] (byte offset = 1 * hidden * 2)
        let proposal_hs_off = self.hidden * 2;
        let out_w = target.output_weight_slice();

        // 4. Q4_K LM head over full 202,048 vocab (default) or 49k-tile shortlist (`GLIMMER_DFLASH_SHORTLIST=1`)
        if self.use_shortlist {
            let pso_lm_short = ctx.pipeline("q4k_lm_head_shortlist")?;
            let sl_p = Q4kShortlistParams {
                b: self.num_proposals as u32,
                n: self.hidden as u32,
                m_active: m_active as u32,
                valid_vocab: self.vocab_size as u32,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_lm_short,
                &[
                    (ring.x_norm.raw(), proposal_hs_off),
                    (out_w.buf.raw(), out_w.inner_offset),
                    (shortlist.buffer().raw(), 0),
                    (ring.draft_logits.raw(), 0),
                ],
                &[(4, bytemuck::bytes_of(&sl_p))],
                ((m_active * 16).div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        } else {
            let pso_lm_batch = ctx.pipeline("q4k_lm_head_batch")?;
            let lm_p = Q4kGemvParams {
                m: self.vocab_size as u32,
                n: self.hidden as u32,
                b: self.num_proposals as u32,
                out_f32: 1,
                logit_scale: 0.0,
                softcap: 0.0,
                pad0: 0,
                pad1: 0,
            };
            MetalContext::dispatch_1d(
                &enc,
                pso_lm_batch,
                &[
                    (ring.x_norm.raw(), proposal_hs_off),
                    (out_w.buf.raw(), out_w.inner_offset),
                    (ring.draft_logits.raw(), 0),
                ],
                &[(3, bytemuck::bytes_of(&lm_p))],
                (self.vocab_size.div_ceil(32), 1, 1),
                (32, 1, 1),
            );
        }
        MetalContext::barrier_all(&enc);

        // 5 & 6 CONCURRENTLY: top-16 reduction || selector_hidden projection
        // Per llama.cpp `dflash.cpp` & `oxinfer/dspark.rs`, DFlash-2 Muse Glimmer uses raw
        // unscaled LM-head logits (`logit_scale = 1.0`, `softcap = 0.0`) directly against
        // the bilinear selector correction (`target.hp.logit_scale = 0.196` would crush unary
        // logits by 5.1x relative to the selector!).
        let topk_p = GlimmerDFlashTopk16Params {
            s: self.num_proposals as u32,
            v_short: if self.use_shortlist {
                (m_active * 16) as u32
            } else {
                self.vocab_size as u32
            },
            map_tiles: u32::from(self.use_shortlist),
            output_multiplier: if self.apply_target_scale {
                target.hp.logit_scale
            } else {
                1.0
            },
            softcap: if self.apply_target_scale {
                target.hp.logit_softcap
            } else {
                0.0
            },
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        MetalContext::dispatch_1d(
            &enc,
            pso_topk16,
            &[
                (ring.draft_logits.raw(), 0),
                (shortlist.buffer().raw(), 0),
                (ring.cand_ids.raw(), 0),
                (ring.cand_logits.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&topk_p))],
            (self.num_proposals, 1, 1),
            (128, 1, 1),
        );

        let hp_p = GlimmerBf16MatmulParams {
            b: self.num_proposals as u32,
            m: self.selector_rank as u32,
            k: self.hidden as u32,
            pad: 0,
        };
        MetalContext::dispatch_2d(
            &enc,
            pso_bf16,
            &[
                (ring.x_norm.raw(), proposal_hs_off),
                (
                    self.selector_hidden.buf.raw(),
                    self.selector_hidden.inner_offset,
                ),
                (ring.h_proj.raw(), 0),
            ],
            &[(3, bytemuck::bytes_of(&hp_p))],
            (
                self.selector_rank.div_ceil(16),
                self.num_proposals.div_ceil(16),
                1,
            ),
            (128, 1, 1),
        );

        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if let Some(err) = cb.error() {
            bail!(
                "Metal command buffer failed in GlimmerDFlashDrafter::propose_block: {}",
                err.localizedDescription()
            );
        }

        // 7. CPU SSD-streamed BF16 bilinear lattice walk (< 0.1 ms)
        let cand_ids = ring
            .cand_ids
            .as_slice::<u32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let cand_logits = ring
            .cand_logits
            .as_slice::<f32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let h_proj = ring
            .h_proj
            .as_slice::<u16>(GLIMMER_DFLASH_NUM_PROPOSALS * self.selector_rank);
        let (drafts, slot_scores) = {
            let mut sel = self
                .ssd_selector
                .lock()
                .map_err(|_| anyhow!("GlimmerSsdSelector mutex poisoned"))?;
            sel.lattice_walk_cpu(cand_ids, cand_logits, h_proj, safe_anchor)?
        };
        ring.last_slot_scores = slot_scores;
        Ok(drafts)
    }

    /// Build a best-first DFlash-2 speculative draft tree (`<= max_nodes`, `<= max_depth`) from
    /// the last `propose_block`'s GPU outputs (`cand_ids`, `cand_logits`, `h_proj`) on CPU.
    pub fn build_draft_tree(
        &self,
        ring: &GlimmerDFlashRingState,
        anchor_id: u32,
        prob_scale: f32,
        max_depth: usize,
        max_nodes: usize,
    ) -> Result<GlimmerDraftTree> {
        let cand_ids = ring
            .cand_ids
            .as_slice::<u32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let cand_logits = ring
            .cand_logits
            .as_slice::<f32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let h_proj = ring
            .h_proj
            .as_slice::<u16>(GLIMMER_DFLASH_NUM_PROPOSALS * self.selector_rank);
        let mut sel = self
            .ssd_selector
            .lock()
            .map_err(|_| anyhow!("GlimmerSsdSelector mutex poisoned"))?;
        sel.build_draft_tree_cpu(
            cand_ids,
            cand_logits,
            h_proj,
            anchor_id,
            prob_scale,
            max_depth,
            max_nodes,
        )
    }

    /// Read the last `propose_block`'s `[15, 16]` candidate IDs and logits for confidence
    /// truncation or Leviathan-Chen probabilistic verification.
    pub fn read_last_candidates(
        ring: &GlimmerDFlashRingState,
    ) -> (
        [[u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
        [[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
    ) {
        let ids_raw = ring
            .cand_ids
            .as_slice::<u32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let log_raw = ring
            .cand_logits
            .as_slice::<f32>(GLIMMER_DFLASH_NUM_PROPOSALS * GLIMMER_DFLASH_TOPK);
        let mut ids = [[0u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        let mut logs = [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        for s in 0..GLIMMER_DFLASH_NUM_PROPOSALS {
            ids[s].copy_from_slice(&ids_raw[s * GLIMMER_DFLASH_TOPK..(s + 1) * GLIMMER_DFLASH_TOPK]);
            logs[s].copy_from_slice(&log_raw[s * GLIMMER_DFLASH_TOPK..(s + 1) * GLIMMER_DFLASH_TOPK]);
        }
        (ids, logs)
    }
}

// =============================================================================
// UTF-8 Safe Streaming Decoder
// =============================================================================

struct GlimmerStreamDecoder {
    acc_ids: Vec<u32>,
    printed_len: usize,
    skip_special: bool,
}

impl GlimmerStreamDecoder {
    fn new(skip_special: bool) -> Self {
        Self {
            acc_ids: Vec::new(),
            printed_len: 0,
            skip_special,
        }
    }

    fn push_token(&mut self, tok: &GlimmerTokenizer, id: u32) -> String {
        if tok.is_eos(id) {
            return String::new();
        }
        self.acc_ids.push(id);
        let Ok(full) = tok.decode(&self.acc_ids, self.skip_special) else {
            return String::new();
        };
        if full.len() > self.printed_len && !full.ends_with('\u{FFFD}') {
            if let Some(delta) = full.get(self.printed_len..) {
                let s = delta.to_string();
                self.printed_len = full.len();
                return s;
            }
        }
        String::new()
    }
}

// =============================================================================
// Runtime Session & Decode Loop (Prefill + Hybrid Prompt-Lookup + DFlash-2)
// =============================================================================

#[derive(Debug, Clone)]
pub struct GlimmerDecodeStats {
    pub tokens: Vec<u32>,
    pub elapsed_sec: f64,
    pub cycles: usize,
    pub total_accepted: usize,
    pub total_drafted: usize,
    pub prompt_lookup_hits: usize,
    pub hit_eos: bool,
}

impl GlimmerDecodeStats {
    pub fn decode_tok_per_sec(&self) -> f64 {
        let n_dec = self.tokens.len().saturating_sub(1);
        n_dec as f64 / self.elapsed_sec.max(1e-9)
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        let n_dec = self.tokens.len().saturating_sub(1);
        n_dec as f64 / self.cycles.max(1) as f64
    }

    pub fn acceptance_pct(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            100.0 * (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }
}

struct GlimmerRuntime {
    engine: GlimmerEngine,
    state: GlimmerState,
    drafter: Option<GlimmerDFlashDrafter>,
    df_ring: Option<GlimmerDFlashRingState>,
    df_shortlist: Option<GlimmerDFlashShortlist>,
    timing: GlimmerTimingModel,
    fed_tokens: Vec<u32>,
    prefill_chunk: usize,
    dflash_k: usize,
    dflash_p_min: Option<f32>,
    layer_cache_mib: Option<usize>,
    reasoning_effort: String,
    load_ms: f64,
}

impl GlimmerRuntime {
    fn load(cfg: &GlimmerConfig) -> Result<(Self, Arc<GlimmerTokenizer>)> {
        let t0 = Instant::now();
        let (mut engine, gguf) =
            GlimmerEngine::load(&cfg.model_path, cfg.layer_cache_mib, None)?;

        let tokenizer = Arc::new(GlimmerTokenizer::from_gguf(
            &gguf,
            cfg.tokenizer_json.as_deref(),
        )?);

        let dflash_resolved = if cfg.enable_dflash {
            cfg.dflash_path
                .clone()
                .filter(|p| p.is_file())
                .or_else(|| discover_glimmer_dflash_gguf(&cfg.model_path))
        } else {
            None
        };

        let (drafter, df_ring, df_shortlist) = if let Some(ref df_path) = dflash_resolved {
            let dr = GlimmerDFlashDrafter::load(df_path, &engine.ctx.device, engine.hp.vocab_size)?;
            engine.set_tap_layers(dr.target_layers);
            let ring = GlimmerDFlashRingState::new(
                &engine.ctx.device,
                &dr,
                GLIMMER_DFLASH_DEFAULT_MAX_CHUNK,
            )?;
            let sl = GlimmerDFlashShortlist::new(&engine.ctx.device, engine.hp.vocab_size)?;
            (Some(dr), Some(ring), Some(sl))
        } else {
            (None, None, None)
        };

        let state = GlimmerState::new(
            &engine.ctx.device,
            &engine.hp,
            cfg.max_seq,
            drafter.is_some(),
        )?;

        // Pre-wire active Metal scratch buffers once on load (`warpgrid`) to eliminate cold
        // first-request macOS StorageModeShared page-fault stalls (~100-140 ms cold TTFT).
        {
            let sc = &state.scratch;
            let mut to_wire: Vec<&MtlBuffer> = vec![
                &sc.h,
                &sc.x_norm,
                &sc.q_buf,
                &sc.k_buf,
                &sc.v_buf,
                &sc.gate_buf,
                &sc.attn_out,
                &sc.o_out,
                &sc.ffn_gate,
                &sc.ffn_up,
                &sc.mlp_mid,
                &sc.down_out,
                &sc.logits,
            ];
            if let Some(ref tv) = sc.taps_verify {
                to_wire.push(tv);
            }
            engine.ctx.prewire_buffers(&to_wire);
        }

        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_chunk = cfg
            .prefill_chunk
            .unwrap_or(GLIMMER_DEFAULT_PREFILL_CHUNK)
            .clamp(1, GLIMMER_MAX_PREFILL_CHUNK);
        let dflash_k = cfg.dflash_k.clamp(1, GLIMMER_DFLASH_NUM_PROPOSALS);

        let timing = GlimmerTimingModel::new(engine.is_streamed());

        let rt = Self {
            engine,
            state,
            drafter,
            df_ring,
            df_shortlist,
            timing,
            fed_tokens: Vec::new(),
            prefill_chunk,
            dflash_k,
            dflash_p_min: cfg.dflash_p_min,
            layer_cache_mib: cfg.layer_cache_mib,
            reasoning_effort: cfg.reasoning_effort.clone(),
            load_ms,
        };

        if !cfg.quiet {
            let active_gb = rt.active_ram_bytes() as f64 / 1e9;
            let (phys_gb, rss_gb) = sysmon::process_memory_gb();
            let stage_note = if rt.engine.is_streamed() {
                format!(
                    " + stage={:.0} MiB",
                    rt.engine.staging_bytes() as f64 / (1024.0 * 1024.0)
                )
            } else {
                String::new()
            };
            eprintln!(
                "[glimmer-metal] Loaded in {:.1} ms | layers={}/{} pinned{} | kv={:.1} MB | dflash={} | max_seq={} | metal_active={:.2} GB | phys={:.2} GB | rss={:.2} GB",
                load_ms,
                rt.engine.num_pinned_layers(),
                rt.engine.hp.num_layers,
                stage_note,
                rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
                if let Some(ref dr) = rt.drafter {
                    format!(
                        "on(k={}, vocab={}, rope={}, tap={})",
                        dflash_k,
                        if dr.use_shortlist { "shortlist" } else { "full202k" },
                        if dr.rope_is_neox { "neox" } else { "norm" },
                        if rt.engine.tap_after { "after" } else { "before" },
                    )
                } else {
                    "off".to_string()
                },
                cfg.max_seq,
                active_gb,
                phys_gb,
                rss_gb,
            );
        }

        Ok((rt, tokenizer))
    }

    fn active_ram_bytes(&self) -> usize {
        let df_bytes = self.drafter.as_ref().map_or(0, |d| d.resident_bytes())
            + self.df_ring.as_ref().map_or(0, |r| r.resident_bytes());
        self.engine.active_ram_bytes(&self.state) + df_bytes
    }

    fn reset(&mut self) {
        self.state.reset();
        self.fed_tokens.clear();
        self.timing.reset_sequence();
        if let Some(ref mut r) = self.df_ring {
            r.reset();
        }
        if let Some(ref mut sl) = self.df_shortlist {
            sl.reset();
        }
    }

    fn effective_p_min(&self) -> f32 {
        match self.dflash_p_min {
            Some(p) if p.is_finite() && p > 0.0 => p.min(1.0),
            Some(_) => 0.0,
            None => {
                if self.engine.is_streamed() {
                    0.45
                } else {
                    0.20
                }
            }
        }
    }

    /// Prefill `prompt_ids` with exact-prefix cache reuse and ephemeral prefill scratch reclamation.
    /// Returns `(first_token, prefill_sec, cached_prefix_tokens)`.
    fn prefill(
        &mut self,
        prompt_ids: &[u32],
        use_dflash: bool,
        reuse_prefix: bool,
        sampling: SamplingParams,
        rng: &mut Rng64,
    ) -> Result<(u32, f64, usize)> {
        if prompt_ids.is_empty() {
            bail!("Cannot prefill empty prompt");
        }
        if prompt_ids.len() >= self.state.max_seq {
            bail!(
                "Prompt length {} exceeds max_seq ({})",
                prompt_ids.len(),
                self.state.max_seq
            );
        }

        let df_active = use_dflash && self.drafter.is_some();
        let t0 = Instant::now();

        let mut cached = 0usize;
        if reuse_prefix && !self.fed_tokens.is_empty() {
            let lcp = self
                .fed_tokens
                .iter()
                .zip(prompt_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            // Strict append reuse is always exact (both local sliding KV and DFlash ring stay consistent);
            // keep at least 1 trailing token to compute logits for `first_token`.
            if lcp == self.fed_tokens.len() && lcp < prompt_ids.len() {
                cached = lcp;
            } else if lcp > 0
                && lcp < prompt_ids.len()
                && self.fed_tokens.len() <= self.engine.hp.sliding_window
            {
                let can_ring_rollback = if !df_active {
                    true
                } else if let Some(ref mut ring) = self.df_ring {
                    ring.rollback(lcp)
                } else {
                    true
                };
                if can_ring_rollback {
                    self.state.rollback(lcp);
                    self.fed_tokens.truncate(lcp);
                    cached = lcp;
                } else {
                    self.reset();
                }
            } else {
                self.reset();
            }
        } else {
            self.reset();
        }

        let slice = &prompt_ids[cached..];
        if df_active
            && self.drafter.as_ref().is_some_and(|d| d.use_shortlist)
            && let Some(ref mut sl) = self.df_shortlist
        {
            sl.observe_tokens(slice);
        }

        let chunk_sz = self.prefill_chunk.clamp(1, GLIMMER_MAX_PREFILL_CHUNK);
        let ephemeral_taps = if df_active {
            let cap_toks = slice.len().min(chunk_sz);
            Some(MtlBuffer::alloc(
                &self.engine.ctx.device,
                cap_toks * 5 * self.engine.hp.hidden * 2,
            )?)
        } else {
            None
        };

        let ring_cap = self.df_ring.as_ref().map_or(0, |r| r.ring_cap);
        let mut pos = 0usize;
        let mut first_tok = 0u32;
        while pos < slice.len() {
            let end = (pos + chunk_sz).min(slice.len());
            let is_last = end == slice.len();
            let chunk = &slice[pos..end];
            let lmode = if is_last {
                LogitsMode::LastTokenOnly
            } else {
                LogitsMode::None
            };
            // Long-context DFlash-2 prefill elision (`nanoattention`): any chunk strictly before
            // the final `ring_cap` (2,032) tokens will be completely overwritten in the circular
            // ring before prefill ends, so skip target tap blits and drafter K/V projections!
            let elide_dflash_chunk = df_active && ring_cap > 0 && (slice.len() - end) >= ring_cap;
            let tap_arg = if elide_dflash_chunk {
                None
            } else {
                ephemeral_taps.as_ref().map(|b| (b, 0usize))
            };
            let out = self
                .engine
                .forward_step(&mut self.state, chunk, lmode, tap_arg)?;
            self.fed_tokens.extend_from_slice(chunk);

            if df_active {
                if elide_dflash_chunk {
                    if let Some(ring) = self.df_ring.as_mut() {
                        ring.advance_skipped_prefix(chunk.len());
                    }
                } else if let (Some(dr), Some(ring), Some(taps)) = (
                    self.drafter.as_ref(),
                    self.df_ring.as_mut(),
                    ephemeral_taps.as_ref(),
                ) {
                    dr.append_context_hidden(&self.engine.ctx, ring, taps, 0, chunk.len())?;
                }
            }

            if is_last {
                if sampling.is_greedy() {
                    first_tok = *out
                        .argmax_ids
                        .last()
                        .ok_or_else(|| anyhow!("Empty argmax from Glimmer prefill"))?;
                } else {
                    let logits = out.logits_slice(&self.state, self.engine.hp.vocab_size);
                    first_tok = sample_from_logits(logits, sampling, rng);
                }
            }
            pos = end;
        }

        // Immediately reclaim ephemeral prefill activation buffers back to T=16!
        self.state
            .scratch
            .reclaim_prefill_scratch(&self.engine.ctx.device, &self.engine.hp)?;

        Ok((first_tok, t0.elapsed().as_secs_f64(), cached))
    }

    /// Decode up to `max_tokens` tokens using either standalone `T=1` decode or
    /// hybrid Prompt-Lookup + DFlash-2 (`k <= 15`) speculative decoding.
    #[allow(clippy::too_many_arguments)]
    fn decode<F>(
        &mut self,
        first_tok: u32,
        max_tokens: usize,
        use_dflash: bool,
        stop_on_eos: bool,
        eos_set: &HashSet<u32>,
        sampling: SamplingParams,
        rng: &mut Rng64,
        mut on_token: F,
    ) -> Result<GlimmerDecodeStats>
    where
        F: FnMut(u32) -> bool,
    {
        let mut tokens = Vec::with_capacity(max_tokens.min(4096));
        let mut hit_eos = false;
        let t_start = Instant::now();
        let mut cycles = 0usize;
        let mut total_accepted = 0usize;
        let mut total_drafted = 0usize;
        let mut prompt_lookup_hits = 0usize;

        if max_tokens == 0 {
            return Ok(GlimmerDecodeStats {
                tokens,
                elapsed_sec: 0.0,
                cycles,
                total_accepted,
                total_drafted,
                prompt_lookup_hits,
                hit_eos,
            });
        }

        tokens.push(first_tok);
        if stop_on_eos && eos_set.contains(&first_tok) {
            hit_eos = true;
            return Ok(GlimmerDecodeStats {
                tokens,
                elapsed_sec: t_start.elapsed().as_secs_f64(),
                cycles: 1,
                total_accepted,
                total_drafted,
                prompt_lookup_hits,
                hit_eos,
            });
        }
        if !on_token(first_tok) {
            return Ok(GlimmerDecodeStats {
                tokens,
                elapsed_sec: t_start.elapsed().as_secs_f64(),
                cycles: 1,
                total_accepted,
                total_drafted,
                prompt_lookup_hits,
                hit_eos,
            });
        }

        let df_active = use_dflash && self.drafter.is_some();
        let greedy = sampling.is_greedy();
        let use_tree = greedy
            && std::env::var("GLIMMER_DFLASH_TREE")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
                .unwrap_or(!self.engine.is_streamed());
        let auto_adaptive = self.dflash_p_min.is_none();
        let p_min = self.effective_p_min();
        let vocab = self.engine.hp.vocab_size;
        let tap_row_bytes = 5 * self.engine.hp.hidden * 2;
        let taps_buf_opt = if df_active {
            Some(
                self.state
                    .scratch
                    .taps_verify
                    .clone()
                    .ok_or_else(|| anyhow!("DFlash verify taps buffer missing"))?,
            )
        } else {
            None
        };
        let mut pending_taps = 0usize;
        let mut cur_tok = first_tok;

        while tokens.len() < max_tokens && self.state.seq_pos + 1 < self.state.max_seq {
            let remaining = max_tokens - tokens.len();
            let room_kv = self.state.max_seq.saturating_sub(self.state.seq_pos + 1);
            let max_k = self.dflash_k.min(remaining).min(room_kv);

            if !df_active || max_k == 0 {
                // Standalone `T = 1` decode (also used on the final token when `max_k == 0`)
                if df_active && pending_taps >= GLIMMER_MAX_VERIFY_T {
                    if let (Some(dr), Some(ring), Some(taps_buf)) = (
                        self.drafter.as_ref(),
                        self.df_ring.as_mut(),
                        taps_buf_opt.as_ref(),
                    ) {
                        dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, pending_taps)?;
                    }
                    pending_taps = 0;
                }
                let tap_arg = taps_buf_opt
                    .as_ref()
                    .map(|b| (b, pending_taps * tap_row_bytes));
                let tv0 = Instant::now();
                let out = self.engine.forward_step(
                    &mut self.state,
                    &[cur_tok],
                    LogitsMode::AllTokens,
                    tap_arg,
                )?;
                let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                self.timing.observe_verify(1, ver_ms);
                self.fed_tokens.push(cur_tok);
                if df_active {
                    pending_taps += 1;
                }
                let next_tok = if greedy {
                    out.argmax_ids[0]
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    sample_from_logits(logits, sampling, rng)
                };
                cycles += 1;
                tokens.push(next_tok);
                if stop_on_eos && eos_set.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                if !on_token(next_tok) {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let taps_buf = taps_buf_opt.as_ref().unwrap();
            let use_shortlist = self.drafter.as_ref().is_some_and(|d| d.use_shortlist);

            // Check 0-cost CPU Prompt-Lookup first (greedy only, min_ngram >= 4).
            let pl_hit = if greedy {
                propose_glimmer_prompt_lookup(&self.fed_tokens, cur_tok, max_k).map(|mut d| {
                    // In Resident mode, T=9..10 jumps from 233ms to 335ms (+102ms) for only 1-2 extra tokens.
                    if auto_adaptive && !self.engine.is_streamed() && (8..=9).contains(&d.len()) {
                        d.truncate(7);
                    }
                    d
                })
            } else {
                None
            };

            // Low-acceptance T=1 circuit breaker (Resident auto mode only):
            // Skip DFlash drafting for `skip_draft_remaining` tokens while buffering target taps
            // in `taps_verify` so context stays 100% synchronized at full standalone T=1 speed!
            if pl_hit.is_none() && auto_adaptive && self.timing.skip_draft_remaining > 0 {
                self.timing.skip_draft_remaining -= 1;
                if pending_taps >= GLIMMER_MAX_VERIFY_T {
                    if let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut()) {
                        dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, pending_taps)?;
                    }
                    pending_taps = 0;
                }
                let tv0 = Instant::now();
                let out = self.engine.forward_step(
                    &mut self.state,
                    &[cur_tok],
                    LogitsMode::AllTokens,
                    Some((taps_buf, pending_taps * tap_row_bytes)),
                )?;
                let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                self.timing.observe_verify(1, ver_ms);
                self.fed_tokens.push(cur_tok);
                pending_taps += 1;
                if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                    sl.observe_tokens(&[cur_tok]);
                }

                let next_tok = if greedy {
                    out.argmax_ids[0]
                } else {
                    let logits = out.logits_slice(&self.state, vocab);
                    sample_from_logits(logits, sampling, rng)
                };
                cycles += 1;
                tokens.push(next_tok);
                if stop_on_eos && eos_set.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                if !on_token(next_tok) {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            // Flush any buffered T=1 taps into DFlash ring before drafting or speculative verify.
            if pending_taps > 0 {
                if let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut()) {
                    dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, pending_taps)?;
                }
                pending_taps = 0;
            }

            // Speculative step (greedy: Hybrid Prompt-Lookup -> DFlash-2 Tree/Linear; sampled: DFlash-2 exact Leviathan-Chen)
            let pre_pos = self.state.seq_pos;
            let mut verify_toks = Vec::with_capacity(1 + max_k);
            verify_toks.push(cur_tok);
            let mut active_tree: Option<GlimmerDraftTree> = None;

            let mut sampled_meta: Option<(
                [[u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
                [[f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS],
            )> = None;
            let mut dflash_prop_ms: Option<f64> = None;
            let mut dflash_slot_probs: Option<Vec<f32>> = None;

            if let Some(pl_drafts) = pl_hit {
                verify_toks.extend_from_slice(&pl_drafts);
                prompt_lookup_hits += 1;
            } else {
                let tp0 = Instant::now();
                let (drafts_15, apply_target_scale) = {
                    let dr = self.drafter.as_ref().unwrap();
                    let ring = self.df_ring.as_mut().unwrap();
                    let sl = self.df_shortlist.as_mut().unwrap();
                    if dr.use_shortlist {
                        sl.observe_tokens(&[cur_tok]);
                    }
                    let d = dr.propose_block(&self.engine, ring, sl, cur_tok)?;
                    (d, dr.apply_target_scale)
                };
                let mut prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;

                let ring_ref = self.df_ring.as_ref().unwrap();
                let (cand_ids, cand_logits) = GlimmerDFlashDrafter::read_last_candidates(ring_ref);
                let slot_scores = ring_ref.last_slot_scores;
                let base_scale = if apply_target_scale {
                    1.0
                } else {
                    self.engine.hp.logit_scale
                };
                let prob_scale = if greedy {
                    base_scale * GLIMMER_GREEDY_PROB_SHARPNESS
                } else {
                    base_scale
                };
                // Do NOT apply `softcap = 20.0` before softmax: DFlash raw logits + bilinear
                // selector scores have a large positive mean offset, so `tanh(x/20)` compresses
                // top-16 logit gaps by 3-5x and makes confident slots look flat!
                let slot_probs = glimmer_slot_probs_from_logits(
                    &drafts_15[..max_k],
                    &cand_ids[..max_k],
                    &slot_scores[..max_k],
                    prob_scale,
                    0.0,
                );

                // In greedy mode (`GLIMMER_DFLASH_TREE=1`, default), build a best-first speculative
                // draft tree (`nanoattention`) from the `[15, 16]` bilinear selector lattice so
                // uncertain slots branch top-2/top-3 candidates inside the SAME verify pass!
                let k_eff = if use_tree && max_k >= 2 {
                    let max_nodes = (1 + max_k).min(GLIMMER_MAX_VERIFY_T);
                    let dr = self.drafter.as_ref().unwrap();
                    let mut tree = dr.build_draft_tree(
                        ring_ref,
                        cur_tok,
                        prob_scale,
                        max_k,
                        max_nodes,
                    )?;
                    prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;

                    let m_opt = if auto_adaptive {
                        choose_optimal_glimmer_tree_m(&tree, max_nodes, &self.timing)
                    } else if p_min <= 0.0 {
                        tree.len()
                    } else {
                        let k_lin = {
                            let mut k = 0usize;
                            for &conf in &slot_probs {
                                if conf >= p_min {
                                    k += 1;
                                } else {
                                    break;
                                }
                            }
                            k.max(1).min(max_k)
                        };
                        (1 + k_lin).min(tree.len())
                    };
                    if m_opt <= 1 {
                        0usize
                    } else {
                        tree.truncate(m_opt);
                        verify_toks = tree.tokens.clone();
                        let k_out = tree.len() - 1;
                        if !tree.is_linear() {
                            active_tree = Some(tree);
                        }
                        k_out
                    }
                } else if auto_adaptive {
                    choose_optimal_glimmer_k(&slot_probs, max_k, &self.timing)
                } else if p_min <= 0.0 {
                    max_k
                } else {
                    let mut k = 0usize;
                    for &conf in &slot_probs {
                        if conf >= p_min {
                            k += 1;
                        } else {
                            break;
                        }
                    }
                    k.max(1).min(max_k)
                };

                self.timing.observe_prop(prop_ms);
                dflash_prop_ms = Some(prop_ms);

                if k_eff == 0 {
                    // Abort speculative verify in favor of T=1 standalone (`~91.7 ms` vs `~233 ms`!)
                    let tv0 = Instant::now();
                    let out = self.engine.forward_step(
                        &mut self.state,
                        &[cur_tok],
                        LogitsMode::AllTokens,
                        Some((taps_buf, 0)),
                    )?;
                    let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                    self.timing.observe_verify(1, ver_ms);
                    self.fed_tokens.push(cur_tok);
                    pending_taps = 1;

                    let next_tok = if greedy {
                        out.argmax_ids[0]
                    } else {
                        let logits = out.logits_slice(&self.state, vocab);
                        sample_from_logits(logits, sampling, rng)
                    };
                    if greedy {
                        self.timing.observe_acceptance(
                            &slot_probs,
                            1,
                            usize::from(drafts_15[0] == next_tok),
                        );
                    }
                    self.timing.observe_dflash_cycle(1, prop_ms + ver_ms);
                    if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                        sl.observe_tokens(&[next_tok]);
                    }
                    cycles += 1;
                    tokens.push(next_tok);
                    if stop_on_eos && eos_set.contains(&next_tok) {
                        hit_eos = true;
                        break;
                    }
                    if !on_token(next_tok) {
                        break;
                    }
                    cur_tok = next_tok;
                    continue;
                }

                dflash_slot_probs = Some(slot_probs);
                if greedy {
                    if verify_toks.len() == 1 {
                        verify_toks.extend_from_slice(&drafts_15[..k_eff]);
                    }
                } else {
                    let mut scaled_cand = cand_logits;
                    if !apply_target_scale {
                        let eff_cap = self.engine.hp.logit_softcap;
                        for row in &mut scaled_cand[..k_eff] {
                            for v in row.iter_mut() {
                                if v.is_finite() {
                                    let mut s = *v * base_scale;
                                    if eff_cap > 0.0 {
                                        s = eff_cap * (s / eff_cap).clamp(-20.0, 20.0).tanh();
                                    }
                                    *v = s;
                                }
                            }
                        }
                    }
                    let (s_drafts, q_probs) =
                        glimmer_sample_dflash_drafts(&cand_ids, &scaled_cand, k_eff, sampling, rng);
                    verify_toks.extend_from_slice(&s_drafts[..k_eff]);
                    sampled_meta = Some((cand_ids, q_probs));
                }
            }

            let k_draft = verify_toks.len() - 1;
            total_drafted += k_draft;

            let tree_spec_opt = active_tree.as_ref().map(|t| t.spec());
            let tv0 = Instant::now();
            let out = self.engine.forward_step_tree(
                &mut self.state,
                &verify_toks,
                LogitsMode::AllTokens,
                Some((taps_buf, 0)),
                tree_spec_opt.as_ref(),
            )?;
            let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;
            self.timing.observe_verify(verify_toks.len(), ver_ms);

            let (emitted_toks, win_path, n_acc, next_tok) = if let Some(ref tree) = active_tree {
                let (emitted, wpath) =
                    glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &out.argmax_ids);
                let n_a = wpath.len().saturating_sub(1);
                let nxt = *emitted.last().unwrap_or(&out.argmax_ids[0]);
                (emitted, Some(wpath), n_a, nxt)
            } else if let Some((ref cand_ids, ref q_probs)) = sampled_meta {
                let logits = out.logits_slice(&self.state, vocab);
                let (n_a, nxt) = glimmer_verify_speculative_exact(
                    &verify_toks[1..],
                    cand_ids,
                    q_probs,
                    logits,
                    vocab,
                    vocab,
                    sampling,
                    rng,
                );
                let mut em = Vec::with_capacity(n_a + 1);
                em.extend_from_slice(&verify_toks[1..=n_a]);
                em.push(nxt);
                (em, None, n_a, nxt)
            } else {
                let (n_a, nxt) = glimmer_verify_greedy(&verify_toks[1..], &out.argmax_ids);
                let mut em = Vec::with_capacity(n_a + 1);
                em.extend_from_slice(&verify_toks[1..=n_a]);
                em.push(nxt);
                (em, None, n_a, nxt)
            };

            let keep = n_acc + 1;
            if let Some(ref wpath) = win_path {
                // Compact KV slots and target hidden taps if a secondary tree branch won (`0.00 ms` no-op on primary path!)
                self.engine
                    .compact_kv_tree(&self.state, pre_pos, wpath, Some(taps_buf))?;
                self.state.rollback(pre_pos + keep);
                for &node in wpath {
                    self.fed_tokens.push(verify_toks[node as usize]);
                }
            } else {
                // O(1) rollback of target KV cache!
                self.state.rollback(pre_pos + keep);
                self.fed_tokens.extend_from_slice(&verify_toks[..keep]);
            }

            let ta0 = Instant::now();
            if let (Some(dr), Some(ring)) = (self.drafter.as_ref(), self.df_ring.as_mut()) {
                dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, keep)?;
            }
            let app_ms = ta0.elapsed().as_secs_f64() * 1000.0;
            self.timing.observe_append(app_ms);

            if let Some(prop_ms) = dflash_prop_ms {
                if greedy && let Some(ref probs) = dflash_slot_probs {
                    self.timing.observe_acceptance(probs, k_draft, n_acc);
                }
                self.timing
                    .observe_dflash_cycle(keep, prop_ms + ver_ms + app_ms);
            }

            if use_shortlist && let Some(ref mut sl) = self.df_shortlist {
                sl.observe_tokens(&emitted_toks);
            }

            cycles += 1;
            total_accepted += n_acc;

            // Emit accepted draft tokens + bonus/corrected token
            let mut stopped = false;
            for &tok in &emitted_toks {
                if tokens.len() >= max_tokens {
                    stopped = true;
                    break;
                }
                tokens.push(tok);
                if stop_on_eos && eos_set.contains(&tok) {
                    hit_eos = true;
                    stopped = true;
                    break;
                }
                if !on_token(tok) {
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
            cur_tok = next_tok;
        }

        // Flush any remaining buffered T=1 taps so DFlash ring stays 100% synced for multi-turn reuse.
        if pending_taps > 0 {
            if let (Some(dr), Some(ring), Some(taps_buf)) = (
                self.drafter.as_ref(),
                self.df_ring.as_mut(),
                taps_buf_opt.as_ref(),
            ) {
                dr.append_context_hidden(&self.engine.ctx, ring, taps_buf, 0, pending_taps)?;
            }
        }

        Ok(GlimmerDecodeStats {
            tokens,
            elapsed_sec: t_start.elapsed().as_secs_f64(),
            cycles,
            total_accepted,
            total_drafted,
            prompt_lookup_hits,
            hit_eos,
        })
    }
}

// =============================================================================
// Unified InferenceBackend Bundle (`GlimmerBundle`)
// =============================================================================

/// Thread-safe Muse Glimmer 1.5-30B (+ DFlash-2) backend implementing
/// [`crate::server::InferenceBackend`] with live [`TelemetryStore`] updates.
pub struct GlimmerBundle {
    model_id: String,
    runtime: Mutex<GlimmerRuntime>,
    tokenizer: Arc<GlimmerTokenizer>,
    telemetry: Option<TelemetryStore>,
    sysmon: Mutex<SysMonitor>,
    quiet_stderr: bool,
}

impl GlimmerBundle {
    pub fn load(cfg: GlimmerConfig) -> Result<Self> {
        let quiet_stderr = cfg.quiet;
        let (rt, tokenizer) = GlimmerRuntime::load(&cfg)?;
        Ok(Self {
            model_id: GLIMMER_MODEL_ID.to_string(),
            runtime: Mutex::new(rt),
            tokenizer,
            telemetry: None,
            sysmon: Mutex::new(SysMonitor::new()),
            quiet_stderr,
        })
    }

    pub fn with_telemetry(mut self, store: TelemetryStore) -> Self {
        self.telemetry = Some(store);
        self
    }

    pub fn build_config_info(&self, bind_addr: &str, stuck_mode: &str) -> EngineConfigInfo {
        let rt = self.runtime.lock().expect("GlimmerRuntime mutex poisoned");
        let experts_mode = match rt.layer_cache_mib {
            Some(mib) => format!(
                "stream({mib}MiB, {}/{} pin)",
                rt.engine.num_pinned_layers(),
                rt.engine.hp.num_layers
            ),
            None => "resident".to_string(),
        };
        EngineConfigInfo {
            model_id: self.model_id.clone(),
            quant_label: if rt.drafter.is_some() {
                "Q4_K_XL+DF2".to_string()
            } else {
                "Q4_K_XL".to_string()
            },
            embed_mode: "SsdStream".to_string(),
            engram_mode: "none".to_string(),
            experts_mode,
            dflash_enabled: rt.drafter.is_some(),
            adaptive_draft: rt.dflash_p_min.is_none() || rt.effective_p_min() > 0.0,
            max_seq: rt.state.max_seq,
            kv_cache_mb: rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
            load_ms: rt.load_ms,
            metal_active_gb: rt.active_ram_bytes() as f64 / 1e9,
            metal_max_working_set_gb: rt.engine.ctx.max_working_set_bytes() as f64 / 1e9,
            bind_addr: bind_addr.to_string(),
            stuck_mode: stuck_mode.to_string(),
        }
    }
}

fn resolve_reasoning_effort<'a>(configured: &'a str, enable_thinking: bool) -> &'a str {
    if !configured.is_empty() {
        configured
    } else if enable_thinking {
        "medium"
    } else {
        "low"
    }
}

impl InferenceBackend for GlimmerBundle {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate_stream(
        &self,
        req: GenRequest,
        tx: mpsc::UnboundedSender<Result<GenChunk>>,
    ) -> Result<()> {
        let mut rt = self
            .runtime
            .lock()
            .map_err(|_| anyhow!("GlimmerRuntime mutex poisoned"))?;

        let effort = resolve_reasoning_effort(&rt.reasoning_effort, req.enable_thinking);
        let rendered = if !req.raw_messages.is_empty() {
            self.tokenizer
                .apply_chat_template_json(&req.raw_messages, effort, req.tools.as_deref())?
        } else {
            self.tokenizer
                .apply_chat_template(&req.messages, effort, req.tools.as_deref())?
        };
        let prompt_ids = self.tokenizer.encode(&rendered, false)?;
        let prompt_len = prompt_ids.len();

        let sampling = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
        };
        let mut rng = Rng64::from_entropy();
        let use_dflash = req.use_dflash && rt.drafter.is_some();

        if let Some(ref store) = self.telemetry {
            store.begin_prefill(prompt_len, 0);
        }

        let (first_tok, pp_sec, cached_hit) =
            rt.prefill(&prompt_ids, use_dflash, true, sampling, &mut rng)?;

        if let Some(ref store) = self.telemetry {
            store.finish_prefill(prompt_len, cached_hit, pp_sec);
        }

        let mut eos_set = HashSet::new();
        eos_set.insert(self.tokenizer.eos_id);
        eos_set.insert(self.tokenizer.eot_id);

        let tok_ref = self.tokenizer.clone();
        let stop_seqs = req.stop.clone();
        let max_stop_len = stop_seqs.iter().map(|s| s.len()).max().unwrap_or(0);

        let mut stream_dec = GlimmerStreamDecoder::new(true);
        let mut full_emitted = String::new();
        let mut emitted_len = 0usize;
        let mut hit_custom_stop = false;
        let t_dec = Instant::now();
        let mut token_count = 0usize;
        let mut last_tick_count = 0usize;
        let tele_ref = self.telemetry.clone();
        let base_ctx = prompt_len;

        let stats = rt.decode(
            first_tok,
            req.max_tokens,
            use_dflash,
            true,
            &eos_set,
            sampling,
            &mut rng,
            |tid| {
                token_count += 1;
                let piece = stream_dec.push_token(&tok_ref, tid);
                if !piece.is_empty() {
                    full_emitted.push_str(&piece);

                    if !stop_seqs.is_empty() {
                        for stop in &stop_seqs {
                            if !stop.is_empty()
                                && let Some(pos) = full_emitted[emitted_len..].find(stop.as_str())
                            {
                                let cut = emitted_len + pos;
                                if cut > emitted_len {
                                    let safe_delta = full_emitted[emitted_len..cut].to_string();
                                    emitted_len = cut;
                                    let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                                    let _ = tx.send(Ok(GenChunk {
                                        text: safe_delta,
                                        finish_reason: None,
                                        prompt_tokens: prompt_len,
                                        completion_tokens: token_count,
                                        tok_per_sec: token_count as f64 / elapsed,
                                    }));
                                }
                                hit_custom_stop = true;
                                return false;
                            }
                        }
                    }

                    let flush_end = if max_stop_len > 1 {
                        let mut target = full_emitted.len().saturating_sub(max_stop_len - 1);
                        while target > emitted_len && !full_emitted.is_char_boundary(target) {
                            target -= 1;
                        }
                        target
                    } else {
                        full_emitted.len()
                    };

                    if flush_end > emitted_len {
                        let delta = full_emitted[emitted_len..flush_end].to_string();
                        emitted_len = flush_end;
                        let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
                        let tps = token_count as f64 / elapsed;
                        if tx
                            .send(Ok(GenChunk {
                                text: delta,
                                finish_reason: None,
                                prompt_tokens: prompt_len,
                                completion_tokens: token_count,
                                tok_per_sec: tps,
                            }))
                            .is_err()
                        {
                            return false;
                        }
                        if let Some(ref store) = tele_ref
                            && token_count.saturating_sub(last_tick_count) >= 4
                        {
                            last_tick_count = token_count;
                            store.record_decode_tick(tps, base_ctx + token_count, None);
                        }
                    }
                }
                true
            },
        )?;

        if !hit_custom_stop && full_emitted.len() > emitted_len {
            let tail = full_emitted[emitted_len..].to_string();
            let elapsed = t_dec.elapsed().as_secs_f64().max(1e-6);
            let _ = tx.send(Ok(GenChunk {
                text: tail,
                finish_reason: None,
                prompt_tokens: prompt_len,
                completion_tokens: stats.tokens.len(),
                tok_per_sec: stats.tokens.len() as f64 / elapsed,
            }));
        }

        let finish = if stats.hit_eos || hit_custom_stop {
            "stop"
        } else {
            "length"
        };
        let tps = stats.decode_tok_per_sec();

        if let Some(ref store) = self.telemetry {
            let df_summary = if use_dflash && stats.total_drafted > 0 {
                Some((stats.cycles, stats.total_accepted, stats.total_drafted))
            } else {
                None
            };
            if stats.total_drafted > 0 {
                let acc_ratio = stats.total_accepted as f64 / stats.total_drafted as f64;
                store.record_decode_tick(
                    tps,
                    rt.state.seq_pos,
                    Some((
                        stats.total_accepted,
                        stats.total_drafted,
                        GLIMMER_DFLASH_BLOCK_SIZE,
                        acc_ratio,
                    )),
                );
            }
            if let Ok(mut mon) = self.sysmon.lock() {
                let hw = mon.sample();
                store.update_hw(hw, Some(rt.active_ram_bytes() as f64 / 1e9));
            }
            store.finish_request(
                prompt_len,
                cached_hit,
                pp_sec * 1000.0,
                stats.tokens.len(),
                stats.elapsed_sec,
                tps,
                rt.state.seq_pos,
                finish,
                df_summary,
            );
        }

        if !self.quiet_stderr {
            eprintln!(
                "[glimmer-serve] prompt={prompt_len} (cached={cached_hit}, new={} in {:.0}ms) | gen={} ({:.1} tok/s, {:.2} tok/step, acc={:.0}%, pl={}) | finish={finish}",
                prompt_len.saturating_sub(cached_hit),
                pp_sec * 1000.0,
                stats.tokens.len(),
                tps,
                stats.avg_tokens_per_step(),
                stats.acceptance_pct(),
                stats.prompt_lookup_hits,
            );
        }

        let _ = tx.send(Ok(GenChunk {
            text: String::new(),
            finish_reason: Some(finish.to_string()),
            prompt_tokens: prompt_len,
            completion_tokens: stats.tokens.len(),
            tok_per_sec: tps,
        }));
        Ok(())
    }
}

// =============================================================================
// CLI Entrypoints (`run_generate`, `run_chat`, `run_bench`, `run_profile`)
// =============================================================================

/// Single-prompt streaming CLI generation for Muse Glimmer 1.5-30B (+ optional DFlash-2).
#[allow(clippy::too_many_arguments)]
pub fn run_generate(
    cfg: GlimmerConfig,
    prompt: &str,
    max_tokens: usize,
    thinking: bool,
    raw: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tokenizer) = GlimmerRuntime::load(&cfg)?;
    let prompt_ids = if raw {
        tokenizer.encode(prompt, true)?
    } else {
        let effort = resolve_reasoning_effort(&rt.reasoning_effort, thinking);
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let rendered = tokenizer.apply_chat_template(&msgs, effort, None)?;
        tokenizer.encode(&rendered, false)?
    };

    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();
    let use_dflash = cfg.enable_dflash && rt.drafter.is_some();
    let (first_tok, pp_sec, _) = rt.prefill(&prompt_ids, use_dflash, false, sampling, &mut rng)?;

    let mut eos_set = HashSet::new();
    eos_set.insert(tokenizer.eos_id);
    eos_set.insert(tokenizer.eot_id);

    let mut dec = GlimmerStreamDecoder::new(!raw);
    let mut stdout = io::stdout();
    let stats = rt.decode(
        first_tok,
        max_tokens,
        use_dflash,
        true,
        &eos_set,
        sampling,
        &mut rng,
        |tid| {
            let delta = dec.push_token(&tokenizer, tid);
            if !delta.is_empty() {
                let _ = stdout.write_all(delta.as_bytes());
                let _ = stdout.flush();
            }
            true
        },
    )?;

    println!();
    let (phys_gb, rss_gb) = sysmon::process_memory_gb();
    eprintln!(
        "\n[glimmer-metal] prefill={} tok ({:.1} tok/s, {:.0}ms) | decode={} tok ({:.1} tok/s, {:.2} tok/step, acc={:.1}%, pl={}) | metal={:.2} GB, phys={:.2} GB, rss={:.2} GB",
        prompt_ids.len(),
        prompt_ids.len() as f64 / pp_sec.max(1e-6),
        pp_sec * 1000.0,
        stats.tokens.len(),
        stats.decode_tok_per_sec(),
        stats.avg_tokens_per_step(),
        stats.acceptance_pct(),
        stats.prompt_lookup_hits,
        rt.active_ram_bytes() as f64 / 1e9,
        phys_gb,
        rss_gb,
    );
    Ok(())
}

/// Interactive streaming multi-turn chat CLI for Muse Glimmer 1.5-30B.
pub fn run_chat(
    cfg: GlimmerConfig,
    max_tokens: usize,
    thinking: bool,
    temperature: f32,
    top_p: f32,
) -> Result<()> {
    let (mut rt, tokenizer) = GlimmerRuntime::load(&cfg)?;
    let mut eos_set = HashSet::new();
    eos_set.insert(tokenizer.eos_id);
    eos_set.insert(tokenizer.eot_id);

    let sampling = SamplingParams { temperature, top_p };
    let mut rng = Rng64::from_entropy();
    let mut use_dflash = cfg.enable_dflash && rt.drafter.is_some();

    println!("Muse Glimmer 1.5-30B (Native Metal 3.1) — Interactive Chat");
    println!("Commands: /reset, /dflash on|off, /stats, /quit\n");

    let mut history: Vec<JsonValue> = Vec::new();
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("You> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/quit" | "/exit" => break,
            "/reset" | "/clear" => {
                history.clear();
                rt.reset();
                println!("[Conversation & KV cache cleared]\n");
                continue;
            }
            "/dflash on" => {
                use_dflash = rt.drafter.is_some();
                println!("[DFlash-2: {use_dflash}]\n");
                continue;
            }
            "/dflash off" => {
                use_dflash = false;
                println!("[DFlash-2: false]\n");
                continue;
            }
            "/stats" => {
                let (phys_gb, rss_gb) = sysmon::process_memory_gb();
                println!(
                    "[pos={}/{} | kv={:.1} MB | metal={:.2} GB | phys={:.2} GB | rss={:.2} GB | dflash={}]\n",
                    rt.state.seq_pos,
                    rt.state.max_seq,
                    rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
                    rt.active_ram_bytes() as f64 / 1e9,
                    phys_gb,
                    rss_gb,
                    use_dflash,
                );
                continue;
            }
            _ => {}
        }

        history.push(json!({ "role": "user", "content": input }));
        let effort = resolve_reasoning_effort(&rt.reasoning_effort, thinking);
        let rendered = tokenizer.apply_chat_template_json(&history, effort, None)?;
        let prompt_ids = tokenizer.encode(&rendered, false)?;
        let (first_tok, pp_sec, cached) =
            rt.prefill(&prompt_ids, use_dflash, true, sampling, &mut rng)?;

        print!("Glimmer> ");
        stdout.flush()?;
        let mut dec = GlimmerStreamDecoder::new(true);
        let mut reply = String::new();
        let stats = rt.decode(
            first_tok,
            max_tokens,
            use_dflash,
            true,
            &eos_set,
            sampling,
            &mut rng,
            |tid| {
                let delta = dec.push_token(&tokenizer, tid);
                if !delta.is_empty() {
                    reply.push_str(&delta);
                    let _ = stdout.write_all(delta.as_bytes());
                    let _ = stdout.flush();
                }
                true
            },
        )?;

        println!(
            "\n  [pp={} (cache={}, {:.0}ms) | {} tok @ {:.1} tok/s | {:.2} tok/step, acc={:.0}%, pl={}]\n",
            prompt_ids.len(),
            cached,
            pp_sec * 1000.0,
            stats.tokens.len(),
            stats.decode_tok_per_sec(),
            stats.avg_tokens_per_step(),
            stats.acceptance_pct(),
            stats.prompt_lookup_hits,
        );
        history.push(json!({ "role": "assistant", "content": reply.trim() }));
    }

    Ok(())
}

/// Comprehensive Muse Glimmer 1.5-30B benchmark (`pp512`, 3-domain `tg128` standalone vs DFlash-2,
/// acceptance rate, avg tokens/step, KV & RAM footprint).
pub fn run_bench(cfg: GlimmerConfig, pp_len: usize, tg_len: usize) -> Result<()> {
    let (mut rt, tokenizer) = GlimmerRuntime::load(&cfg)?;
    let mut eos_set = HashSet::new();
    eos_set.insert(tokenizer.eos_id);
    eos_set.insert(tokenizer.eot_id);
    let sampling = SamplingParams::default();
    let mut rng = Rng64::new(42);

    // Warmup pipelines
    eprintln!("[Bench] Warming up Muse Glimmer 1.5-30B Metal pipelines...");
    let warm_ids = tokenizer.encode("Hello world, warming up Metal kernels.", true)?;
    let (w_tok, _, _) = rt.prefill(&warm_ids, rt.drafter.is_some(), false, sampling, &mut rng)?;
    let _ = rt.decode(w_tok, 8, rt.drafter.is_some(), false, &eos_set, sampling, &mut rng, |_| true)?;

    // 1. Prompt processing benchmark (`pp_len`)
    let base_prompt = "Explain the architecture of dense hybrid sliding-window and global-attention transformers, including QK-RMSNorm, rotary positional embeddings, Q4_K quantization, and block-diffusion speculative decoding on unified-memory Apple Silicon GPUs. ";
    let base_ids = tokenizer.encode(base_prompt, false)?;
    let mut pp_ids = Vec::with_capacity(pp_len + base_ids.len() + 1);
    pp_ids.push(tokenizer.bos_id);
    while pp_ids.len() < pp_len {
        pp_ids.extend_from_slice(&base_ids);
    }
    pp_ids.truncate(pp_len);
    let (_, pp_sec, _) = rt.prefill(&pp_ids, false, false, sampling, &mut rng)?;
    let pp_tps = pp_len as f64 / pp_sec.max(1e-9);

    // 2. 3-Domain decode benchmark (code, math, prose)
    let domains: [(&str, &str); 3] = [
        (
            "code ",
            "Write a complete, well-structured Python implementation of an LRU Cache using a doubly linked list and hash map with O(1) get and put operations, type annotations, and a small self-test suite.",
        ),
        (
            "math ",
            "Solve step by step and verify your answer: A bakery makes 14 trays of 24 croissants each morning. On Monday it sells 5/8 of the croissants at $3.50 each and donates the remainder. On Tuesday it bakes 25% more croissants and sells 3/4 of them at $3.20 each. What is the total revenue across Monday and Tuesday, and how many croissants were donated?",
        ),
        (
            "prose",
            "Explain how memory bandwidth, cache hierarchy, and speculative decoding interact on unified-memory laptop GPUs during large language model inference in clear technical prose.",
        ),
    ];

    let mut domain_ids = Vec::with_capacity(domains.len());
    for (label, prompt) in domains {
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let rendered = tokenizer.apply_chat_template(&msgs, "low", None)?;
        let ids = tokenizer.encode(&rendered, false)?;
        domain_ids.push((label, ids));
    }

    let stage_hdr = if rt.engine.is_streamed() {
        format!(
            " + stage={:.0} MiB",
            rt.engine.staging_bytes() as f64 / (1024.0 * 1024.0)
        )
    } else {
        String::new()
    };
    println!("========================================================================");
    println!(
        "pewter Muse Glimmer 1.5-30B Benchmark — {}\n  layers={}/{} pinned{} | kv={:.1} MB | max_seq={} | dflash={}",
        rt.engine.ctx.device_name(),
        rt.engine.num_pinned_layers(),
        rt.engine.hp.num_layers,
        stage_hdr,
        rt.state.kv_bytes() as f64 / (1024.0 * 1024.0),
        rt.state.max_seq,
        rt.drafter.is_some(),
    );
    println!(
        "  Prompt Processing (pp{pp_len})  : {:8.2} tok/s  ({pp_sec:.3}s)",
        pp_tps
    );

    // 2a. Standalone (no DFlash)
    let mut standalone_sum = 0.0f64;
    println!("  --- Standalone (T=1, no speculation) ---");
    for (label, ids) in &domain_ids {
        let (first_tok, _, _) = rt.prefill(ids, false, false, sampling, &mut rng)?;
        let st = rt.decode(
            first_tok,
            tg_len,
            false,
            false,
            &eos_set,
            sampling,
            &mut rng,
            |_| true,
        )?;
        let tps = st.decode_tok_per_sec();
        standalone_sum += tps;
        println!("  Decode tg{tg_len} [{label}]       : {:8.2} tok/s", tps);
    }
    let standalone_mean = standalone_sum / domains.len() as f64;
    println!(
        "  Standalone 3-Domain Mean   : {:8.2} tok/s",
        standalone_mean
    );

    // 2b. DFlash-2 + Prompt-Lookup
    if let Some(ref dr) = rt.drafter {
        let vocab_label = if dr.use_shortlist {
            "shortlist"
        } else {
            "full202k"
        };
        let adapt_label = match rt.dflash_p_min {
            None => "auto-tps".to_string(),
            Some(p) => format!("p_min={p:.2}"),
        };
        println!(
            "  --- Speculative (DFlash-2 k<={}, {}, vocab={} + PromptLookup) ---",
            rt.dflash_k, adapt_label, vocab_label
        );
        let mut spec_sum = 0.0f64;
        for (label, ids) in &domain_ids {
            let (first_tok, _, _) = rt.prefill(ids, true, false, sampling, &mut rng)?;
            let st = rt.decode(
                first_tok,
                tg_len,
                true,
                false,
                &eos_set,
                sampling,
                &mut rng,
                |_| true,
            )?;
            let tps = st.decode_tok_per_sec();
            spec_sum += tps;
            println!(
                "  Decode tg{tg_len} [{label}]       : {:8.2} tok/s  (emit={:.2}/step, acc={:.1}%, cyc={}, pl={})",
                tps,
                st.avg_tokens_per_step(),
                st.acceptance_pct(),
                st.cycles,
                st.prompt_lookup_hits,
            );
        }
        let spec_mean = spec_sum / domains.len() as f64;
        let speedup = if standalone_mean > 0.0 {
            spec_mean / standalone_mean
        } else {
            1.0
        };
        println!(
            "  Speculative 3-Domain Mean  : {:8.2} tok/s  ({speedup:.2}x vs standalone)",
            spec_mean
        );
    }

    let metal_gb = rt.active_ram_bytes() as f64 / 1e9;
    let (phys_gb, rss_gb) = sysmon::process_memory_gb();
    println!(
        "  RAM (Metal / Phys / RSS)   : {:.2} / {:.2} / {:.2} GB",
        metal_gb, phys_gb, rss_gb
    );
    println!("========================================================================");
    Ok(())
}

/// Profile target forward latency (`T=1, 8, 16, 512`) and 6 live DFlash-2 speculative cycles
/// with per-stage timing (`prop_ms`, `ver_ms`, `app_ms`) and exact draft vs target token diagnostics.
pub fn run_profile(cfg: GlimmerConfig) -> Result<()> {
    let (mut rt, tokenizer) = GlimmerRuntime::load(&cfg)?;
    let sampling = SamplingParams::default();
    let mut rng = Rng64::new(42);

    println!("========================================================================");
    println!(
        "Muse Glimmer 1.5-30B Profile — {} | layers={}/{} pinned",
        rt.engine.ctx.device_name(),
        rt.engine.num_pinned_layers(),
        rt.engine.hp.num_layers
    );

    // Warmup & time T=1, 2, 4, 8, 9, 16, 512
    let _ = rt.engine.profile_step(&mut rt.state, 1)?;
    for &t in &[1usize, 2, 4, 8, 9, 16, 512] {
        let ms = rt.engine.profile_step(&mut rt.state, t)?;
        println!(
            "  Target forward T={t:<3} : {:7.2} ms  ({:7.1} tok/s)",
            ms,
            t as f64 / (ms / 1000.0).max(1e-9)
        );
    }

    if rt.drafter.is_some() {
        let prompt = "Write a clean, well-documented Python implementation of an LRU cache using a doubly-linked list and hash map, with O(1) get and put methods.";
        let msgs = vec![("user".to_string(), prompt.to_string())];
        let rendered = tokenizer.apply_chat_template(&msgs, "low", None)?;
        let ids = tokenizer.encode(&rendered, false)?;
        let (first_tok, pp_sec, _) = rt.prefill(&ids, true, false, sampling, &mut rng)?;
        println!(
            "  DFlash-2 diagnostic prefill: {} toks in {:.1} ms",
            ids.len(),
            pp_sec * 1000.0
        );

        let mut cur = first_tok;
        for cyc in 0..6 {
            let tp0 = Instant::now();
            let drafts = {
                let dr = rt.drafter.as_ref().unwrap();
                let ring = rt.df_ring.as_mut().unwrap();
                let sl = rt.df_shortlist.as_mut().unwrap();
                sl.observe_tokens(&[cur]);
                dr.propose_block(&rt.engine, ring, sl, cur)?
            };
            let prop_ms = tp0.elapsed().as_secs_f64() * 1000.0;

            let (cand_ids, _) = GlimmerDFlashDrafter::read_last_candidates(rt.df_ring.as_ref().unwrap());
            let slot_scores = rt.df_ring.as_ref().unwrap().last_slot_scores;
            let apply_ts = rt.drafter.as_ref().unwrap().apply_target_scale;
            let prob_scale = if apply_ts {
                GLIMMER_GREEDY_PROB_SHARPNESS
            } else {
                rt.engine.hp.logit_scale * GLIMMER_GREEDY_PROB_SHARPNESS
            };
            let probs = glimmer_slot_probs_from_logits(
                &drafts[..rt.dflash_k],
                &cand_ids[..rt.dflash_k],
                &slot_scores[..rt.dflash_k],
                prob_scale,
                0.0,
            );
            let opt_k = choose_optimal_glimmer_k(&probs, rt.dflash_k, &rt.timing);

            let k = rt.dflash_k;
            let mut vtoks = Vec::with_capacity(1 + k);
            vtoks.push(cur);
            vtoks.extend_from_slice(&drafts[..k]);

            let pre_pos = rt.state.seq_pos;
            let taps_buf = rt.state.scratch.taps_verify.clone().unwrap();
            let tv0 = Instant::now();
            let out = rt.engine.forward_step(
                &mut rt.state,
                &vtoks,
                LogitsMode::AllTokens,
                Some((&taps_buf, 0)),
            )?;
            let ver_ms = tv0.elapsed().as_secs_f64() * 1000.0;

            let (n_acc, nxt) = glimmer_verify_greedy(&vtoks[1..], &out.argmax_ids);
            let keep = n_acc + 1;
            rt.state.rollback(pre_pos + keep);

            let ta0 = Instant::now();
            {
                let dr = rt.drafter.as_ref().unwrap();
                let ring = rt.df_ring.as_mut().unwrap();
                dr.append_context_hidden(&rt.engine.ctx, ring, &taps_buf, 0, keep)?;
            }
            let app_ms = ta0.elapsed().as_secs_f64() * 1000.0;

            let p_str: Vec<String> = probs.iter().take(6).map(|p| format!("{p:.2}")).collect();
            println!(
                "  cyc {cyc}: acc={n_acc:2}/{k} (opt_k={opt_k:2}, p=[{}]) | prop={prop_ms:5.2}ms ver={ver_ms:6.2}ms app={app_ms:4.2}ms | drafts={:?} | target={:?}",
                p_str.join(","),
                &vtoks[1..1 + k.min(8)],
                &out.argmax_ids[..k.min(8)]
            );
            cur = nxt;
        }
    }
    println!("========================================================================");
    Ok(())
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_detection_magic_extension_and_dflash_exclusion() {
        let scratch = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("scratch")
            .join(format!("glimmer_detect_{}", std::process::id()));
        fs::create_dir_all(&scratch).unwrap();

        let target_p = scratch.join("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
        fs::write(&target_p, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(is_gguf_model(&target_p));

        let dflash_p = scratch.join("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf");
        fs::write(&dflash_p, b"GGUF\x03\x00\x00\x00").unwrap();
        assert!(!is_gguf_model(&dflash_p));

        let bad_p = scratch.join("not_gguf.gguf");
        fs::write(&bad_p, b"PUPB\x01\x00\x00\x00").unwrap();
        assert!(!is_gguf_model(&bad_p));

        // Non-existent fallback checks extension & dflash prefix
        assert!(is_gguf_model(&scratch.join("missing.gguf")));
        assert!(!is_gguf_model(&scratch.join("dflash-missing.gguf")));
        assert!(!is_gguf_model(&scratch.join("pack-of-pups.pupbin")));

        // Sibling DFlash discovery
        assert_eq!(discover_glimmer_dflash_gguf(&target_p), Some(dflash_p));

        let _ = fs::remove_dir_all(&scratch);
    }

    #[test]
    fn layer_span_grouping_and_pinning_plan() {
        let spans = [
            (1024u64, 26_624u64),
            (27_648, 74_760_192),
            (74_787_840, 256),
            (74_788_096, 15_335_424),
        ];
        let (min_off, span_bytes) = compute_layer_span(&spans).unwrap();
        assert_eq!(min_off, 1024);
        assert_eq!(span_bytes, (74_788_096 + 15_335_424 - 1024) as usize);

        // Resident mode pins all 52 layers
        assert_eq!(plan_pinned_layers(None, 52, 272_311_296), 52);
        // Low-RAM budget reserves 2 * 260 MiB = 520 MiB for ping-pong staging buffers
        assert_eq!(plan_pinned_layers(Some(512), 52, 272_311_296), 0);
        // 4096 MiB budget -> (4096 - 520) / 259.7 = 13 pinned layers
        let pinned_4g = plan_pinned_layers(Some(4096), 52, 272_311_296);
        assert_eq!(pinned_4g, 13);
        // Huge budget clamps to num_layers = 52
        assert_eq!(plan_pinned_layers(Some(32_768), 52, 272_311_296), 52);
    }

    #[test]
    fn sliding_window_and_dflash_ring_math() {
        let window = 2048usize;
        let k_cap = window + 512; // 2560
        assert_eq!(local_kv_slot(0, window, k_cap), 0);
        assert_eq!(local_kv_slot(2559, window, k_cap), 2559);
        assert_eq!(local_kv_slot(2560, window, k_cap), 0);
        assert_eq!(local_kv_slot(3000, 0, 4096), 3000);

        // Prefill chunk of 512 tokens at pos0 = 2048 writes slots [2048..2560),
        // never clobbering token 0's window [1..2048]!
        let (j0, j1) = sliding_window_bounds(2048, window);
        assert_eq!((j0, j1), (1, 2049));
        assert_eq!(j1 - j0, window);
        assert_eq!(sliding_window_bounds(100, window), (0, 101));
        assert_eq!(sliding_window_bounds(3000, 0), (0, 3001));

        // DFlash ring start: 0 before wrap, write_head once full
        assert_eq!(dflash_ring_start(0, 2032, 0), 0);
        assert_eq!(dflash_ring_start(512, 2032, 512), 0);
        assert_eq!(dflash_ring_start(2032, 2032, 0), 0);
        assert_eq!(dflash_ring_start(2032, 2032, 37), 37);
    }

    #[test]
    fn selector_lattice_walk_exact_bf16_and_tiebreak() {
        // S = 3 slots, K = 4 candidates, R = 4 dims
        let cand_ids = [
            10u32, 11, 12, 13, // slot 0
            20, 21, 22, 23, // slot 1
            30, 31, 32, 33, // slot 2
        ];
        // Slot 0: candidate 10 has highest unary logit (1.0), but bilinear term boosts 12 (+2.0 -> 2.5)!
        // Slot 1: candidate 21 wins via predecessor=12 bilinear boost!
        // Slot 2: exact tie between 30 and 31 -> lowest index (30) must win!
        let cand_logits = [
            1.0f32, 0.5, 0.5, 0.0, // slot 0
            0.5, 0.5, 0.0, 0.0, // slot 1
            1.0, 1.0, 0.0, 0.0, // slot 2
        ];
        let one = f32_to_bf16_rne(1.0);
        let two = f32_to_bf16_rne(2.0);
        let zero = f32_to_bf16_rne(0.0);
        let h_proj = [
            one, one, one, one, // slot 0
            one, one, one, one, // slot 1
            zero, zero, zero, zero, // slot 2 (zero bilinear -> pure unary tie)
        ];

        let chosen = lattice_walk_from_rows(
            3,
            4,
            4,
            99, // anchor
            &cand_ids,
            &cand_logits,
            &h_proj,
            |pid, dst| {
                dst.fill(zero);
                if pid == 99 {
                    dst[0] = one;
                } else if pid == 12 {
                    dst[1] = two;
                }
                Ok(())
            },
            |sid, dst| {
                dst.fill(zero);
                if sid == 12 {
                    dst[0] = two; // bilinear = 1*2 = +2.0 -> total 2.5
                } else if sid == 21 {
                    dst[1] = one; // bilinear = 2*1 = +2.0 -> total 2.5
                }
                Ok(())
            },
        )
        .unwrap();

        assert_eq!(chosen, vec![12, 21, 30]);
    }

    #[test]
    fn extended_15_token_prompt_lookup_and_confidence_truncation() {
        let mut fed = vec![10u32, 20, 30, 40, 50];
        fed.extend(100..115); // 15 continuation tokens
        fed.extend_from_slice(&[999, 888, 777, 10, 20, 30, 40]);

        let drafts = propose_glimmer_prompt_lookup(&fed, 50, 15).expect("expected 15-tok lookup");
        assert_eq!(drafts.len(), 15);
        assert_eq!(drafts, (100..115).collect::<Vec<u32>>());

        // Confidence truncation over 15 slots stops at first flat slot (slot 4)
        let mut cand_ids = [[0u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[0.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        let mut d15 = [0u32; GLIMMER_DFLASH_NUM_PROPOSALS];
        for s in 0..GLIMMER_DFLASH_NUM_PROPOSALS {
            for c in 0..GLIMMER_DFLASH_TOPK {
                cand_ids[s][c] = (s * 100 + c + 1) as u32;
            }
            d15[s] = cand_ids[s][0];
            if s != 4 {
                cand_logits[s][0] = 8.0; // sharp (~0.99)
            }
        }
        assert_eq!(
            glimmer_truncate_draft_by_confidence(&d15, &cand_ids, &cand_logits, 15, 1, 0.30),
            4
        );
        assert_eq!(
            glimmer_truncate_draft_by_confidence(&d15, &cand_ids, &cand_logits, 15, 1, 0.0),
            15
        );
    }

    #[test]
    fn leviathan_chen_15_slot_exact_rejection_sampling() {
        let valid_vocab = 24usize;
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
        };
        let mut target_logits = vec![-2.0f32; valid_vocab];
        target_logits[1] = 2.2;
        target_logits[4] = 1.7;
        target_logits[20] = 1.4; // outside 16-candidate draft support!
        let expected_p = compute_probs_top_p(&target_logits, params);

        let mut cand_ids = [[0u32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        let mut cand_logits = [[-2.0f32; GLIMMER_DFLASH_TOPK]; GLIMMER_DFLASH_NUM_PROPOSALS];
        for c in 0..GLIMMER_DFLASH_TOPK {
            cand_ids[0][c] = c as u32;
        }
        cand_logits[0][1] = 1.0;
        cand_logits[0][4] = 3.2; // over-weighted by draft

        let mut logits_all = Vec::with_capacity(2 * valid_vocab);
        logits_all.extend_from_slice(&target_logits);
        logits_all.extend_from_slice(&target_logits);

        let mut rng = Rng64::new(7777);
        let mut counts = vec![0usize; valid_vocab];
        let trials = 25_000usize;
        for _ in 0..trials {
            let (drafts, q_probs) =
                glimmer_sample_dflash_drafts(&cand_ids, &cand_logits, 1, params, &mut rng);
            let (n_acc, next_tok) = glimmer_verify_speculative_exact(
                &drafts[..1],
                &cand_ids,
                &q_probs,
                &logits_all,
                valid_vocab,
                valid_vocab,
                params,
                &mut rng,
            );
            let emitted = if n_acc == 1 { drafts[0] } else { next_tok };
            counts[emitted as usize] += 1;
        }

        let l1: f32 = expected_p
            .iter()
            .zip(counts.iter())
            .map(|(&p, &c)| (p - (c as f32 / trials as f32)).abs())
            .sum();
        assert!(l1 < 0.025, "L1 error too high: {l1:.4}");
        assert!(counts[20] > 800, "Residual token 20 under-sampled: {}", counts[20]);
    }

    #[test]
    fn prompt_lookup_rejects_noisy_3grams_requires_4gram() {
        // Only a 3-gram [20, 30, 40] repeats (preceded by 1 vs 99); must return None!
        let fed_3gram = vec![1u32, 20, 30, 40, 101, 102, 103, 104, 105, 99, 20, 30];
        assert!(propose_glimmer_prompt_lookup(&fed_3gram, 40, 15).is_none());

        // True 4-gram [10, 20, 30, 40] with continuation tokens before active suffix must succeed.
        let fed_4gram = vec![10u32, 20, 30, 40, 101, 102, 103, 104, 99, 10, 20, 30];
        let got = propose_glimmer_prompt_lookup(&fed_4gram, 40, 15).expect("expected 4-gram match");
        assert_eq!(got, vec![101, 102, 103, 104, 99]);
    }

    #[test]
    fn calibrated_slot_probs_and_optimal_adaptive_k() {
        // Verify raw unscaled logits (5x larger than target scale) do NOT saturate when scaled by 0.196116.
        let mut cand_ids = [[0u32; GLIMMER_DFLASH_TOPK]; 2];
        let mut raw_logits = [[50.0f32; GLIMMER_DFLASH_TOPK]; 2];
        for s in 0..2 {
            for c in 0..GLIMMER_DFLASH_TOPK {
                cand_ids[s][c] = (s * 100 + c + 1) as u32;
            }
        }
        raw_logits[0][0] = 60.0; // raw gap +10 -> unscaled softmax = 0.9993, scaled (0.196) = ~0.35
        raw_logits[1][0] = 85.0; // raw gap +35 -> scaled = high confidence (> 0.90)
        let drafts = [cand_ids[0][0], cand_ids[1][0]];

        let unscaled = glimmer_slot_probs_from_logits(&drafts, &cand_ids, &raw_logits, 1.0, 0.0);
        let scaled = glimmer_slot_probs_from_logits(
            &drafts,
            &cand_ids,
            &raw_logits,
            0.196_116_14,
            GLIMMER_DEFAULT_SOFTCAP,
        );
        assert!(unscaled[0] > 0.99, "unscaled should saturate: {}", unscaled[0]);
        assert!(
            scaled[0] > 0.15 && scaled[0] < 0.65,
            "scaled slot 0 should be calibrated (not saturated): {}",
            scaled[0]
        );
        assert!(scaled[1] > 0.85, "scaled slot 1 should remain high: {}", scaled[1]);

        let mut res_model = GlimmerTimingModel::new(false);
        res_model.pred_acc_ema = 1.0;
        res_model.obs_acc_ema = 1.0; // cal = 1.0

        // 1. High confidence across all 15 slots -> Resident selects k = 15 (T = 16)
        let p_high = [0.92f32; GLIMMER_DFLASH_NUM_PROPOSALS];
        assert_eq!(choose_optimal_glimmer_k(&p_high, 15, &res_model), 15);

        // 2. Confident through slot 6, then uncertain -> Resident selects k = 7 (T = 8, saves ~103 ms!)
        let mut p_mid = [0.88f32; GLIMMER_DFLASH_NUM_PROPOSALS];
        p_mid[7..].fill(0.15);
        assert_eq!(choose_optimal_glimmer_k(&p_mid, 15, &res_model), 7);

        // 3. Hard prose / very low slot-0 confidence -> Resident aborts to k = 0 (T = 1, saves verify overhead!)
        let p_low = [0.20f32; GLIMMER_DFLASH_NUM_PROPOSALS];
        assert_eq!(choose_optimal_glimmer_k(&p_low, 15, &res_model), 0);

        // 3b. Short confident burst with new fast T=2..4 `q4k_gemv_t24` -> picks k = 1..3 (T = 2..4)!
        let mut p_short = [0.15f32; GLIMMER_DFLASH_NUM_PROPOSALS];
        p_short[0] = 0.75;
        p_short[1] = 0.55;
        let k_short = choose_optimal_glimmer_k(&p_short, 15, &res_model);
        assert!(
            (1..=3).contains(&k_short),
            "expected fast T=2..4 regime (k in 1..=3), got {k_short}"
        );

        // 4. Low-RAM SSD streaming: flat t_ver(m) -> ALWAYS selects k = 15 even at moderate probs!
        let mut ssd_model = GlimmerTimingModel::new(true);
        ssd_model.pred_acc_ema = 1.0;
        ssd_model.obs_acc_ema = 1.0;
        let p_mod = [0.78f32; GLIMMER_DFLASH_NUM_PROPOSALS];
        assert_eq!(choose_optimal_glimmer_k(&p_mod, 15, &ssd_model), 15);
        assert!(choose_optimal_glimmer_k(&p_low, 15, &ssd_model) >= 1);

        // 5. Circuit breaker engages cooldown on sustained low speculative throughput and resets on good cycle
        res_model.observe_dflash_cycle(1, 350.0); // 2.86 tok/s << 10.3 tok/s
        res_model.observe_dflash_cycle(1, 350.0);
        assert!(res_model.skip_draft_remaining >= 4);
        res_model.observe_dflash_cycle(6, 400.0); // 15.0 tok/s >= 10.3 tok/s
        assert_eq!(res_model.skip_draft_remaining, 0);
        assert_eq!(res_model.low_acc_streak, 0);
    }

    #[test]
    fn dflash_tree_spec_verify_and_budget() {
        // Tree: 0(root=10) -> 1(20, d=1), 2(30, d=1); 1 -> 3(40, d=2); 2 -> 4(50, d=2)
        let tree = GlimmerDraftTree {
            tokens: vec![10, 20, 30, 40, 50],
            parents: vec![-1, 0, 0, 1, 2],
            depths: vec![0, 1, 1, 2, 2],
            cum_probs: vec![1.0, 0.55, 0.40, 0.50, 0.36],
            step_probs: vec![1.0, 0.55, 0.40, 0.91, 0.90],
        };
        assert!(!tree.is_linear());

        // Check packed depths & ancestor masks
        let spec = tree.spec();
        assert_eq!(spec.tree_depths[0], 0 | (1 << 8) | (1 << 16) | (2 << 24));
        assert_eq!(spec.tree_depths[1], 2);
        // anc[0] = 0b00001, anc[1] = 0b00011, anc[2] = 0b00101, anc[3] = 0b01011, anc[4] = 0b10101
        assert_eq!(spec.tree_anc_mask[0], 0b00001u32 | (0b00011u32 << 16));
        assert_eq!(spec.tree_anc_mask[1], 0b00101u32 | (0b01011u32 << 16));
        assert_eq!(spec.tree_anc_mask[2], 0b10101u32);

        // Secondary branch wins! Target argmax[0]=30 (matches node 2), argmax[2]=50 (matches node 4), argmax[4]=99
        let target_argmax = [30, 777, 50, 888, 99];
        let (emitted, win_path) =
            glimmer_verify_tree_greedy(&tree.tokens, &tree.parents, &target_argmax);
        assert_eq!(emitted, vec![30, 50, 99]);
        assert_eq!(win_path, vec![0, 2, 4]);

        // Verify optimal tree size selector picks > 1 when combined branch expectation beats standalone
        let mut model = GlimmerTimingModel::new(false);
        model.pred_acc_ema = 1.0;
        model.obs_acc_ema = 1.0;
        let m_opt = choose_optimal_glimmer_tree_m(&tree, 5, &model);
        assert_eq!(m_opt, 5);
    }
}
